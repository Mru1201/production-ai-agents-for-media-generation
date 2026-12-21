"""End-to-end Homework 3 runner: 200 Christmas illustrations across 8 Spot H100 shards.

Workflow:
  1. Verify Nebius CLI, S3 bucket access, and Token Factory judge access ($0.00).
  2. Start clock and launch shards 1..8 (25 orders each) up to config.PARALLEL (8).
     - shard-01 uses Module 3's pausing worker (pause_after=5) to guarantee a clean,
       race-free planned interruption before the H100 finishes all 25 images in ~25s.
     - shard-02..shard-08 and all resume/retry Jobs use the standard batch_inference worker.
  3. Cancel shard-01 after >=5 complete PNGs reach S3, record SHA-256 + timestamps in
     homework3/out/before-resume.json, write shard_01_remaining.csv, and launch shard-01-resume.
  4. Auto-recover any unexpected Spot preemption by snapshotting complete PNGs and submitting
     a remaining-IDs retry Job (up to 3 retries per shard).
  5. Verify zero redraws on shard-01-resume via metrics_batch.json and confirm untouched
     SHA-256 fingerprints/timestamps in homework3/out/after-resume.json.
  6. Judge all completed PNGs concurrently (Semaphore(8)) using google/gemma-3-27b-it and
     config.christmas_brief(order), caching verdicts to homework3/out/judge_reviews.json.
  7. Write the exact 12-field homework3/out/summary.json (and upload to S3).

Pass --resume-judge-only to skip GPU execution and resume judging from jobs_telemetry.json.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HW3_DIR = Path(__file__).resolve().parent
if str(HW3_DIR) not in sys.path:
    sys.path.insert(0, str(HW3_DIR))

import config  # noqa: E402

config.ensure_course_paths()

from PIL import Image  # noqa: E402
from pydantic_ai import Agent, NativeOutput  # noqa: E402

from batch_costs import review_picture, validate_png  # noqa: E402
from batch_jobs import (  # noqa: E402
    PNG_END,
    TERMINAL,
    SpotBatch,
    cli,
    read_object,
    read_rows,
    write_shard,
)
from module2 import (  # noqa: E402
    INSTRUCTIONS,
    VISION_MODEL,
    LLMPrice,
    Review,
    check_judge_account,
    judge_model,
)
from spot_resume import (  # noqa: E402
    cancel_and_wait,
    drawn_order_ids,
    job_info,
    picture_keys,
    save_json as save_batch_json,
    submit_pausing_worker,
)

BEFORE_RESUME_JSON = config.OUT_DIR / "before-resume.json"
AFTER_RESUME_JSON = config.OUT_DIR / "after-resume.json"
TELEMETRY_JSON = config.OUT_DIR / "jobs_telemetry.json"
JUDGE_REVIEWS_JSON = config.OUT_DIR / "judge_reviews.json"
RUN_LOG_PATH = config.OUT_DIR / "run.log"

MAX_RETRIES_PER_SHARD = 3
POLL_INTERVAL_S = 5
JUDGE_CONCURRENCY = 8
JUDGE_MAX_ATTEMPTS = 3


class Tee:
    """Mirror output to both console stream and log file with immediate flush."""

    def __init__(self, stream: Any, log_file: Any) -> None:
        self._stream = stream
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._log_file.write(data)
        self._stream.flush()
        self._log_file.flush()
        return len(data)

    def flush(self) -> None:
        self._stream.flush()
        self._log_file.flush()


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


def verified_fingerprints(batch: SpotBatch, label: str) -> dict[str, dict[str, str]]:
    """Return fingerprints only for complete, decodable 512x512 PNGs with PNG_END trailer."""
    pictures: dict[str, dict[str, str]] = {}
    for key in picture_keys(batch, label):
        obj = batch.s3.get_object(Bucket=batch.bucket, Key=key)
        with obj["Body"] as stream:
            data = stream.read()
        try:
            if not data.endswith(PNG_END):
                raise ValueError("missing complete PNG end marker")
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "PNG":
                    raise ValueError("expected PNG format")
                image.verify()
            validate_png(data)
        except (OSError, ValueError, SyntaxError) as exc:
            print(f"Skipping incomplete/invalid PNG {key}: {exc}", flush=True)
            continue
        child_id = key.split("/")[-2]
        pictures[child_id] = {
            "key": key,
            "sha256": hashlib.sha256(data).hexdigest(),
            "last_modified": obj["LastModified"].isoformat(),
        }
    return pictures


def build_gemma_judge() -> Agent:
    """Use NativeOutput(Review) with google/gemma-3-27b-it on pydantic-ai v2.71+.

    module2.live_judge() uses PromptedOutput(Review), which in pydantic-ai v2.71 sends
    ['system', 'system', 'user'] and triggers HTTP 400 on Gemma 3 27B. NativeOutput sends
    ['system', 'user'] and preserves the exact Review schema, INSTRUCTIONS, and VISION_MODEL.
    """
    return Agent(
        judge_model(),
        output_type=NativeOutput(Review),
        instructions=INSTRUCTIONS,
        model_settings={"temperature": 0},
    )


def resolve_finished_at(
    job_id: str,
    info: dict[str, Any],
    observed_iso: str,
) -> tuple[str, str]:
    """Return (finished_at_iso, basis) for any terminal Job attempt."""
    status = info.get("status") or {}
    if status.get("finished_at"):
        return status["finished_at"], "status.finished_at"
    state = status.get("state", "")
    if state in {"CANCELLED", "CANCELED", "FAILED"}:
        try:
            ops = json.loads(
                cli("ai", "job", "operation", "list", "--resource-id", job_id, "--format", "json")
            )
            operations = ops.get("operations", [])
            if state in {"CANCELLED", "CANCELED"}:
                for op in operations:
                    desc = (op.get("description") or "").lower()
                    if desc == "cancel job" and op.get("finished_at"):
                        return op["finished_at"], "operation:cancel job"
            else:
                for op in operations:
                    desc = (op.get("description") or "").lower()
                    msg = ((op.get("status") or {}).get("message") or "").lower()
                    if desc == "create job" and op.get("finished_at") and "startup was interrupted" in msg:
                        return op["finished_at"], "operation:create job (startup interrupted)"
        except Exception as exc:
            print(f"  (note: operation lookup failed for {job_id}: {exc})", flush=True)
    return observed_iso, "observed_terminal_at"


def compute_peak_parallel(
    attempts: list[dict[str, Any]],
    start_key: str,
    end_key: str,
) -> int:
    """Exact sweep-line peak concurrency over [start_key, end_key] intervals."""
    events: list[tuple[datetime, int]] = []
    for att in attempts:
        s = parse_dt(att.get(start_key))
        e = parse_dt(att.get(end_key))
        if s is None or e is None or e <= s:
            continue
        # Process end events (-1) before start events (+1) on exact timestamp ties
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda pair: (pair[0], pair[1]))
    current = peak = 0
    for _, delta in events:
        current += delta
        if current > peak:
            peak = current
    return peak


def estimated_gpu_usd_so_far(attempts: list[dict[str, Any]], now_dt: datetime) -> float:
    total_s = 0.0
    for att in attempts:
        if att.get("elapsed_s") is not None:
            total_s += float(att["elapsed_s"])
        else:
            created = parse_dt(att.get("created_at") or att.get("submitted_at"))
            if created is not None:
                total_s += max(0.0, (now_dt - created).total_seconds())
    return total_s / 3600.0 * config.SPOT_RATE_USD_HR


def clear_unsubmitted_receipt(batch: SpotBatch, label: str, job_name: str, is_pausing: bool) -> None:
    """Remove receipt/pause checkpoint ONLY if the Job was confirmed not created."""
    receipt = batch.folder / f"{label}-job.json"
    pause_file = batch.folder / f"{label}-pause.txt"
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if "job_id" in saved:
            return
        try:
            cli("ai", "job", "get-by-name", "--name", job_name, "--parent-id", batch.project, "--format", "json")
            # Exists on Nebius — leave receipt for submit_once reconciliation
            return
        except RuntimeError:
            receipt.unlink(missing_ok=True)
    if is_pausing and pause_file.exists() and not receipt.exists():
        pause_file.unlink(missing_ok=True)


def is_capacity_or_quota_error(message: str) -> bool:
    low = message.lower()
    return any(
        token in low
        for token in (
            "quota",
            "resourceexhausted",
            "resource exhausted",
            "no capacity",
            "insufficient",
            "out of capacity",
            "temporarily unavailable",
            "rate limit",
            "too many requests",
        )
    )


def load_all_shards() -> dict[int, list[dict[str, str]]]:
    shards: dict[int, list[dict[str, str]]] = {}
    total = 0
    for idx in range(1, config.NUM_SHARDS + 1):
        path = config.SHARDS_DIR / f"shard_{idx:02d}.csv"
        rows = read_rows(path)
        assert len(rows) == config.SHARD_SIZE, f"{path} has {len(rows)} rows, expected {config.SHARD_SIZE}"
        shards[idx] = rows
        total += len(rows)
    assert total == config.TOTAL_RECORDS, f"Expected {config.TOTAL_RECORDS} orders across shards, got {total}"
    return shards


def record_attempt_terminal(
    att: dict[str, Any],
    info: dict[str, Any],
    observed_iso: str,
) -> None:
    if att.get("terminal_recorded"):
        return
    status = info.get("status") or {}
    meta = info.get("metadata") or {}
    created_at = meta.get("created_at") or att["submitted_at"]
    started_at = status.get("started_at")
    finished_at, basis = resolve_finished_at(att["job_id"], info, observed_iso)
    created_dt = parse_dt(created_at)
    finished_dt = parse_dt(finished_at)
    elapsed_s = max(0.0, (finished_dt - created_dt).total_seconds()) if (created_dt and finished_dt) else 0.0
    att.update(
        state=status.get("state", "UNKNOWN"),
        created_at=created_at,
        started_at=started_at,
        finished_at=finished_at,
        finish_time_basis=basis,
        observed_terminal_at=observed_iso,
        elapsed_s=round(elapsed_s, 3),
        gpu_usd=round(elapsed_s / 3600.0 * config.SPOT_RATE_USD_HR, 6),
        terminal_recorded=True,
    )


def save_telemetry_snapshot(
    *,
    first_job_submitted_at: str,
    stop_reason: str | None,
    attempts: list[dict[str, Any]],
    order_sources: dict[str, dict[str, str]],
    shard01_interrupted: bool,
    shard01_label: str | None,
    shard01_job_id: str | None,
    completed_before_interruption: list[str],
    generated_on_resume: list[str],
    regenerated_ids: list[str],
    fingerprints_verified: bool | None,
    max_observed_running: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_gpu_usd = sum(float(a["gpu_usd"]) for a in attempts if a.get("gpu_usd") is not None)
    payload: dict[str, Any] = {
        "run_id": config.RUN_ID,
        "bucket": config.BUCKET,
        "prefix": config.PREFIX,
        "region": config.REGION,
        "platform": config.PLATFORM,
        "preset": config.PRESET,
        "spot_usd_per_hour": config.SPOT_RATE_USD_HR,
        "judge_model": VISION_MODEL,
        "judge_usd_per_million": {
            "input_per_m": config.JUDGE_INPUT_PER_M,
            "output_per_m": config.JUDGE_OUTPUT_PER_M,
        },
        "limits": {
            "parallel": config.PARALLEL,
            "budget_usd": config.BUDGET_USD,
            "deadline_minutes": config.DEADLINE_MINUTES,
            "min_acceptance": config.MIN_ACCEPTANCE,
        },
        "first_job_submitted_at": first_job_submitted_at,
        "stop_reason": stop_reason,
        "shard01_interrupted": shard01_interrupted,
        "shard01_label": shard01_label,
        "shard01_job_id": shard01_job_id,
        "completed_before_interruption": completed_before_interruption,
        "generated_on_resume": generated_on_resume,
        "regenerated_ids": regenerated_ids,
        "regenerated_count": len(regenerated_ids),
        "fingerprints_verified": fingerprints_verified,
        "max_observed_running": max_observed_running,
        "peak_parallel_running_jobs": compute_peak_parallel(attempts, "started_at", "finished_at"),
        "peak_parallel_submitted_jobs": compute_peak_parallel(attempts, "created_at", "finished_at"),
        "total_gpu_usd": round(total_gpu_usd, 6),
        "attempts": attempts,
        "order_sources": order_sources,
    }
    if extra:
        payload.update(extra)
    write_json_atomic(TELEMETRY_JSON, payload)
    return payload


def run_gpu_phase(batch: SpotBatch, shards: dict[int, list[dict[str, str]]], pause_after: int) -> dict[str, Any]:
    """Launch all 8 shards, perform planned shard-01 interruption/resume, and auto-recover preemptions."""
    first_dt = datetime.now(UTC)
    first_iso = first_dt.isoformat()
    print(f"\n=== Stage 1: Clock started at {first_iso} ===", flush=True)

    attempts: list[dict[str, Any]] = []
    attempts_by_label: dict[str, dict[str, Any]] = {}
    order_sources: dict[str, dict[str, str]] = {}  # child_id -> {label, job_id, shard_index, sha256, last_modified}
    active: dict[str, dict[str, Any]] = {}
    pending_queue: list[dict[str, Any]] = []
    retry_counts: dict[int, int] = {i: 0 for i in range(1, config.NUM_SHARDS + 1)}
    shard01_pause_attempts = 0

    for idx in range(1, config.NUM_SHARDS + 1):
        pending_queue.append(
            {
                "label": f"shard-{idx:02d}",
                "shard_index": idx,
                "rows": shards[idx],
                "is_pausing": idx == 1,
                "pause_after": pause_after if idx == 1 else None,
                "kind": "initial_pause" if idx == 1 else "initial",
            }
        )

    shard01_interrupted = False
    shard01_label: str | None = None
    shard01_job_id: str | None = None
    before_fps: dict[str, dict[str, str]] = {}
    completed_before_interruption: list[str] = []
    stop_reason: str | None = None
    max_observed_running = 0
    last_state_by_label: dict[str, str] = {}

    def submit_task(task: dict[str, Any]) -> bool:
        nonlocal shard01_pause_attempts
        label = task["label"]
        rows = task["rows"]
        is_pausing = task["is_pausing"]
        job_name = f"{batch.run_id}-{label}"
        try:
            if is_pausing:
                job_id = submit_pausing_worker(batch, label, rows, pause_after=task["pause_after"])
                shard01_pause_attempts += 1
            else:
                job_id = batch.submit(label, rows)
        except RuntimeError as exc:
            msg = str(exc)
            clear_unsubmitted_receipt(batch, label, job_name, is_pausing)
            if is_capacity_or_quota_error(msg):
                print(f"  [queue] Capacity/quota hold for {label}: {msg}", flush=True)
                return False
            raise
        submitted_iso = now_iso()
        info = job_info(job_id)
        att = {
            "label": label,
            "shard_index": task["shard_index"],
            "kind": task["kind"],
            "job_id": job_id,
            "assigned_ids": [r["id"] for r in rows],
            "assigned_count": len(rows),
            "is_pausing": is_pausing,
            "submitted_at": submitted_iso,
            "created_at": (info.get("metadata") or {}).get("created_at", submitted_iso),
            "started_at": (info.get("status") or {}).get("started_at"),
            "finished_at": None,
            "state": (info.get("status") or {}).get("state", "SUBMITTED"),
            "elapsed_s": None,
            "gpu_usd": None,
            "terminal_recorded": False,
        }
        attempts.append(att)
        attempts_by_label[label] = att
        active[label] = att
        print(f"Submitted {label} -> {job_id} ({len(rows)} orders, kind={task['kind']})", flush=True)
        return True

    def drain_queue() -> None:
        if stop_reason is not None:
            return
        deferred: list[dict[str, Any]] = []
        while pending_queue and len(active) < config.PARALLEL:
            elapsed_min = (datetime.now(UTC) - first_dt).total_seconds() / 60.0
            if elapsed_min >= config.DEADLINE_MINUTES:
                print(f"Deadline ({config.DEADLINE_MINUTES} min) reached; halting new submissions.", flush=True)
                return
            est_usd = estimated_gpu_usd_so_far(attempts, datetime.now(UTC))
            if est_usd >= config.BUDGET_USD:
                print(f"Budget (${config.BUDGET_USD:.2f}) reached; halting new submissions.", flush=True)
                return
            task = pending_queue.pop(0)
            if not submit_task(task):
                deferred.append(task)
                break  # back off until next poll cycle
        if deferred:
            pending_queue[:0] = deferred

    def absorb_completed_from_attempt(att: dict[str, Any], fps: dict[str, dict[str, str]]) -> None:
        for cid, meta in fps.items():
            if cid not in order_sources:
                order_sources[cid] = {
                    "label": att["label"],
                    "job_id": att["job_id"],
                    "shard_index": att["shard_index"],
                    "key": meta["key"],
                    "sha256": meta["sha256"],
                    "last_modified": meta["last_modified"],
                }

    def enqueue_missing_retry(shard_idx: int, label_prefix: str = "retry") -> None:
        shard_rows = shards[shard_idx]
        missing = [r for r in shard_rows if r["id"] not in order_sources]
        if not missing:
            return
        if retry_counts[shard_idx] >= MAX_RETRIES_PER_SHARD:
            print(
                f"WARNING: shard-{shard_idx:02d} still missing {len(missing)} orders after "
                f"{MAX_RETRIES_PER_SHARD} retries: {[r['id'] for r in missing]}",
                flush=True,
            )
            return
        retry_counts[shard_idx] += 1
        rnum = retry_counts[shard_idx]
        if label_prefix == "resume":
            retry_label = "shard-01-resume"
            csv_path = config.SHARDS_DIR / "shard_01_remaining.csv"
            kind = "resume"
        else:
            retry_label = f"shard-{shard_idx:02d}-retry-{rnum}"
            csv_path = config.SHARDS_DIR / f"shard_{shard_idx:02d}_retry_{rnum}.csv"
            kind = "retry"
        write_shard(csv_path, missing)
        print(
            f"Enqueuing {retry_label} ({len(missing)} missing orders: "
            f"{missing[0]['id']}..{missing[-1]['id']}) -> {csv_path.name}",
            flush=True,
        )
        pending_queue.append(
            {
                "label": retry_label,
                "shard_index": shard_idx,
                "rows": missing,
                "is_pausing": False,
                "pause_after": None,
                "kind": kind,
            }
        )

    def cancel_all_active(reason: str) -> None:
        print(f"Cancelling {len(active)} active Job(s) due to {reason}...", flush=True)
        for lbl, att in list(active.items()):
            try:
                cancel_and_wait(att["job_id"], lbl)
                info = job_info(att["job_id"])
                record_attempt_terminal(att, info, now_iso())
            except Exception as exc:
                print(f"  ERROR cancelling {lbl} ({att['job_id']}): {exc}", flush=True)
            finally:
                active.pop(lbl, None)

    try:
        drain_queue()
        save_telemetry_snapshot(
            first_job_submitted_at=first_iso,
            stop_reason=stop_reason,
            attempts=attempts,
            order_sources=order_sources,
            shard01_interrupted=shard01_interrupted,
            shard01_label=shard01_label,
            shard01_job_id=shard01_job_id,
            completed_before_interruption=completed_before_interruption,
            generated_on_resume=[],
            regenerated_ids=[],
            fingerprints_verified=None,
            max_observed_running=max_observed_running,
        )

        print("\n=== Stage 2 & 3: Monitoring Jobs, Planned Interruption, & Auto-Recovery ===", flush=True)
        while active or pending_queue:
            now_dt = datetime.now(UTC)
            elapsed_min = (now_dt - first_dt).total_seconds() / 60.0
            est_usd = estimated_gpu_usd_so_far(attempts, now_dt)

            if elapsed_min >= config.DEADLINE_MINUTES:
                stop_reason = "job_timeout"
                cancel_all_active(stop_reason)
                break
            if est_usd >= config.BUDGET_USD:
                stop_reason = "budget_limit"
                cancel_all_active(stop_reason)
                break

            running_now = 0
            for label in list(active.keys()):
                att = active[label]
                job_id = att["job_id"]
                info = job_info(job_id)
                status = info.get("status") or {}
                meta = info.get("metadata") or {}
                state = status.get("state", "UNKNOWN")
                att["state"] = state
                att["created_at"] = meta.get("created_at") or att["created_at"]
                if status.get("started_at"):
                    att["started_at"] = status["started_at"]

                if last_state_by_label.get(label) != state:
                    print(
                        f"[{elapsed_min:5.2f}m] {label} ({job_id}): {last_state_by_label.get(label, 'NEW')} -> {state}",
                        flush=True,
                    )
                    last_state_by_label[label] = state

                if state == "RUNNING":
                    running_now += 1

                # Handle planned interruption on pausing shard-01 worker
                if att["is_pausing"] and not shard01_interrupted:
                    raw_count = sum(1 for _ in picture_keys(batch, label))
                    if raw_count >= pause_after or (state in TERMINAL and raw_count > 0):
                        fps = verified_fingerprints(batch, label)
                        if len(fps) >= pause_after or (state in TERMINAL and fps):
                            print(
                                f"\n--- Stage 2: Interrupting {label} ({job_id}) with "
                                f"{len(fps)} complete verified PNG(s) ---",
                                flush=True,
                            )
                            term_state = cancel_and_wait(job_id, label)
                            info_after = job_info(job_id)
                            record_attempt_terminal(att, info_after, now_iso())
                            print(f"{label} reached terminal state: {term_state}", flush=True)

                            # Re-scan after Job is fully stopped to capture final complete PNGs
                            before_fps = verified_fingerprints(batch, label)
                            assert before_fps, f"{label} had no complete PNGs after cancellation!"
                            write_json_atomic(BEFORE_RESUME_JSON, before_fps)
                            save_batch_json(batch, "before-resume.json", before_fps)

                            completed_before_interruption = sorted(before_fps.keys())
                            shard01_interrupted = True
                            shard01_label = label
                            shard01_job_id = job_id
                            absorb_completed_from_attempt(att, before_fps)
                            active.pop(label, None)
                            print(
                                f"Saved before-resume.json with {len(completed_before_interruption)} "
                                f"complete IDs: {completed_before_interruption}",
                                flush=True,
                            )
                            enqueue_missing_retry(1, label_prefix="resume")
                            continue

                    if state in TERMINAL and raw_count == 0:
                        record_attempt_terminal(att, info, now_iso())
                        active.pop(label, None)
                        print(
                            f"WARNING: pausing {label} ({job_id}) ended in {state} with 0 PNGs.",
                            flush=True,
                        )
                        if shard01_pause_attempts < MAX_RETRIES_PER_SHARD:
                            next_num = shard01_pause_attempts + 1
                            pending_queue.insert(
                                0,
                                {
                                    "label": f"shard-01-p{next_num}",
                                    "shard_index": 1,
                                    "rows": shards[1],
                                    "is_pausing": True,
                                    "pause_after": pause_after,
                                    "kind": "initial_pause_retry",
                                },
                            )
                        else:
                            stop_reason = "shard01_pause_failed"
                        continue

                # Handle normal or resume/retry terminal Jobs
                if state in TERMINAL:
                    record_attempt_terminal(att, info, now_iso())
                    active.pop(label, None)
                    fps = verified_fingerprints(batch, label)
                    absorb_completed_from_attempt(att, fps)
                    shard_idx = att["shard_index"]
                    shard_done = sum(1 for r in shards[shard_idx] if r["id"] in order_sources)
                    print(
                        f"  Finished {label} ({state}, {att['elapsed_s']:.1f}s, "
                        f"${att['gpu_usd']:.4f}): {len(fps)} valid PNG(s) saved; "
                        f"shard-{shard_idx:02d} now {shard_done}/25, total {len(order_sources)}/200",
                        flush=True,
                    )
                    if shard_done < config.SHARD_SIZE:
                        enqueue_missing_retry(shard_idx, label_prefix="retry")

            if running_now > max_observed_running:
                max_observed_running = running_now

            drain_queue()
            save_telemetry_snapshot(
                first_job_submitted_at=first_iso,
                stop_reason=stop_reason,
                attempts=attempts,
                order_sources=order_sources,
                shard01_interrupted=shard01_interrupted,
                shard01_label=shard01_label,
                shard01_job_id=shard01_job_id,
                completed_before_interruption=completed_before_interruption,
                generated_on_resume=[],
                regenerated_ids=[],
                fingerprints_verified=None,
                max_observed_running=max_observed_running,
            )

            if active or pending_queue:
                time.sleep(POLL_INTERVAL_S)

    except BaseException:
        if active:
            cancel_all_active("unhandled_exception_or_interrupt")
            save_telemetry_snapshot(
                first_job_submitted_at=first_iso,
                stop_reason="controller_error",
                attempts=attempts,
                order_sources=order_sources,
                shard01_interrupted=shard01_interrupted,
                shard01_label=shard01_label,
                shard01_job_id=shard01_job_id,
                completed_before_interruption=completed_before_interruption,
                generated_on_resume=[],
                regenerated_ids=[],
                fingerprints_verified=None,
                max_observed_running=max_observed_running,
            )
        raise

    # === Stage 4: Zero-Redraw & Fingerprint Verification ===
    print("\n=== Stage 4: Zero-Redraw & Fingerprint Verification ===", flush=True)
    resume_labels = [
        att["label"]
        for att in attempts
        if att["shard_index"] == 1 and att["kind"] in {"resume", "retry"}
    ]
    drawn_on_resume: set[str] = set()
    resume_fps_all: dict[str, dict[str, str]] = {}
    for rlabel in resume_labels:
        try:
            drawn_ids = drawn_order_ids(batch, rlabel)
            print(f"  {rlabel} metrics_batch.json illustration IDs ({len(drawn_ids)}): {sorted(drawn_ids)}", flush=True)
            drawn_on_resume.update(drawn_ids)
        except RuntimeError as exc:
            print(f"  (note: {rlabel} had no metrics_batch.json: {exc})", flush=True)
        resume_fps_all.update(verified_fingerprints(batch, rlabel))

    generated_on_resume = sorted(drawn_on_resume)
    regenerated_ids = sorted(set(completed_before_interruption).intersection(drawn_on_resume))

    after_originals: dict[str, dict[str, str]] = {}
    fingerprints_verified = False
    if shard01_label and before_fps:
        after_originals = verified_fingerprints(batch, shard01_label)
        fingerprints_verified = after_originals == before_fps
        print(
            f"  Originals ({shard01_label}) fingerprints unchanged: {fingerprints_verified} "
            f"({len(after_originals)}/{len(before_fps)})",
            flush=True,
        )
        sample_id = completed_before_interruption[0]
        print(
            f"  Sample {sample_id} SHA-256 before={before_fps[sample_id]['sha256'][:16]} "
            f"after={after_originals.get(sample_id, {}).get('sha256', 'MISSING')[:16]}",
            flush=True,
        )
    print(f"  Regenerated count: {len(regenerated_ids)} ({regenerated_ids})", flush=True)

    write_json_atomic(
        AFTER_RESUME_JSON,
        {
            "shard01_label": shard01_label,
            "shard01_job_id": shard01_job_id,
            "resume_labels": resume_labels,
            "first": after_originals,
            "resume": resume_fps_all,
            "completed_before_interruption": completed_before_interruption,
            "generated_on_resume": generated_on_resume,
            "regenerated_ids": regenerated_ids,
            "regenerated_count": len(regenerated_ids),
            "fingerprints_verified": fingerprints_verified,
        },
    )

    telemetry = save_telemetry_snapshot(
        first_job_submitted_at=first_iso,
        stop_reason=stop_reason,
        attempts=attempts,
        order_sources=order_sources,
        shard01_interrupted=shard01_interrupted,
        shard01_label=shard01_label,
        shard01_job_id=shard01_job_id,
        completed_before_interruption=completed_before_interruption,
        generated_on_resume=generated_on_resume,
        regenerated_ids=regenerated_ids,
        fingerprints_verified=fingerprints_verified,
        max_observed_running=max_observed_running,
    )
    print(
        f"GPU phase finished: {len(order_sources)}/200 complete PNGs, "
        f"{len(attempts)} Job attempt(s), peak_parallel_running={telemetry['peak_parallel_running_jobs']}, "
        f"est GPU cost=${telemetry['total_gpu_usd']:.4f}",
        flush=True,
    )
    return telemetry


async def run_judge_phase(
    batch: SpotBatch,
    orders_by_id: dict[str, dict[str, str]],
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    """Judge all completed PNGs concurrently with caching and transient-error retries."""
    print("\n=== Stage 5: Async VLM Judge (google/gemma-3-27b-it) ===", flush=True)
    cached: dict[str, dict[str, Any]] = {}
    if JUDGE_REVIEWS_JSON.exists():
        raw = json.loads(JUDGE_REVIEWS_JSON.read_text(encoding="utf-8"))
        cached = raw.get("reviews", raw) if isinstance(raw, dict) else {}
        print(f"Loaded {len(cached)} cached review(s) from {JUDGE_REVIEWS_JSON.name}", flush=True)

    order_sources: dict[str, dict[str, str]] = telemetry["order_sources"]
    completed_ids = sorted(order_sources.keys())
    pending_ids = [cid for cid in completed_ids if cid not in cached]
    print(f"Judging {len(pending_ids)} pending illustration(s) ({len(completed_ids)} completed total)...", flush=True)

    judge = build_gemma_judge()
    sem = asyncio.Semaphore(JUDGE_CONCURRENCY)
    done_count = len(cached)
    lock = asyncio.Lock()

    def persist_reviews() -> None:
        verdicts = Counter(r.get("verdict", "MISSING") for r in cached.values())
        tokens_in = sum(int(r.get("tokens_in", 0)) for r in cached.values())
        tokens_out = sum(int(r.get("tokens_out", 0)) for r in cached.values())
        price = LLMPrice(input_per_m=config.JUDGE_INPUT_PER_M, output_per_m=config.JUDGE_OUTPUT_PER_M)
        write_json_atomic(
            JUDGE_REVIEWS_JSON,
            {
                "judge_model": VISION_MODEL,
                "price_per_million": price.model_dump(),
                "verdicts": dict(verdicts),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "judge_usd": round(price.cost(tokens_in, tokens_out), 6),
                "reviews": cached,
            },
        )

    async def review_one(cid: str) -> None:
        nonlocal done_count
        src = order_sources[cid]
        order = orders_by_id[cid]
        brief = config.christmas_brief(order)
        last_exc: Exception | None = None
        async with sem:
            for attempt in range(1, JUDGE_MAX_ATTEMPTS + 1):
                try:
                    result = await review_picture(
                        batch,
                        src["label"],
                        src["job_id"],
                        order,
                        judge,
                        brief=brief,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt == JUDGE_MAX_ATTEMPTS:
                        print(f"  ERROR judging {cid} after {JUDGE_MAX_ATTEMPTS} attempts: {exc}", flush=True)
                        raise
                    wait_s = 2 ** attempt
                    print(f"  Retrying judge for {cid} (attempt {attempt}/{JUDGE_MAX_ATTEMPTS}, wait {wait_s}s): {exc}", flush=True)
                    await asyncio.sleep(wait_s)
            else:
                raise RuntimeError(f"Judge failed for {cid}: {last_exc}")

        async with lock:
            cached[cid] = result
            done_count += 1
            if done_count % 10 == 0 or done_count == len(completed_ids):
                verdicts = Counter(r.get("verdict", "MISSING") for r in cached.values())
                print(
                    f"  [{done_count}/{len(completed_ids)}] "
                    f"PASS={verdicts['PASS']} RETRY={verdicts['RETRY']} "
                    f"UNPARSEABLE={verdicts['UNPARSEABLE']} OTHER={sum(v for k, v in verdicts.items() if k not in {'PASS','RETRY','UNPARSEABLE'})}",
                    flush=True,
                )
                persist_reviews()

    if pending_ids:
        await asyncio.gather(*(review_one(cid) for cid in pending_ids))
    persist_reviews()

    verdicts = Counter(r.get("verdict", "MISSING") for r in cached.values())
    tokens_in = sum(int(r.get("tokens_in", 0)) for r in cached.values())
    tokens_out = sum(int(r.get("tokens_out", 0)) for r in cached.values())
    price = LLMPrice(input_per_m=config.JUDGE_INPUT_PER_M, output_per_m=config.JUDGE_OUTPUT_PER_M)
    judge_usd = price.cost(tokens_in, tokens_out)
    reviewed = sum(r.get("verdict") not in {"MISSING", "INVALID", None} for r in cached.values())
    accepted = verdicts["PASS"]
    pass_rate = (accepted / reviewed) if reviewed else 0.0
    print(
        f"Judge finished: {accepted}/{reviewed} PASS ({pass_rate:.1%}), "
        f"verdicts={dict(verdicts)}, tokens_in={tokens_in}, tokens_out={tokens_out}, "
        f"judge_usd=${judge_usd:.6f}",
        flush=True,
    )
    return {
        "reviewed_illustrations": reviewed,
        "accepted_illustrations": accepted,
        "pass_rate": round(pass_rate, 4),
        "verdicts": dict(verdicts),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "judge_usd": round(judge_usd, 6),
    }


def write_final_summary(
    batch: SpotBatch,
    telemetry: dict[str, Any],
    judge_stats: dict[str, Any],
) -> dict[str, Any]:
    """Write the exact 12-field homework.md summary.json locally and to S3."""
    print("\n=== Stage 6: Writing Final summary.json ===", flush=True)
    run_ended_dt = datetime.now(UTC)
    first_dt = parse_dt(telemetry["first_job_submitted_at"])
    assert first_dt is not None
    actual_wall_min = round((run_ended_dt - first_dt).total_seconds() / 60.0, 2)

    completed_records = len(telemetry["order_sources"])
    reviewed = judge_stats["reviewed_illustrations"]
    accepted = judge_stats["accepted_illustrations"]
    total_gpu_usd = float(telemetry["total_gpu_usd"])
    judge_usd = float(judge_stats["judge_usd"])
    total_cost_usd = round(total_gpu_usd + judge_usd, 4)

    peak_parallel = max(
        int(telemetry.get("peak_parallel_running_jobs", 0)),
        int(telemetry.get("max_observed_running", 0)),
    )
    if peak_parallel == 0 and telemetry["attempts"]:
        peak_parallel = int(telemetry.get("peak_parallel_submitted_jobs", 0))

    stop_reason = telemetry.get("stop_reason")
    if stop_reason:
        outcome = stop_reason
    elif completed_records < config.TOTAL_RECORDS:
        outcome = "completed_with_missing_records"
    elif reviewed > 0 and (accepted / reviewed) < config.MIN_ACCEPTANCE:
        outcome = "acceptance_rate_below_minimum"
    else:
        outcome = "completed"

    summary = {
        "records": config.TOTAL_RECORDS,
        "completed_records": completed_records,
        "outcome": outcome,
        "job_ids": [att["job_id"] for att in telemetry["attempts"]],
        "peak_parallel_jobs": peak_parallel,
        "actual_wall_min": actual_wall_min,
        "total_cost_usd": total_cost_usd,
        "accepted_illustrations": accepted,
        "reviewed_illustrations": reviewed,
        "completed_before_interruption": telemetry["completed_before_interruption"],
        "generated_on_resume": telemetry["generated_on_resume"],
        "regenerated_count": telemetry["regenerated_count"],
    }

    write_json_atomic(config.SUMMARY_JSON, summary)
    batch.s3.put_object(
        Bucket=batch.bucket,
        Key=f"{batch.prefix}/summary.json",
        Body=(json.dumps(summary, indent=2) + "\n").encode("utf-8"),
        ContentType="application/json",
    )

    telemetry["run_ended_at"] = run_ended_dt.isoformat()
    telemetry["actual_wall_min"] = actual_wall_min
    telemetry["judge_stats"] = judge_stats
    telemetry["total_cost_usd"] = total_cost_usd
    telemetry["outcome"] = outcome
    write_json_atomic(TELEMETRY_JSON, telemetry)

    print(f"Wrote {config.SUMMARY_JSON} and s3://{batch.bucket}/{batch.prefix}/summary.json", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


async def async_main(args: argparse.Namespace) -> None:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if args.resume_judge_only else "w"
    orig_out, orig_err = sys.stdout, sys.stderr
    with RUN_LOG_PATH.open(log_mode, encoding="utf-8") as log_file:
        sys.stdout = Tee(orig_out, log_file)
        sys.stderr = Tee(orig_err, log_file)
        try:
            print(f"=== Homework 3 Runner ({now_iso()}) ===", flush=True)
            print(
                f"RUN_ID={config.RUN_ID} BUCKET={config.BUCKET} PARALLEL={config.PARALLEL} "
                f"BUDGET=${config.BUDGET_USD:.2f} DEADLINE={config.DEADLINE_MINUTES}m "
                f"MIN_ACCEPTANCE={config.MIN_ACCEPTANCE:.2f}",
                flush=True,
            )
            orders = read_rows(config.ORDERS_CSV)
            assert len(orders) == config.TOTAL_RECORDS
            orders_by_id = {row["id"]: row for row in orders}

            batch = SpotBatch(config.BUCKET, run_id=config.RUN_ID)
            batch.show_account()
            await check_judge_account()

            if args.resume_judge_only:
                assert TELEMETRY_JSON.exists(), f"Missing {TELEMETRY_JSON}; cannot resume judge only."
                telemetry = json.loads(TELEMETRY_JSON.read_text(encoding="utf-8"))
                # Refresh any CANCELLED attempt that previously recorded operation:create job
                updated = False
                for att in telemetry.get("attempts", []):
                    if (
                        att.get("state") in {"CANCELLED", "CANCELED"}
                        and att.get("finish_time_basis") == "operation:create job"
                    ):
                        info = job_info(att["job_id"])
                        fin_at, basis = resolve_finished_at(
                            att["job_id"], info, att.get("observed_terminal_at") or now_iso()
                        )
                        c_dt = parse_dt(att["created_at"])
                        f_dt = parse_dt(fin_at)
                        elapsed_s = max(0.0, (f_dt - c_dt).total_seconds()) if (c_dt and f_dt) else 0.0
                        old_s = att["elapsed_s"]
                        att["finished_at"] = fin_at
                        att["finish_time_basis"] = basis
                        att["elapsed_s"] = round(elapsed_s, 3)
                        att["gpu_usd"] = round(elapsed_s / 3600.0 * config.SPOT_RATE_USD_HR, 6)
                        print(
                            f"Corrected {att['label']} ({att['job_id']}) finish time via {basis}: "
                            f"{old_s:.1f}s -> {att['elapsed_s']:.1f}s (${att['gpu_usd']:.6f})",
                            flush=True,
                        )
                        updated = True
                if updated:
                    telemetry["total_gpu_usd"] = round(
                        sum(float(a["gpu_usd"]) for a in telemetry["attempts"] if a.get("gpu_usd") is not None),
                        6,
                    )
                    telemetry["peak_parallel_running_jobs"] = compute_peak_parallel(
                        telemetry["attempts"], "started_at", "finished_at"
                    )
                    write_json_atomic(TELEMETRY_JSON, telemetry)
                print(
                    f"Resuming judge only from {TELEMETRY_JSON} "
                    f"({len(telemetry['order_sources'])} completed PNGs, 0 GPU calls).",
                    flush=True,
                )
            else:
                shards = load_all_shards()
                telemetry = run_gpu_phase(batch, shards, pause_after=args.pause_after)

            judge_stats = await run_judge_phase(batch, orders_by_id, telemetry)
            write_final_summary(batch, telemetry, judge_stats)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Homework 3 end-to-end (200 orders, 8 Spot H100 shards).")
    parser.add_argument(
        "--resume-judge-only",
        action="store_true",
        help="Skip GPU jobs and resume VLM judging from homework3/out/jobs_telemetry.json.",
    )
    parser.add_argument(
        "--pause-after",
        type=int,
        default=5,
        help="Number of complete PNGs to save on shard-01 before planned cancellation (default: 5).",
    )
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
