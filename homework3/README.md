# Homework 3: Factory Scale Challenge

Self-contained scripts, input data, telemetry, sample outputs, and `summary.json` for **Module 3: Batch Media Generation at Scale**, leaving the course files in `../03-batch-media-generation-at-scale/` unmodified.

---

## 1. Architecture & Execution Summary

- **Dataset:** 200 orders from `../examples/mediafactory/data/kids.csv` expanded to Module 1's 7-column `KidProfile` schema (`id,name,age,wishlist,wish,greeting,prompt`) in [data/orders_200.csv](data/orders_200.csv), using the course Christmas storybook template (`24/24` verbatim parity on `k01..k24` with `../01-consistent-media-generation-on-serverless-gpus/assets/kids.csv`).
- **Sharding & Compute:** 8 disjoint shards of 25 orders run in parallel (`PARALLEL = 8`) on Nebius Serverless AI Spot H100s (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`, `--preemptible --follows-spot-price`, `--disk-size 100Gi`, `--timeout 1h`, `--restart-policy never`) with `docker.io/mnrozhkov/santa-worker:v0.1.0` (`--step text --step illustration`).
- **Storage:** Existing bucket `mru1201-media-gen-hw2` (`eu-north1`) under prefix `runs/03-batch-media-generation-at-scale/hw3-christmas-200/`.
- **Limits:** `BUDGET_USD = 3.00`, `DEADLINE_MINUTES = 45`, `MIN_ACCEPTANCE = 0.40`.
- **Wall Time & Cost:** **`26.55` min** total wall time (`18.50` min GPU phase + judging and `--resume-judge-only` rerun), **`8` peak parallel Jobs**, **`$0.9045`** estimated total cost (`$0.8865` GPU across 9 Job attempts at `$0.85/hr` + `$0.0179` judge across 200 reviews).

### Reproduction Commands

```bash
uv sync --extra notebooks
.venv/bin/python homework3/prepare_orders.py
.venv/bin/python homework3/run_hw3.py
# Re-run judging only from cached telemetry (0 GPU calls):
.venv/bin/python homework3/run_hw3.py --resume-judge-only
```

Requires the `Mru1201` Nebius CLI profile (`eu-north1`), AWS S3 credentials for `mru1201-media-gen-hw2`, and `NEBIUS_API_KEY` in `../02-multi-agent-media-workflows/code/.env`.

---

## 2. Q1–Q4 Answers

| Question | Metric | Value | Source |
| :--- | :--- | ---: | :--- |
| **Q1** | Elapsed minutes (`first_job_submitted_at` → final outcome) | **`26.55`** | [out/summary.json](out/summary.json) |
| **Q2** | Peak concurrent running Spot Jobs | **`8`** | [out/jobs_telemetry.json](out/jobs_telemetry.json) |
| **Q3** | Estimated total cost (9 GPU attempts + 200 judge reviews, USD) | **`$0.9045`** | [out/summary.json](out/summary.json) |
| **Q4** | Previously saved pictures redrawn by replacement Job | **`0`** | [out/after-resume.json](out/after-resume.json) |

---

## 3. Planned Interruption & Zero-Redraw Proof

Because Sana 1.6B draws 25 illustrations in roughly 25 seconds on an H100, `shard-01` used Module 3's `pause_worker.py` (`pause_after=5`) to pause cleanly before finishing the shard.

- **Interrupted Job:** `shard-01` (`aijob-e00gs77nta14hgwqz2`) saved `k01..k05`, was cancelled via `nebius ai job cancel`, and reached `CANCELLED` (`490.1s`, `$0.1157`).
- **Replacement Job:** `shard-01-resume` (`aijob-e00enmaq4pmtwe6d8p`) received only `k06..k25` (20 missing orders) and finished `COMPLETED` (`408.5s`, `$0.0965`).
- **Zero-Redraw Check:** `shard-01-resume`'s `metrics_batch.json` illustration timings recorded exactly `['k06' .. 'k25']` (`20` IDs). Intersection with `completed_before_interruption` (`['k01'..'k05']`) is empty → **`regenerated_count = 0`**.
- **Original Fingerprints Unchanged (`5/5`):** Every SHA-256 hash and S3 `last_modified` timestamp matched identically between [out/before-resume.json](out/before-resume.json) and [out/after-resume.json](out/after-resume.json):

| Order ID | SHA-256 (first 16 hex) | S3 `last_modified` (UTC) | Changed? |
| :--- | :--- | :--- | :--- |
| `k01` | `0d9b435063485c61` | `2026-12-21T18:16:43+00:00` | No |
| `k02` | `0c530c641f83b5dd` | `2026-12-21T18:16:43+00:00` | No |
| `k03` | `65abdf8ee5003f83` | `2026-12-21T18:16:44+00:00` | No |
| `k04` | `55e0a32e03f55aa1` | `2026-12-21T18:16:45+00:00` | No |
| `k05` | `c85bf73b73c5baa7` | `2026-12-21T18:16:46+00:00` | No |

### Job Attempts

| Label | Job ID | State | Elapsed | GPU Cost (`$0.85/hr`) | Finish Time Basis |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `shard-01` | `aijob-e00gs77nta14hgwqz2` | `CANCELLED` | `490.1s` | `$0.1157` | `operation:cancel job` |
| `shard-02` | `aijob-e00heh9zasg773nczg` | `COMPLETED` | `410.5s` | `$0.0969` | `status.finished_at` |
| `shard-03` | `aijob-e00jkfkfyja1dheqm5` | `COMPLETED` | `407.1s` | `$0.0961` | `status.finished_at` |
| `shard-04` | `aijob-e00gjz0ny8c3dvnf1x` | `COMPLETED` | `406.7s` | `$0.0960` | `status.finished_at` |
| `shard-05` | `aijob-e00pw2hb8e36y0jkvf` | `COMPLETED` | `405.3s` | `$0.0957` | `status.finished_at` |
| `shard-06` | `aijob-e00ge41h10m398j0dn` | `COMPLETED` | `407.0s` | `$0.0961` | `status.finished_at` |
| `shard-07` | `aijob-e00bdz4qrytrvy937f` | `COMPLETED` | `404.3s` | `$0.0955` | `status.finished_at` |
| `shard-08` | `aijob-e00yq7pkyara5jbg60` | `COMPLETED` | `415.3s` | `$0.0980` | `status.finished_at` |
| `shard-01-resume` | `aijob-e00enmaq4pmtwe6d8p` | `COMPLETED` | `408.5s` | `$0.0965` | `status.finished_at` |

---

## 4. Debugging Fixes Applied

1. **`NativeOutput(Review)` for `google/gemma-3-27b-it` on `pydantic-ai v2.71.0`:**
   `module2.live_judge()` uses `PromptedOutput(Review)`, which emits `['system', 'system', 'user']` under `pydantic-ai v2.71.0`. Token Factory's Gemma 3 27B endpoint rejected that with HTTP 400 (`Conversation roles must alternate user/assistant/user/assistant/...`). Switching to `NativeOutput(Review)` inside [run_hw3.py](run_hw3.py) emits `['system', 'user']` while keeping `03-batch-media-generation-at-scale/code/module2.py` unmodified. Judging was re-run with `--resume-judge-only` (`0` extra GPU calls).
2. **`operation:cancel job` finish-time resolution for `CANCELLED` Jobs:**
   Nebius omits `status.finished_at` on cancelled Jobs. The initial `resolve_finished_at` check matched `operation:create job` (`18:13:59Z`) instead of `operation:cancel job` (`18:18:24Z`). Fixing it to prefer `operation:cancel job` on `CANCELLED`/`CANCELED` Jobs corrected `shard-01` duration (`224.7s → 490.1s`), GPU cost (`$0.0531 → $0.1157`), and sweep-line `peak_parallel_jobs` (`7 → 8`).

---

## 5. Judge Telemetry & Sample Outputs

- **Judge:** `google/gemma-3-27b-it` via `batch_costs.review_picture` with `config.christmas_brief(order)` (`asyncio.Semaphore(8)`).
- **Results ([out/judge_reviews.json](out/judge_reviews.json)):** `200` reviewed (`0 UNPARSEABLE`), **`0/200 PASS (0.0%)`**, **`200/200 RETRY`**, `outcome = "acceptance_rate_below_minimum"` (below `MIN_ACCEPTANCE = 0.40`).
- **Tokens & Cost:** `88,023` input tokens (`$0.10/1M`) + `30,444` output tokens (`$0.30/1M`) = **`$0.017936`**.
- **Failure Breakdown:** **`196/200`** flagged a scribbled artist signature in the bottom-right corner produced by Sana at `seed=7` (visually confirmed in `k01`, `k02`, `k06`, and `k100` below). `33/200` also flagged people/faces and `7/200` flagged text/letters.

| `k01` — Emma (`shard-01`, pre-interruption, `RETRY`) | `k02` — Lucas (`shard-01`, pre-interruption, `RETRY`) |
| :---: | :---: |
| ![k01 Emma telescope](assets/k01.png) | ![k02 Lucas train](assets/k02.png) |
| **`k06` — Aino (`shard-01-resume`, post-resume, `RETRY`)** | **`k100` — Victor (`shard-04`, `RETRY`)** |
| ![k06 Aino reindeer](assets/k06.png) | ![k100 Victor planetarium](assets/k100.png) |

---

## 6. Post-Run Cleanup

Re-verified via `nebius ai job list` and `nebius ai endpoint list`:
- **Active Jobs:** `0` (all 9 HW3 Jobs are terminal: `8 COMPLETED`, `1 CANCELLED`).
- **Running Endpoints:** `0` (only pre-existing `sana-endpoint-7` in `STOPPED`).
