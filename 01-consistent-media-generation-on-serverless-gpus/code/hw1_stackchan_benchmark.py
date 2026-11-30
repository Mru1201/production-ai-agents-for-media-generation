"""Homework 1 benchmark: generate 10 Stackchan OLED expression sprites on a Nebius Sana Endpoint.

Reads ``BASE_URL`` and ``TOKEN`` from ``.env`` alongside this script (or the process
environment), runs 1 warmup request (excluded from latency stats) followed by 10 measured
``/v1/images/generations`` requests, saves PNG outputs and ``metrics.json``, and prints
the Lesson 1.5 fixed/marginal cost breakdown and fal.ai breakeven.

Pass ``--analyze-only`` to compute and print the cost report from an existing
``hw1_stackchan_outputs/metrics.json`` without calling any Endpoint.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL_ID = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
WARMUP_SEED = 42
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "hw1_stackchan_outputs"
DEFAULT_ENV_FILE = Path(__file__).resolve().parent / ".env"

# Lesson 1.5 measured baseline on Preemptible NVIDIA L40S (sana-endpoint-7, eu-north1)
DEFAULT_T_FIXED_SEC = 172.8  # 9.1 s container start + 163.7 s Sana 1.6B weight load
DEFAULT_GPU_RATE_USD_HR = 0.89
DEFAULT_TOTAL_RATE_USD_HR = 0.90  # GPU ($0.89/hr) + 100 GiB disk ($0.01/hr)
FAL_SANA_API_USD = 0.003  # https://fal.ai/models/fal-ai/sana

WARMUP_PROMPT = (
    "Minimalist kawaii desktop companion robot face on pure black OLED screen, "
    "centered glowing cyan eyes and small neutral smile, crisp vector flat illustration, "
    "high contrast, clean silhouette, no text, no watermark"
)

STACKCHAN_EXPRESSIONS: list[tuple[int, str]] = [
    (
        101,
        "Minimalist kawaii desktop robot face on pure black OLED screen, bright glowing cyan "
        "round eyes and happy smile, crisp flat vector illustration for 320x240 display, "
        "centered, high contrast, no text",
    ),
    (
        102,
        "Minimalist cute companion robot head on pure black OLED background, pastel blue "
        "expressive eyes with tiny pink smile, smooth rounded visor, clean vector art for "
        "320x240 screen, centered, no text",
    ),
    (
        103,
        "Minimalist desktop robot face on pure black OLED screen, sleepy half-closed white "
        "eyes and flat tired mouth, monochrome dark gray chassis, clean flat illustration "
        "for 320x240 display, centered, no text",
    ),
    (
        104,
        "Minimalist cute companion robot face on clean dark-visor head, curious wide glowing "
        "purple anime eyes and small open mouth, clean vector icon style for 320x240 OLED, "
        "centered, no text",
    ),
    (
        105,
        "Minimalist kawaii chibi robot character on pure black OLED background, glowing pink "
        "eyes and tiny cyan chest emblem, crisp vector sprite for 320x240 display, centered, "
        "high contrast, no text",
    ),
    (
        106,
        "Minimalist cute robot head with small antennas on pure black OLED background, surprised "
        "wide pink-rimmed eyes with sparkling highlights, clean flat vector illustration for "
        "320x240 screen, centered, no text",
    ),
    (
        107,
        "Minimalist friendly desktop robot face on pure black OLED background, bright cyan eyes "
        "and playful cat-like w-shaped smile, silver rounded visor, crisp vector art for "
        "320x240 display, centered, no text",
    ),
    (
        108,
        "Minimalist cheerful robot head on pure black OLED background, glowing pink circular "
        "eyes and bright smile, cyan side ear modules, clean vector sprite for 320x240 "
        "display, centered, no text",
    ),
    (
        109,
        "Minimalist sleek companion robot character on dark background, glowing magenta-white "
        "focused eyes and subtle cyan mouth line, clean vector illustration for 320x240 OLED, "
        "centered, no text",
    ),
    (
        110,
        "Minimalist joyful kawaii robot head on pure black OLED background, happy squinting "
        "pink eyes and big white laughing mouth, cyan and pink accents, crisp vector sprite "
        "for 320x240 display, centered, no text",
    ),
]


def load_dotenv(path: Path) -> dict[str, str]:
    """Read KEY=VALUE pairs from a local .env file without mutating the file."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def resolve_endpoint_config(env_file: Path) -> tuple[str, str]:
    """Resolve BASE_URL and TOKEN from .env or environment variables."""
    env_vals = load_dotenv(env_file)
    base_url = (env_vals.get("BASE_URL") or os.getenv("BASE_URL") or "").strip()
    token = (env_vals.get("TOKEN") or os.getenv("TOKEN") or "").strip()
    if not base_url:
        raise SystemExit(
            f"Missing BASE_URL. Set BASE_URL in {env_file} or as an environment variable."
        )
    if not token:
        raise SystemExit(
            f"Missing TOKEN. Set TOKEN in {env_file} or as an environment variable."
        )
    base_url = base_url.rstrip("/").removesuffix("/v1")
    return base_url, token


def post_image_generation(
    post_url: str,
    token: str,
    prompt: str,
    *,
    seed: int,
    size: str = "1024x1024",
    steps: int = 20,
    guidance_scale: float = 4.5,
    timeout: int = 300,
) -> tuple[int, float, dict]:
    """Call an OpenAI-compatible /v1/images/generations endpoint and return status, latency, JSON."""
    payload = {
        "model": MODEL_ID,
        "prompt": prompt,
        "size": size,
        "n": 1,
        "response_format": "b64_json",
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
    }
    req = urllib.request.Request(
        post_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = resp.status
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", errors="replace") if exc.fp else ""
        raise RuntimeError(f"HTTP {exc.code} from {post_url}: {detail}") from exc
    latency_sec = round(time.perf_counter() - t0, 4)
    return status_code, latency_sec, body


def decode_and_save_png(body: dict, out_path: Path) -> None:
    """Decode b64_json from /v1/images/generations response and validate PNG magic header."""
    png_bytes = base64.b64decode(body["data"][0]["b64_json"], validate=True)
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Response did not decode to a valid PNG for {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)


def run_benchmark(
    *,
    env_file: Path,
    output_dir: Path,
    save_raw: bool = False,
) -> dict:
    """Execute 1 warmup + 10 measured Stackchan generations and write metrics.json."""
    base_url, token = resolve_endpoint_config(env_file)
    post_url = f"{base_url}/v1/images/generations"
    output_dir.mkdir(parents=True, exist_ok=True)
    rel_dir = output_dir.name

    raw_handle = None
    if save_raw:
        raw_handle = (output_dir / "raw_responses.jsonl").open("w", encoding="utf-8")

    try:
        print(f"Running warmup (seed={WARMUP_SEED}) against {post_url} ...")
        w_status, w_lat, w_body = post_image_generation(
            post_url, token, WARMUP_PROMPT, seed=WARMUP_SEED
        )
        warmup_record = {
            "tag": "warmup",
            "seed": WARMUP_SEED,
            "status_code": w_status,
            "latency_sec": w_lat,
            "image_saved": None,
            "decoded": False,
        }
        if raw_handle is not None:
            raw_handle.write(
                json.dumps(
                    {
                        "record": warmup_record,
                        "response_preview": json.dumps(w_body)[:512],
                    }
                )
                + "\n"
            )
        print(f"  warmup: HTTP {w_status} in {w_lat:.4f} s (excluded from stats)")

        runs: list[dict] = []
        latencies_sec: list[float] = []
        for idx, (seed, prompt) in enumerate(STACKCHAN_EXPRESSIONS, start=1):
            tag = f"asset_{idx:02d}"
            filename = f"stackchan_{idx:02d}.png"
            out_path = output_dir / filename
            status, lat, body = post_image_generation(post_url, token, prompt, seed=seed)
            decode_and_save_png(body, out_path)
            rec = {
                "tag": tag,
                "seed": seed,
                "status_code": status,
                "latency_sec": lat,
                "image_saved": f"{rel_dir}/{filename}",
                "decoded": True,
            }
            runs.append(rec)
            latencies_sec.append(lat)
            if raw_handle is not None:
                raw_handle.write(
                    json.dumps(
                        {
                            "record": rec,
                            "response_preview": json.dumps(body)[:512],
                        }
                    )
                    + "\n"
                )
            print(f"  {tag} (seed={seed}): HTTP {status} in {lat:.4f} s -> {out_path.name}")
    finally:
        if raw_handle is not None:
            raw_handle.close()

    metrics = {
        "working_post_url": post_url,
        "warmup": warmup_record,
        "runs": runs,
        "successful_count": len(runs),
        "latencies_sec": latencies_sec,
        "median_sec": round(statistics.median(latencies_sec), 4),
        "mean_sec": round(statistics.mean(latencies_sec), 4),
        "total_gen_sec": round(sum(latencies_sec), 4),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")
    return metrics


def compute_cost_report(
    latencies_sec: list[float],
    *,
    t_fixed_sec: float = DEFAULT_T_FIXED_SEC,
    hourly_rate_usd: float = DEFAULT_GPU_RATE_USD_HR,
    api_price_usd: float = FAL_SANA_API_USD,
) -> dict[str, float | int]:
    """Compute Lesson 1.5 fixed overhead F, marginal cost c, N=1000 cost, and API breakeven."""
    rate_per_sec = hourly_rate_usd / 3600.0
    t_gen_median = statistics.median(latencies_sec)
    fixed_usd = rate_per_sec * t_fixed_sec
    marginal_usd = rate_per_sec * t_gen_median
    cost_n1000 = fixed_usd / 1000.0 + marginal_usd
    breakeven_n = (
        max(1, math.ceil(fixed_usd / (api_price_usd - marginal_usd)))
        if api_price_usd > marginal_usd
        else 0
    )
    return {
        "hourly_rate_usd": hourly_rate_usd,
        "t_fixed_sec": t_fixed_sec,
        "t_gen_median_sec": t_gen_median,
        "fixed_usd": fixed_usd,
        "marginal_usd": marginal_usd,
        "cost_at_1000_usd": cost_n1000,
        "breakeven_assets": breakeven_n,
    }


def print_cost_summary(
    metrics: dict,
    *,
    t_fixed_sec: float = DEFAULT_T_FIXED_SEC,
    gpu_rate_usd_hr: float = DEFAULT_GPU_RATE_USD_HR,
    total_rate_usd_hr: float = DEFAULT_TOTAL_RATE_USD_HR,
    api_price_usd: float = FAL_SANA_API_USD,
) -> None:
    """Print latency and Lesson 1.5 cost metrics from a benchmark metrics dict."""
    latencies = metrics["latencies_sec"]
    gpu_report = compute_cost_report(
        latencies,
        t_fixed_sec=t_fixed_sec,
        hourly_rate_usd=gpu_rate_usd_hr,
        api_price_usd=api_price_usd,
    )
    total_report = compute_cost_report(
        latencies,
        t_fixed_sec=t_fixed_sec,
        hourly_rate_usd=total_rate_usd_hr,
        api_price_usd=api_price_usd,
    )
    print("\n=== Homework 1: Stackchan Sana 1.6B Benchmark Summary ===")
    print(f"Model:           {MODEL_ID}")
    print(f"Endpoint POST:   {metrics.get('working_post_url', 'n/a')}")
    print(f"Successful runs: {metrics['successful_count']} (1 warmup excluded)")
    print(f"Median latency:  {metrics['median_sec']:.4f} s")
    print(f"Mean latency:    {metrics['mean_sec']:.4f} s")
    print(f"Total gen time:  {metrics['total_gen_sec']:.4f} s")
    print(f"Fixed cold-start (t_fixed): {t_fixed_sec:.1f} s")
    print(
        f"GPU-only (${gpu_rate_usd_hr:.2f}/hr): "
        f"F=${gpu_report['fixed_usd']:.4f} | "
        f"c=${gpu_report['marginal_usd']:.6f}/asset | "
        f"N=1000 -> ${gpu_report['cost_at_1000_usd']:.6f}/asset | "
        f"breakeven vs fal.ai (${api_price_usd:.3f}): {gpu_report['breakeven_assets']} assets"
    )
    print(
        f"GPU+disk (${total_rate_usd_hr:.2f}/hr): "
        f"F=${total_report['fixed_usd']:.4f} | "
        f"c=${total_report['marginal_usd']:.6f}/asset | "
        f"N=1000 -> ${total_report['cost_at_1000_usd']:.6f}/asset | "
        f"breakeven vs fal.ai (${api_price_usd:.3f}): {total_report['breakeven_assets']} assets"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Path to .env file containing BASE_URL and TOKEN (default: code/.env)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for PNG sprites and metrics.json",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Read existing metrics.json in --output-dir and print cost breakdown without calling Endpoint",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Also save truncated raw response previews to raw_responses.jsonl (git-ignored)",
    )
    parser.add_argument(
        "--t-fixed",
        type=float,
        default=DEFAULT_T_FIXED_SEC,
        help=f"Cold-start + model-load time in seconds (default: {DEFAULT_T_FIXED_SEC})",
    )
    parser.add_argument(
        "--gpu-rate",
        type=float,
        default=DEFAULT_GPU_RATE_USD_HR,
        help=f"Preemptible GPU rate in USD/hr (default: {DEFAULT_GPU_RATE_USD_HR})",
    )
    parser.add_argument(
        "--total-rate",
        type=float,
        default=DEFAULT_TOTAL_RATE_USD_HR,
        help=f"Total GPU + disk rate in USD/hr (default: {DEFAULT_TOTAL_RATE_USD_HR})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.analyze_only:
        metrics_path = args.output_dir / "metrics.json"
        if not metrics_path.is_file():
            raise SystemExit(f"metrics.json not found at {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = run_benchmark(
            env_file=args.env_file,
            output_dir=args.output_dir,
            save_raw=args.save_raw,
        )

    print_cost_summary(
        metrics,
        t_fixed_sec=args.t_fixed,
        gpu_rate_usd_hr=args.gpu_rate,
        total_rate_usd_hr=args.total_rate,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
