"""Configuration and shared helpers for Homework 3: Christmas Storybook Batch Run."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure Homebrew binaries (nebius, aws) are on PATH for batch_jobs subprocess calls
_path_parts = os.environ.get("PATH", "").split(os.pathsep)
if "/opt/homebrew/bin" not in _path_parts:
    os.environ["PATH"] = f"/opt/homebrew/bin{os.pathsep}{os.environ.get('PATH', '')}".rstrip(
        os.pathsep
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
HW3_DIR = Path(__file__).resolve().parent
MOD1_CODE = REPO_ROOT / "01-consistent-media-generation-on-serverless-gpus" / "code"
MOD2_CODE = REPO_ROOT / "02-multi-agent-media-workflows" / "code"
MOD3_CODE = REPO_ROOT / "03-batch-media-generation-at-scale" / "code"
SOURCE_KIDS_CSV = REPO_ROOT / "examples" / "mediafactory" / "data" / "kids.csv"
MOD1_ASSETS_KIDS_CSV = (
    REPO_ROOT / "01-consistent-media-generation-on-serverless-gpus" / "assets" / "kids.csv"
)
DATA_DIR = HW3_DIR / "data"
SHARDS_DIR = DATA_DIR / "shards"
ORDERS_CSV = DATA_DIR / "orders_200.csv"
OUT_DIR = HW3_DIR / "out"
SUMMARY_JSON = OUT_DIR / "summary.json"

# Nebius Object Storage & Batch Job settings (matches SpotBatch conventions)
BUCKET = "mru1201-media-gen-hw2"
RUN_ID = "hw3-christmas-200"
PREFIX = f"runs/03-batch-media-generation-at-scale/{RUN_ID}"
REGION = "eu-north1"
PLATFORM = "gpu-h100-sxm"
PRESET = "1gpu-16vcpu-200gb"
DISK_SIZE = "100Gi"
JOB_TIMEOUT = "1h"
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"

# Execution & run-limit policy
PARALLEL = 8
SHARD_SIZE = 25
NUM_SHARDS = 8
TOTAL_RECORDS = 200
BUDGET_USD = 3.00
DEADLINE_MINUTES = 45
MIN_ACCEPTANCE = 0.40

# Reference pricing assumptions (USD)
SPOT_RATE_USD_HR = 0.85
JUDGE_INPUT_PER_M = 0.10
JUDGE_OUTPUT_PER_M = 0.30

# Course Christmas rubric matching batch_costs.picture_brief(kid)
BRIEF = (
    "Christmas storybook illustration for a child's wishlist gift.\n"
    "Must show: the child's wishlist item(s) clearly visible in a snowy Christmas night scene.\n"
    "Must not show: people, faces, lettering, signatures, logos or brand names."
)


def christmas_brief(order: dict[str, str]) -> str:
    """Match batch_costs.picture_brief(kid) from Lesson 3.3 / 3.4."""
    return (
        f"Christmas illustration for a child aged {order['age']}. Scene: {order['prompt']}\n"
        f"Must show: {order['wishlist']}\n"
        "Must not show: people, faces, lettering, signatures, logos or brand names."
    )


def ensure_course_paths() -> None:
    """Add Module 1, 2, and 3 code directories to sys.path without duplicates."""
    for path in (MOD1_CODE, MOD2_CODE, MOD3_CODE):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
