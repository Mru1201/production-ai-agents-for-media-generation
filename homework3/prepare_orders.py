"""Generate and validate 200 Christmas storybook orders and 8 shards for Homework 3.

Preserves exact (id, name, age, wishlist) from examples/mediafactory/data/kids.csv,
populates (wish, greeting, prompt) using the course's existing Christmas storybook
template from 01-consistent-media-generation-on-serverless-gpus/assets/kids.csv,
writes homework3/data/orders_200.csv and homework3/data/shards/shard_01.csv .. shard_08.csv,
and validates every row, k01..k24 parity, and shard partition locally.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HW3_DIR = Path(__file__).resolve().parent
if str(HW3_DIR) not in sys.path:
    sys.path.insert(0, str(HW3_DIR))

from config import (  # noqa: E402
    DATA_DIR,
    MOD1_ASSETS_KIDS_CSV,
    NUM_SHARDS,
    ORDERS_CSV,
    SHARD_SIZE,
    SHARDS_DIR,
    SOURCE_KIDS_CSV,
    TOTAL_RECORDS,
    ensure_course_paths,
)

ensure_course_paths()

from batch_inference import load_kids  # noqa: E402
from batch_jobs import read_rows, write_shard  # noqa: E402
from run_limits import validate_order  # noqa: E402

FIELDNAMES = ["id", "name", "age", "wishlist", "wish", "greeting", "prompt"]


def build_orders(source_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Expand 4-column kids.csv rows using the course's Christmas storybook template."""
    assert len(source_rows) == TOTAL_RECORDS, f"Expected {TOTAL_RECORDS} rows, got {len(source_rows)}"

    orders: list[dict[str, str]] = []
    for src in source_rows:
        order_id = src["id"]
        name = src["name"]
        age = src["age"]
        wishlist = src["wishlist"]

        wish = (
            f"Dear {name}, at {age} you are full of wonder. I heard you wished for {wishlist}, "
            "and my elves are already busy. Merry Christmas!"
        )
        greeting = f"Merry Christmas, {name}! Santa heard you wished for {wishlist}."
        if "," in wishlist:
            prompt = (
                f"A magical Christmas storybook illustration, centered composition. "
                f"The hero objects: {wishlist}, glowing softly, placed on snow under a starry "
                f"night sky. Around them: a small decorated Christmas tree, wrapped presents, "
                f"twinkling lights, gentle falling snow. Warm, vibrant colors, whimsical "
                f"children's-book art style. No people, no faces, no text, no letters, "
                f"no signatures, no logos, no brand names, no characters."
            )
        else:
            prompt = (
                f"A magical Christmas storybook illustration, centered composition. "
                f"The hero object: {wishlist}, glowing softly, placed on snow under a starry "
                f"night sky. Around it: a small decorated Christmas tree, wrapped presents, "
                f"twinkling lights, gentle falling snow. Warm, vibrant colors, whimsical "
                f"children's-book art style. No people, no faces, no text, no letters, "
                f"no signatures, no logos, no brand names, no characters."
            )

        orders.append(
            {
                "id": order_id,
                "name": name,
                "age": age,
                "wishlist": wishlist,
                "wish": wish,
                "greeting": greeting,
                "prompt": prompt,
            }
        )
    return orders


def validate_all(
    source_rows: list[dict[str, str]],
    mod1_rows: list[dict[str, str]],
    orders: list[dict[str, str]],
    orders_csv: Path,
    shard_paths: list[Path],
) -> tuple[int, int]:
    """Validate schema, k01..k24 parity, load_kids, validate_order, and shard partition."""
    assert len(orders) == TOTAL_RECORDS
    assert len(shard_paths) == NUM_SHARDS

    # 1. Exact preservation of source columns
    for src, row in zip(source_rows, orders, strict=True):
        for col in ("id", "name", "age", "wishlist"):
            assert row[col] == src[col], f"Mismatch on {row['id']} column {col}"

    # 2. Unique IDs & non-empty generated text; prompt uniqueness matches wishlist uniqueness
    ids = [row["id"] for row in orders]
    assert len(set(ids)) == TOTAL_RECORDS, "Duplicate IDs found"
    for col in ("wish", "greeting", "prompt"):
        vals = [row[col].strip() for row in orders]
        assert all(vals), f"Empty value found in column {col}"

    unique_wishlists = len({row["wishlist"] for row in orders})
    unique_prompts = len({row["prompt"] for row in orders})
    assert unique_prompts == unique_wishlists, (
        f"Expected {unique_wishlists} unique prompts matching wishlists, got {unique_prompts}"
    )

    # 3. Verbatim parity on k01..k24 against Module 1 assets/kids.csv
    for idx in range(24):
        expected = {col: mod1_rows[idx][col] for col in FIELDNAMES}
        actual = {col: orders[idx][col] for col in FIELDNAMES}
        assert actual == expected, f"Parity mismatch on {expected['id']}:\n  actual={actual}\n  expected={expected}"

    # 4. Validate full CSV with load_kids + read_rows + validate_order
    loaded_all = load_kids(TOTAL_RECORDS, path=orders_csv)
    assert len(loaded_all) == TOTAL_RECORDS
    read_all = read_rows(orders_csv)
    assert len(read_all) == TOTAL_RECORDS
    for row in read_all:
        validate_order(row)

    # 5. Validate all 8 shards are disjoint and cover k01..k200 exactly
    seen_ids: list[str] = []
    for shard_path in shard_paths:
        shard_loaded = load_kids(SHARD_SIZE, path=shard_path)
        assert len(shard_loaded) == SHARD_SIZE, f"{shard_path.name} had {len(shard_loaded)} rows"
        shard_rows = read_rows(shard_path)
        assert len(shard_rows) == SHARD_SIZE
        for row in shard_rows:
            validate_order(row)
            seen_ids.append(row["id"])

    expected_ids = [row["id"] for row in source_rows]
    assert len(seen_ids) == TOTAL_RECORDS
    assert len(set(seen_ids)) == TOTAL_RECORDS
    assert seen_ids == expected_ids, "Shards do not match original row order and IDs"
    return unique_wishlists, unique_prompts


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    with SOURCE_KIDS_CSV.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    with MOD1_ASSETS_KIDS_CSV.open(newline="", encoding="utf-8") as stream:
        mod1_rows = list(csv.DictReader(stream))

    orders = build_orders(source_rows)

    with ORDERS_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(orders)

    shard_paths: list[Path] = []
    for shard_idx in range(NUM_SHARDS):
        start = shard_idx * SHARD_SIZE
        shard_rows = orders[start : start + SHARD_SIZE]
        shard_path = SHARDS_DIR / f"shard_{shard_idx + 1:02d}.csv"
        write_shard(shard_path, shard_rows)
        shard_paths.append(shard_path)

    unique_wishlists, unique_prompts = validate_all(
        source_rows, mod1_rows, orders, ORDERS_CSV, shard_paths
    )

    print(f"Wrote {ORDERS_CSV} ({len(orders)} rows, {len(FIELDNAMES)} columns)")
    print(f"Wrote {len(shard_paths)} shards in {SHARDS_DIR} ({SHARD_SIZE} rows each)")
    print("Validation PASSED:")
    print("  - Exact (id, name, age, wishlist) preserved from examples/mediafactory/data/kids.csv")
    print(f"  - {unique_prompts}/{unique_wishlists} unique prompts matching unique wishlists")
    print("  - 24/24 exact verbatim parity on k01..k24 with Module 1 assets/kids.csv")
    print("  - load_kids(200) and run_limits.validate_order passed on full CSV")
    print("  - load_kids(25) and run_limits.validate_order passed on all 8 disjoint shards")

    print("\nSample rows:")
    for sample_id in ("k01", "k100", "k200"):
        row = next(r for r in orders if r["id"] == sample_id)
        print(f"\n[{row['id']}] name={row['name']!r} age={row['age']} wishlist={row['wishlist']!r}")
        print(f"  wish:     {row['wish']}")
        print(f"  greeting: {row['greeting']}")
        print(f"  prompt:   {row['prompt']}")


if __name__ == "__main__":
    main()
