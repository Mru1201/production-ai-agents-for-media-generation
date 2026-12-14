# Homework 2: Media Agent

Self-contained execution runners, logs, and generated visual assets for **Module 2: Multi-Agent Media Workflows** (Q1–Q6), keeping the original course files in `../02-multi-agent-media-workflows/code/` unmodified.

## 1. Setup & Commands

1. **Sync Python environment** (repo root):
   ```bash
   uv sync --extra notebooks
   ```
2. **Required environment variables** in `../02-multi-agent-media-workflows/code/.env` (gitignored):
   * `NEBIUS_API_KEY` (Token Factory API key, required for Q1–Q6)
   * `BUCKET` (Nebius Object Storage bucket name without `s3://`, required for Q2–Q3)
   * `S3_ENDPOINT_URL` (optional; defaults to `https://storage.eu-north1.nebius.cloud`)
3. **Run Phase 1 (Q4–Q6, zero GPU calls)** from `02-multi-agent-media-workflows/code/`:
   ```bash
   cd 02-multi-agent-media-workflows/code
   ../../.venv/bin/python ../../homework2/run_q4_q5_q6.py
   ```
4. **Run Phase 2 (Q1–Q3, spot H100 Endpoint + Job)** from `02-multi-agent-media-workflows/code/`:
   ```bash
   cd 02-multi-agent-media-workflows/code
   ../../.venv/bin/python ../../homework2/run_q1_q2_q3.py
   ```

Fixed settings preserved across all runs: spot H100 (`gpu="h100"`, `pricing="spot"`), Sana (`Efficient-Large-Model/Sana_1600M_1024px_diffusers` and `docker.io/mnrozhkov/santa-worker:v0.1.0`), `832x480` keyframe size, `seed=7` in `gen.py`, `MAX_OPTIONS = 4`, and `MODEL_NAME = "zai-org/GLM-5.3-Flash"`.

---

## 2. Q1–Q6 Results Summary

| Question | Topic | Observed Result | Closest Option | Log / Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | Tool calls with an Endpoint (`media_agent`) | `3` tool calls (`271.29` s total) | `3` | [q1_q2_q3_output.txt](q1_q2_q3_output.txt#L10-L30) |
| **Q2** | Images from a Job (`MAX_OPTIONS = 4`, asked for 6) | `4` images (`len(options) = 4`, 2 tool calls) | `4` | [q1_q2_q3_output.txt](q1_q2_q3_output.txt#L33-L47) |
| **Q3** | Cost per image with a Job (`$2.07/hr` spot H100) | `seconds = 217.48` s, `len(paths) = 4`, `job_cost = $0.1250`, **`$0.0313/image`** | `$0.03` | [q1_q2_q3_output.txt](q1_q2_q3_output.txt#L37-L52) |
| **Q4** | Judging with shorter brief (`Must not show: people or faces`) | `2` PASS (`02-first-image.png`: `PASS`, `2b_gift_under_stars.webp`: `RETRY`, `h100_k01_illustration.png`: `PASS`) | `2` | [q4_q5_q6_output.txt](q4_q5_q6_output.txt#L6-L17) |
| **Q5** | Judge consistency (full brief, 5 runs × 3 images) | `15 / 15` matches (`5/5` on each of the 3 images) | `15` | [q4_q5_q6_output.txt](q4_q5_q6_output.txt#L20-L47) |
| **Q6** | Reviews with one batch (`Card(max_batches=1)`) | `len(card.reviews) = 2` (both `RETRY`), **`card.clips = None`** (no video made) | `2` | [q4_q5_q6_output.txt](q4_q5_q6_output.txt#L50-L74) |

---

## 3. Exact Tool-Call Traces

* **Q1 (`media_agent` on spot H100 Endpoint `agent-sana-20261215-013545`)**:
  1. `start_endpoint({"model": "sana"})`
  2. `generate_image({"prompt": "..."})` → `out/quickstart/qwen_20261215-013928_r2m.png`
  3. `stop_endpoint({"model": "sana"})`
* **Q2 / Q3 (`job_agent` on spot H100 Job `aijob-e00srqsp4y7s6j5ft3`, `load_s = 53.2` s, `latency_s = [6.1, 0.6, 0.6, 0.6]`, `seconds = 217.48` s, `$0.0313/image`)**:
  1. `generate_keyframe_options({"prompts": [<6 prompts>]})` → refused via `ModelRetry("Send between 1 and 4 prompts.")` (no Job started)
  2. `generate_keyframe_options({"prompts": [<4 prompts>]})` → `COMPLETED` (`image-0.png` .. `image-3.png`)
* **Q6 (`media_agent` with `Card(max_batches=1)` replay)**:
  1. `generate_keyframe_options({"prompts": [<4 prompts>]})` → returned batch 1 (`2b_gift_under_stars.webp`, `h100_k01_illustration.png`)
  2. `review_image({"image": "2b_gift_under_stars.webp"})` → `RETRY` (person/face visible)
  3. `review_image({"image": "h100_k01_illustration.png"})` → `RETRY` (artist signature in bottom-right corner)
  4. `generate_keyframe_options({"prompts": [<4 revised prompts>]})` → refused (`max_batches=1` limit reached); `generate_video` never ran (`card.clips = None`)

---

## 4. Generated Image Previews

### Q1 — Sana Endpoint Keyframe (`832×480`)

| `qwen_20261215-013928_r2m.png` |
| :---: |
| ![Q1 Leo birthday card keyframe](assets/qwen_20261215-013928_r2m.png) |

### Q2 — Sana Job Keyframe Options (`832×480`, 4 options in 1 Job)

| `image-0.png` | `image-1.png` |
| :---: | :---: |
| ![Q2 option 0](assets/image-0.png) | ![Q2 option 1](assets/image-1.png) |
| **`image-2.png`** | **`image-3.png`** |
| ![Q2 option 2](assets/image-2.png) | ![Q2 option 3](assets/image-3.png) |

---

## 5. Post-Run Nebius Cleanup Verification

Verified after `run_q1_q2_q3.py` finished:

* `nebius ai endpoint list`: `0` `RUNNING` Endpoints and `0` `agent-...` Endpoints remaining (only pre-existing Module 1 `sana-endpoint-7` in `STOPPED` state).
* `nebius ai job list`: `0` active/unfinished Jobs (`aijob-e00srqsp4y7s6j5ft3` in terminal `COMPLETED` state).
