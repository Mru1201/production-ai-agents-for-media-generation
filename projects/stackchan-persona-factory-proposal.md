# Capstone Proposal: Stackchan Persona Generator / Factory — Async Serverless GPU Media & Voice Pack Pipeline

---

### 1. Problem and User
- **Who is the user or audience?** Makers, robotics hobbyists, and educators building edge-constrained desktop companion robots such as the **M5Stack CoreS3 (Stackchan)**.
- **What personalized media asset set does each run produce, and why does it matter?** Edge-constrained robots like the M5Stack CoreS3 cannot run generative image/animation or neural TTS models locally due to tight RAM and compute limits, and crafting consistent, expressive, localized robot personalities manually is slow and unscalable. This project builds an asynchronous, LLM-orchestrated serverless GPU factory on **Nebius Serverless AI** that turns structured persona specs into downloadable `.zip` personality packs (`320×240` OLED facial expression sprites/animations + localized audio clips + JSON manifest) ready to load directly onto the M5Stack CoreS3.

---

### 2. Input Records (`CSV` or `JSONL`)
- **Dataset source (synthetic or your own records):** Synthetic / user-authored persona specifications (`data/personas_100.jsonl` or `.csv`, zero real personal data).
- **Schema (`id` column + required fields):**
  - `persona_id` (unique record ID)
  - `mood` / `expression` (e.g., `happy`, `sleepy`, `curious`, `surprised`, `focused`, `laughing`)
  - `visual_style_prompt` (consistent character chassis, palette, and OLED facial style cues)
  - `target_language` (`en`, `hi`, `kn`)
  - `dialogue_line` (localized greeting or reaction line for TTS synthesis)
  - **Output artifact:** An S3-stored `.zip` personality pack per persona containing `sprites/*.png` (`320×240` OLED-ready), `audio/*.wav` (or `.mp3`), optional `animations/*.gif` / `.mp4`, and `manifest.json`.
- **Target batch size for the capstone:** **100–200+ persona/expression records** for image + speech in batch runs, with a deterministic **10-record sample** escalated to short idle/reaction animation loops.

---

### 3. GPU Media Models (At Least Two Modalities)
| Role | Exact Model ID & Revision | Modality | Target GPU & Preset | Licence Link |
|---|---|---|---|---|
| `image` (Visual Expression Sprites) | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` (`ac0da2ff55fbe434795be0dce883042e4d49e2fc`) | Text-to-image (`1024×1024` PNG downscaled/cropped to `320×240` OLED sprite) | `gpu-l40s-a` (`1gpu-8vcpu-32gb`, Preemptible) | [Apache-2.0 + Gemma terms](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_diffusers/blob/main/LICENSE) |
| `speech` (Primary TTS) | `hexgrad/Kokoro-82M` (`f3ff3571...`) | Text-to-speech (`24 kHz` WAV/MP3 for English & supported voices) | `gpu-l40s-a` (`1gpu-8vcpu-32gb`, Preemptible) | [Apache-2.0](https://huggingface.co/hexgrad/Kokoro-82M) |
| `speech_multilingual` (Indic / Multilingual Voice) | `ai4bharat/indic-parler-tts` (`Parler-TTS`) / optional `coqui/XTTS-v2` | Multilingual TTS (`en`, `hi`, `kn` character voice lines) | `gpu-l40s-a` (`1gpu-8vcpu-32gb`, Preemptible) | [Apache-2.0](https://huggingface.co/ai4bharat/indic-parler-tts) / [CPML](https://huggingface.co/coqui/XTTS-v2) |
| `animation` (Optional Idle/Reaction Loops, 10-record sample) | `black-forest-labs/FLUX.1-schnell` + `guoyww/animatediff-motion-adapter-v1-5-2` (or `Wan-AI/Wan2.2-TI2V-5B-Diffusers`) | Stylized keyframes & short `320×240` idle/reaction animation loops | `gpu-l40s-a` (`1gpu-8vcpu-32gb`, Preemptible) | [Apache-2.0](https://huggingface.co/black-forest-labs/FLUX.1-schnell) / [OpenRAIL-M](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-2) |

---

### 4. Pipeline & Quality Checks
- **Brief → Planner (LLM) → GPU Tools → Judge/Checks → Object Storage:**
  1. **Plan (`LLM Orchestrator`):** Expands each persona record via typed tool schemas / MCP into expression sprite prompts, OLED framing parameters, and localized TTS scripts.
  2. **Visual Generation (`Sana` + optional `Flux.schnell` / `AnimateDiff`):** Generates `1024×1024` facial expression renders and post-processes them to crisp `320×240` OLED sprites (and short idle/reaction loops on the 10-record sample).
  3. **Speech Synthesis (`Kokoro-82M` + `Parler-TTS` / `XTTS-v2`):** Synthesizes character voice lines for `en`, `hi`, and `kn` dialogue records.
  4. **Judge / Automated Checks & Packaging:** Validates every image and audio asset, bundles accepted assets + `manifest.json` into a `.zip` personality pack, and uploads it to S3-compatible object storage.
- **Which step runs asynchronously (Job or ticketed video generation)?**
  Batch visual sprite generation, multilingual TTS synthesis, and sampled animation loops run asynchronously as **Nebius Serverless AI Jobs** (paired with Endpoints for interactive single-persona previews), using persisted job IDs and per-record checkpoints so interrupted runs resume without redoing finished work.
- **Two observable acceptance criteria the judge/check will enforce before accepting an asset:**
  1. **Visual consistency & 320×240 OLED framing/contrast:** The face sprite remains centered on a high-contrast dark background, preserves persona identity/color palette across expressions, contains no unintended text or watermarks, and retains clear eye/mouth contrast after resizing to `320×240`.
  2. **Audio intelligibility & playback compliance:** The synthesized voice clip is non-silent without clipping or truncation, passes automated ASR intelligibility checks against `dialogue_line` in the target language (`en`, `hi`, `kn`), and fits M5Stack CoreS3 flash/buffer duration constraints.

---

### 5. Initial Budget Estimate (Using the Lesson 1.5 Cost Model)
- **Credits & Funding:** Nebius AI Builder Program credits (**`$25` starter + `$50` post-Homework 2 = `$75` total**).
- **GPU hourly rate (`$/h`) and source link:** Preemptible NVIDIA L40S (`gpu-l40s-a`, `1gpu-8vcpu-32gb`, `eu-north1`, measured on `sana-endpoint-7`): **`$0.89/hr` GPU** (`$0.0002472/s`) / **`$0.90/hr` total with 100 GiB disk** (`$0.0002500/s`) ([Nebius Compute Pricing](https://docs.nebius.com/compute/resources/pricing), [Spot Prices](https://docs.nebius.com/signup-billing/spot-prices)).
- **Measured Module 1 Sana 1.6B Baseline (`sana-endpoint-7`, Preemptible L40S):**
  - **Fixed startup + load overhead (`F = rate × (t_start + t_ready)`):** `t_fixed = 172.8 s` (`9.1 s` container start + `163.7 s` Sana 1.6B model load) → **`$0.0427` GPU-only** (**`$0.0432` total with 100 GiB disk**) per cold start.
  - **Warm generation latency (`1 warmup at 4.3969 s excluded`, 10 Stackchan OLED sprites):** median **`5.4978 s`**, mean **`5.4821 s`**, total **`54.8212 s`**.
  - **Marginal cost per asset (`c = rate × t_gen`):**
    - `image` (`Sana 1.6B`): **`$0.001359 / sprite`** GPU-only (**`$0.001374 / sprite`** with disk), i.e., **`$0.00136 / sprite`**.
    - Projected cost at `N = 1,000` sprites: **`$0.00140 / sprite`** GPU-only (**`$0.00142 / sprite`** with disk).
    - Commercial API comparison: **`fal.ai, $0.003, https://fal.ai/models/fal-ai/sana`**.
    - Self-host breakeven (`N = ceil(F / (p − c))`): **`27 assets`** per cold start.
    - `speech` (`Kokoro-82M` / `Parler-TTS`, estimated `t_gen ≈ 1.88–2.50 s` on L40S): **`~$0.00047–$0.00062 / clip`** (`F_speech ≈ $0.03–$0.06` per Job).
    - `animation` (10 sampled records, `AnimateDiff` / `Wan2.2-TI2V-5B`): **`~$0.0037–$0.0389 / clip`** (`F_video ≈ $0.07–$0.18` per Job).
- **Estimated total GPU cost per pack & capstone batch:**
  - Projecting **~10 sprites + ~5 TTS clips per persona pack** on preemptible L40S keeps marginal compute **under `~$0.02 / pack`** (`10 × $0.001374 + 5 × $0.00062 ≈ $0.0168 / pack`, or `~$0.020 / pack` including a 20% retry allowance).
  - Full **100-persona pack batch** (1,000 sprites + 500 TTS clips + 10 sampled animations + 20% retries across spot shard Jobs): **`~$2.82`** (`~$5.50` at 200-persona scale).
  - Running 200+ batch records and full Module 2–4 experimentation fits well within the **`$75` credit budget** by executing spot Jobs and shutting down idle Endpoints immediately.

---

### 6. Architecture & 8 Official Capstone Criteria
1. **Typed Tool-Calling Agent:** LLM orchestrator exposing 2+ GPU media tools (`generate_expression_sprite`, `synthesize_persona_voice`, optional `animate_reaction_loop`) via typed schemas / MCP.
2. **Async Serverless GPU Execution:** Long-running batch workloads orchestrated via Nebius Serverless AI **Jobs** (with job IDs and state tracking) alongside **Endpoints** for interactive tests.
3. **S3-Compatible Artifact Storage:** Downloadable `.zip` persona packs (`320×240` sprites, audio clips, and `manifest.json`) stored in S3-compatible object storage.
4. **Automated Evaluation Suite:** Golden set with human labels and automated judge checks verifying visual consistency, `320×240` OLED framing/contrast, and multilingual audio intelligibility.
5. **End-to-End Observability:** Per-record execution traces, stage latencies, quality verdicts, and cost attribution tracked in **MLflow**.
6. **Service Level Objectives (SLOs):** Explicit targets for per-pack `p95` latency, quality pass-rate, cost per accepted pack, and error budget with automated pass/fail go/no-go reporting.
7. **Unit Economics Report:** Measured breakdown of `$/pack` (`F/N + c`), GPU utilization, and self-host vs. per-call API breakeven (`27 assets` baseline for Sana).
8. **Resumability Proof:** Checkpointed, idempotent batch execution demonstrating that killing a running job resumes cleanly without regenerating already-completed assets.
