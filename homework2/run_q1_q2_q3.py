"""Phase 2 Homework 2 runner for Q1, Q2, and Q3 (03-gpu-tools.ipynb Sections 1 & 2)."""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import dotenv

# Ensure Homebrew binaries (nebius, aws) are on PATH for gpu_utils subprocess calls
_path_parts = os.environ.get("PATH", "").split(os.pathsep)
if "/opt/homebrew/bin" not in _path_parts:
    os.environ["PATH"] = f"/opt/homebrew/bin{os.pathsep}{os.environ.get('PATH', '')}".rstrip(
        os.pathsep
    )


class Tee:
    """Mirror stdout to both the terminal and a log file."""

    def __init__(self, stream, log_path: Path):
        self._stream = stream
        self._file = log_path.open("w", encoding="utf-8")

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._file.write(data)
        self._stream.flush()
        self._file.flush()
        return len(data)

    def flush(self) -> None:
        self._stream.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()


found = [p for p in (Path.cwd(), Path.cwd() / "code") if (p / "gpu_utils.py").is_file()]
assert found, "Run with cwd=02-multi-agent-media-workflows/code"
CODE = found[0].resolve()
sys.path.insert(0, str(CODE))

# Load .env before importing gpu_utils: it reads S3_ENDPOINT_URL when imported
dotenv.load_dotenv(CODE / ".env", override=True)

assert os.environ.get("NEBIUS_API_KEY", "").strip(), "NEBIUS_API_KEY missing in .env"
assert os.environ.get("BUCKET", "").strip(), "BUCKET missing in .env"

import nebius_serverless as ns  # noqa: E402
from pydantic_ai import Agent, ModelRetry  # noqa: E402
from pydantic_ai.messages import FunctionToolCallEvent  # noqa: E402

from agent_utils import NamedCallback, lesson_model  # noqa: E402
from gen import ImageGenerator  # noqa: E402
from gpu_utils import (  # noqa: E402
    agent_endpoints,
    delete_agent_endpoints,
    delete_unfinished_jobs,
    s3,
)


def configure_nebius_sdk():
    """Configure nebius_serverless SDK with combined system + proxy CAs."""
    import grpc
    from nebius.aio.cli_config import Config
    from nebius.base.tls_certificates import get_system_certificates
    from nebius.sdk import SDK
    from nebius_serverless.core.sdk_transport import (
        _USER_AGENT,
        _cached_federation,
        _domain,
    )

    certs = Path(get_system_certificates()).read_bytes()
    extra = os.environ.get("SSL_CERT_FILE") or os.environ.get("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH")
    if extra and Path(extra).is_file():
        certs += b"\n" + Path(extra).read_bytes()
    tls = grpc.ssl_channel_credentials(root_certificates=certs)

    cfg = Config()
    profile_body = getattr(cfg, "_profile", {})
    federation = (
        isinstance(profile_body, dict)
        and profile_body.get("auth-type") == "federation"
        and "federation-id" not in profile_body
    )
    if federation:
        sdk = SDK(
            credentials=_cached_federation(cfg),
            domain=_domain(cfg),
            tls_credentials=tls,
            user_agent_prefix=_USER_AGENT,
        )
    else:
        sdk = SDK(config_reader=cfg, tls_credentials=tls, user_agent_prefix=_USER_AGENT)
    ns.configure(sdk=sdk)
    return sdk


class CountingCallback(NamedCallback):
    """NamedCallback that also records every FunctionToolCallEvent name in order."""

    def __init__(self, agent):
        super().__init__(agent)
        self.calls: list[str] = []

    async def print_function_calls(self, ctx, event):
        if isinstance(event, FunctionToolCallEvent):
            self.calls.append(event.part.tool_name)
        await super().print_function_calls(ctx, event)


# Exact Homework 2 IDEA & fixed settings
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
KEYFRAME_SIZE = (832, 480)
SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"
BUCKET = os.environ["BUCKET"]
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}
MAX_OPTIONS = 4
H100_SPOT_USD_PER_HOUR = 2.07


# --- Section 1 state & tools (Endpoint) ---
endpoints = {}  # model -> ns.Endpoint, every Endpoint this run created
running_since = {}  # model -> when it last started, for its cost
images = []  # (path, prompt) of every image the Endpoint made


def start_endpoint(model: Literal["sana"]) -> str:
    """
    Start a GPU endpoint for the model and wait until it's ready.
    sana generates images. It takes several minutes. A running endpoint is reused.
    """
    endpoint = endpoints.get(model)
    if endpoint is None:
        name = f"agent-sana-{datetime.now():%Y%m%d-%H%M%S}"
        endpoint = ns.Endpoint(
            name=name,
            image="cr.eu-north1.nebius.cloud/e00gw2b7v3pxetvpy7/sana-serve:d315ae1",
            port=8000,
            gpu="h100",
            pricing="spot",
            disk="500Gi",
            shm="16Gi",
        ).create()
        endpoints[model] = endpoint
        running_since[model] = time.monotonic()
        print(f"Created {name}: {endpoint.id}")
    elif model not in running_since:
        endpoint.start()
        running_since[model] = time.monotonic()

    endpoint.wait("30m", probe="/v1/models")
    if endpoint.status != "RUNNING":
        raise RuntimeError(f"The {model} endpoint is {endpoint.status}: check its logs")
    return f"The {model} endpoint is ready"


def stop_endpoint(model: Literal["sana"]) -> str:
    """
    Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
    start_endpoint starts it again.
    """
    if model not in running_since:
        return f"The {model} endpoint isn't running"
    endpoints[model].stop()
    endpoints[model].wait("10m", until="stopped")
    running_since.pop(model, None)
    return f"The {model} endpoint is stopped"


def stop_endpoints() -> None:
    """Stop every Endpoint this run started that is still running."""
    for model_key in list(running_since):
        try:
            stop_endpoint(model_key)
        except Exception as exc:
            print(f"stop_endpoint({model_key}) warning: {exc}")


def delete_endpoints() -> None:
    """Delete every Endpoint this run created, stopped or not."""
    for model_key in list(endpoints):
        endpoints.pop(model_key).delete()


def running_endpoint(model: str) -> ns.Endpoint:
    if model not in running_since:
        raise ModelRetry(
            f"The {model} endpoint isn't running. Call start_endpoint('{model}') first."
        )
    return endpoints[model]


def generate_image(prompt: str) -> str:
    """
    Generate an image with the sana endpoint, save it and return the path.
    """
    endpoint = running_endpoint("sana")
    generator = ImageGenerator(endpoint.url, SANA_MODEL, token=endpoint.token, size="832x480")
    path = generator.generate_image_tool(prompt)
    images.append((path, prompt))
    return path


media_instructions = """
You make the keyframe for an animated Christmas card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()


# --- Section 2 state & tools (Job) ---
jobs = []  # every Job this run created
options = []  # (path, prompt) of every keyframe option the Jobs made
job_runs = []  # captured timing & cost records for Q3


def preempted(job) -> bool:
    """Whether the Job ended in ERROR because Nebius took the spot GPU back."""
    details = job.record["status"].get("state_details") or {}
    return job.status == "ERROR" and details.get("code") == "Preempted"


def generate_keyframe_options(prompts: list[str]) -> list[str]:
    """
    Generate one image per prompt with sana, all in one GPU Job, and return their paths.
    Send 2 to 4 different prompts for the same idea.
    The Job starts a GPU, loads the model once, makes the images and stops by itself.
    It takes several minutes.
    """
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")

    name = f"images-{datetime.now():%Y%m%d-%H%M%S}"
    local = Path("out/jobs") / name
    local.mkdir(parents=True, exist_ok=True)
    request = local / "request.json"
    width, height = KEYFRAME_SIZE
    request.write_text(
        json.dumps(
            {
                "kind": "images",
                "prompts": prompts,
                "width": width,
                "height": height,
                "out": f"/data/jobs/{name}",
            }
        )
    )

    started = time.monotonic()
    for attempt in (1, 2):
        job = ns.Job(
            name=f"{name}-{attempt}",
            image=WORKER_IMAGE,
            command=["python", "/job/job_gen.py", "/job/request.json"],
            gpu="h100",
            pricing="spot",
            timeout="1h",
            disk="500Gi",
            volumes=[f"s3://{BUCKET}:/data"],
            inject_files=[
                f"{CODE / 'job_gen.py'}:/job/job_gen.py",
                f"{request.resolve()}:/job/request.json",
            ],
        ).create()
        jobs.append(job)
        job.wait()
        if not preempted(job):
            break
        print(f"Job {job.id} was preempted: creating it once more")
    seconds = time.monotonic() - started
    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}: see nebius ai job logs {job.id}")

    files = [f"image-{i}.png" for i in range(len(prompts))]
    for f in [*files, "metrics.json"]:
        s3("cp", f"s3://{BUCKET}/jobs/{name}/{f}", str(local / f))
    metrics = json.loads((local / "metrics.json").read_text())
    paths = [str(local / f) for f in files]
    options.extend(zip(paths, prompts, strict=True))

    job_cost = seconds / 3600 * H100_SPOT_USD_PER_HOUR
    cost_per_image = job_cost / len(paths)
    job_runs.append(
        {
            "job_id": job.id,
            "seconds": seconds,
            "num_images": len(paths),
            "metrics": metrics,
            "job_cost_usd": job_cost,
            "cost_per_image_usd": cost_per_image,
        }
    )
    print(
        f"[Q3 metrics] job_id={job.id}, seconds={seconds:.2f}, len(paths)={len(paths)}, "
        f"metrics={metrics}, job_cost=${job_cost:.4f}, cost_per_image=${cost_per_image:.4f}"
    )
    return paths


job_instructions = """
You make keyframe options for an animated Christmas card, based on the idea the user gives you.

Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()


def cancel_job(job) -> bool:
    """Cancel the Job if it hasn't ended. Returns whether it was cancelled."""
    job.get(quiet=True)
    if job.status in FINAL:
        return False
    job.cancel()
    return True


async def run_all() -> None:
    print(f"CODE={CODE}")
    print("NEBIUS_API_KEY: SET")
    print("BUCKET: SET")
    print(f"KEYFRAME_SIZE={KEYFRAME_SIZE}")
    print(f"SANA_MODEL={SANA_MODEL}")
    print(f"WORKER_IMAGE={WORKER_IMAGE}")
    print(f"MAX_OPTIONS={MAX_OPTIONS}")

    sdk = configure_nebius_sdk()
    model = lesson_model()

    try:
        # =====================================================================
        # Q1: Tool calls with an Endpoint
        # =====================================================================
        print("\n" + "=" * 72)
        print("Q1: Tool calls with an Endpoint")
        print("=" * 72)

        media_agent = Agent(
            name="media_agent",
            model=model,
            tools=[start_endpoint, stop_endpoint, generate_image],
            instructions=media_instructions,
        )
        cb_q1 = CountingCallback(media_agent)
        q1_start = time.monotonic()
        try:
            result_q1 = await media_agent.run(IDEA, event_stream_handler=cb_q1)
        finally:
            stop_endpoints()
        q1_elapsed = time.monotonic() - q1_start

        print(f"\nQ1 elapsed_s: {q1_elapsed:.2f}")
        print(f"Q1 output: {result_q1.output}")
        print(f"Q1 tool_call_count: {len(cb_q1.calls)}")
        print(f"Q1 tool_calls: {cb_q1.calls}")
        print(f"Q1 images: {images}")
        print(f"Q1 agent_endpoints before delete: {agent_endpoints()}")

        delete_agent_endpoints()

        # =====================================================================
        # Q2 & Q3: Images from a Job & Cost per image
        # =====================================================================
        print("\n" + "=" * 72)
        print("Q2 & Q3: Images from a Job & Cost per image")
        print("=" * 72)

        job_agent = Agent(
            name="job_agent",
            model=model,
            tools=[generate_keyframe_options],
            output_type=list[str],
            instructions=job_instructions,
        )
        cb_q2 = CountingCallback(job_agent)
        q2_start = time.monotonic()
        try:
            result_q2 = await job_agent.run(IDEA, event_stream_handler=cb_q2)
        finally:
            for job in jobs:
                try:
                    cancel_job(job)
                except Exception as exc:
                    print(f"cancel_job({getattr(job, 'id', '?')}) warning: {exc}")
        q2_elapsed = time.monotonic() - q2_start

        print(f"\nQ2 elapsed_s: {q2_elapsed:.2f}")
        print(f"Q2 output: {result_q2.output}")
        print(f"Q2 tool_call_count: {len(cb_q2.calls)}")
        print(f"Q2 tool_calls: {cb_q2.calls}")
        print(f"Q2 len(options): {len(options)}")
        for path, prompt in options:
            print(f"  - {path}: {prompt}")

        print("\n" + "=" * 72)
        print("Q3 SUMMARY")
        print("=" * 72)
        for rec in job_runs:
            print(
                f"job_id={rec['job_id']} | seconds={rec['seconds']:.2f} | "
                f"len(paths)={rec['num_images']} | job_cost=${rec['job_cost_usd']:.4f} | "
                f"cost_per_image=${rec['cost_per_image_usd']:.4f}"
            )
    finally:
        print("\n" + "=" * 72)
        print("CLEANUP")
        print("=" * 72)
        stop_endpoints()
        delete_agent_endpoints()
        delete_unfinished_jobs([job.id for job in jobs if getattr(job, "id", None)])
        try:
            sdk.sync_close()
        except Exception:
            pass


def main() -> None:
    log_path = Path(__file__).resolve().parent / "q1_q2_q3_output.txt"
    tee = Tee(sys.stdout, log_path)
    orig_stdout = sys.stdout
    sys.stdout = tee
    try:
        asyncio.run(run_all())
    finally:
        sys.stdout = orig_stdout
        tee.close()


if __name__ == "__main__":
    main()
