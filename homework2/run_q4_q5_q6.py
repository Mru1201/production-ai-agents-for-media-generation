"""Phase 1 Homework 2 runner for Q4, Q5, and Q6 (04-judge-loop.ipynb, zero GPU calls)."""

import asyncio
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import dotenv
from pydantic import BaseModel, model_validator
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext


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


found = [p for p in (Path.cwd(), Path.cwd() / "code") if (p / "agent_utils.py").is_file()]
assert found, "Run with cwd=02-multi-agent-media-workflows/code (or 02-multi-agent-media-workflows)"
CODE = found[0].resolve()
sys.path.insert(0, str(CODE))
dotenv.load_dotenv(CODE / ".env", override=True)

assert "NEBIUS_API_KEY" in os.environ and os.environ["NEBIUS_API_KEY"].strip(), (
    "NEBIUS_API_KEY missing in 02-multi-agent-media-workflows/code/.env"
)

FIXTURES = next(
    (p for p in (CODE / "judge-fixtures", CODE.parent / "assets" / "judge-fixtures") if p.is_dir()),
    None,
)
assert FIXTURES, "judge-fixtures folder not found"

from agent_utils import MODEL_NAME, NamedCallback, lesson_model, token_factory_model  # noqa: E402


BRIEF_SHORT = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces
""".strip()

BRIEF_FULL = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names
""".strip()


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


def make_image_judge_instructions(brief_text: str) -> str:
    return (
        "You review keyframes for an animated Christmas card. Compare the image with the brief:\n\n"
        f"{brief_text}\n\n"
        'PASS only if everything in "Must show" is clearly visible and nothing\n'
        'from "Must not show" is in the image. Otherwise RETRY: list the problems\n'
        "and say how to change the image prompt to fix them."
    )


def image_judge_for(model, instructions: str) -> Agent:
    return Agent(model=model, name="image_judge", output_type=Review, instructions=instructions)


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path, **kwargs):
    """One judge call on one image. Returns the run: .output is the Review."""
    return await agent.run(["Review this image.", image_content(image)], **kwargs)


CASES = {  # image -> its reference verdict
    "02-first-image.png": "PASS",  # 1.2: the telescope on snow under the stars
    "2b_gift_under_stars.webp": "RETRY",  # 1.1: everything the brief asks for, and Emma
    "h100_k01_illustration.png": "RETRY",  # 1.4: a signature in the bottom-right corner
}


def get_total_tokens(res) -> int:
    usage = res.usage() if callable(res.usage) else res.usage
    return usage.total_tokens


# Section 3 & 4 fixtures/structures from 04-judge-loop.ipynb
KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],  # a person; a signature
    ["02-first-image.png"],  # meets the brief
]
CLIP = "h100_k01_clip.mp4"  # 1.4's clip


@dataclass
class Card:
    max_options: int = 4  # prompts per keyframe batch
    max_batches: int = 2  # new keyframe batches per card
    batches: dict[tuple, list[str]] = field(default_factory=dict)  # prompts -> the batch's images
    reviews: dict[str, Review] = field(default_factory=dict)  # image -> its saved Review
    clips: list[str] | None = None  # the video, once generate_video made it

    def options(self) -> list[str]:
        return [name for batch in self.batches.values() for name in batch]


def generate_keyframe_options(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
    """
    Generate one image per prompt as keyframe options for the card, and return their file names.
    Send different prompts for the same brief, then check each image with review_image.
    """
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    key = tuple(prompts)
    if key in card.batches:  # the same prompts again: the same images, and the batch counts once
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return "Stop: no keyframe batches left. Make the video from a keyframe that got PASS, or tell the user none did."
    # A real tool starts a GPU Job here, as in 2.3. The replay returns the next recorded batch
    card.batches[key] = KEYFRAME_BATCHES[len(card.batches) % len(KEYFRAME_BATCHES)]
    return card.batches[key]


def gate(card: Card, keyframe: str) -> str | None:
    """Why this keyframe can't become the card's video, or None if it can."""
    if card.clips is not None:
        return "This card already has its video. Tell the user its name and stop."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed. Check it with review_image first."
    if review.verdict != "PASS":
        return (
            f"{keyframe} got RETRY: {'; '.join(review.problems)}. Fix for the prompt: {review.fix}"
        )
    return None


def generate_video(ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
    """
    Make a 5-second clip from a keyframe that got PASS from review_image, and return the clip's name.
    The prompt says what moves in the clip.
    """
    card = ctx.deps
    refusal = gate(card, keyframe)
    if refusal:
        raise ModelRetry(refusal)
    # A real tool starts a GPU Job here. The replay returns the recorded clip
    card.clips = [CLIP]
    return CLIP


media_instructions = """
You make an animated Christmas card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling snow, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()


async def run_all() -> None:
    print(f"CODE={CODE}")
    print(f"FIXTURES={FIXTURES}")
    print(f"MODEL_NAME={MODEL_NAME}")

    # =========================================================================
    # Q4: Judging with a shorter brief
    # =========================================================================
    print("\n" + "=" * 72)
    print("Q4: Judging with a shorter brief")
    print("=" * 72)
    image_judge_short_instructions = make_image_judge_instructions(BRIEF_SHORT)
    image_judge = image_judge_for(token_factory_model(MODEL_NAME), image_judge_short_instructions)

    pass_count = 0
    for name in CASES:
        res = await judge(image_judge, FIXTURES / name)
        review: Review = res.output
        tokens = get_total_tokens(res)
        if review.verdict == "PASS":
            pass_count += 1
        print(f"- {name}: verdict={review.verdict} (tokens={tokens})")
        print(f"  problems: {review.problems}")
        print(f"  fix: {review.fix}")
    print(f"Q4 TOTAL PASS: {pass_count} / {len(CASES)}")

    # =========================================================================
    # Q5: Judge consistency (full brief, 5 runs x 3 images = 15 calls)
    # =========================================================================
    print("\n" + "=" * 72)
    print("Q5: Judge consistency (full brief, 5 runs x 3 images = 15 calls)")
    print("=" * 72)
    image_judge_full_instructions = make_image_judge_instructions(BRIEF_FULL)
    image_judge = image_judge_for(token_factory_model(MODEL_NAME), image_judge_full_instructions)

    matches = 0
    for name, expected in CASES.items():
        case_matches = 0
        print(f"\nImage: {name} (reference={expected})")
        for run_idx in range(1, 6):
            res = await judge(image_judge, FIXTURES / name)
            review = res.output
            is_match = review.verdict == expected
            case_matches += int(is_match)
            matches += int(is_match)
            tag = "MATCH" if is_match else "MISMATCH"
            print(f"  run {run_idx}: {review.verdict} [{tag}] | problems={review.problems}")
        print(f"  -> {name} matches: {case_matches} / 5")
    print(f"\nQ5 TOTAL MATCHES: {matches} / 15")

    # =========================================================================
    # Q6: Reviews with one batch (Card(max_batches=1), full brief)
    # =========================================================================
    print("\n" + "=" * 72)
    print("Q6: Reviews with one batch (Card(max_batches=1))")
    print("=" * 72)

    async def review_image(ctx: RunContext[Card], image: str) -> Review:
        """
        Check a keyframe option against the brief before making a video from it.
        Pass one of the file names generate_keyframe_options returned.
        Returns PASS, or RETRY with the problems and a fix for the prompt.
        """
        card = ctx.deps
        if image not in card.options():
            raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
        if image not in card.reviews:  # one review per image: asking again is no second vote
            card.reviews[image] = (
                await judge(image_judge, FIXTURES / image, usage=ctx.usage)
            ).output
        return card.reviews[image]

    media_agent = Agent(
        name="media_agent",
        model=lesson_model(),
        deps_type=Card,
        tools=[generate_keyframe_options, review_image, generate_video],
        instructions=media_instructions,
    )

    card = Card(max_batches=1)
    result = await media_agent.run(
        BRIEF_FULL, deps=card, event_stream_handler=NamedCallback(media_agent)
    )
    print("\nAgent output:")
    print(result.output)
    print(f"\nlen(card.reviews): {len(card.reviews)}")
    for name, rev in card.reviews.items():
        print(f"- {name}: verdict={rev.verdict} | problems={rev.problems} | fix={rev.fix}")
    print(f"card.clips: {card.clips}")
    print(f"video_made: {bool(card.clips)}")


def main() -> None:
    log_path = Path(__file__).resolve().parent / "q4_q5_q6_output.txt"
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
