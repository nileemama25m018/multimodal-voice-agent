import io
import os
import statistics
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw

load_dotenv(override=True)

MODELS = os.getenv(
    "BENCH_MODELS",
    "gemini-2.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash-lite",
).split(",")
RUNS = 4            # the first run of each case is discarded as warm-up
PAUSE_SECS = 5      # pause between calls to stay under the free-tier rate limit
TEXT_PROMPT = "Say hello in one short sentence."
IMAGE_PROMPT = "What color is the square in this image? Answer in one short sentence."
SYSTEM = "Answer in one or two short spoken sentences."


def make_image(side):
    img = Image.new("RGB", (side, side), "white")
    ImageDraw.Draw(img).rectangle(
        [side // 4, side // 4, 3 * side // 4, 3 * side // 4], fill="red"
    )
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    return buf.getvalue()


def first_token_ms(client, model, contents, config):
    t0 = time.perf_counter()
    for chunk in client.models.generate_content_stream(
        model=model, contents=contents, config=config
    ):
        if chunk.text:
            return (time.perf_counter() - t0) * 1000
    return float("nan")


def main():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY missing in .env")
    client = genai.Client(api_key=api_key)

    base = types.GenerateContentConfig(system_instruction=SYSTEM)
    no_think = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    img512 = types.Part.from_bytes(data=make_image(512), mime_type="image/jpeg")
    img256 = types.Part.from_bytes(data=make_image(256), mime_type="image/jpeg")

    cases = [
        ("text only", TEXT_PROMPT, base),
        ("image 512px", [img512, IMAGE_PROMPT], base),
        ("image 256px", [img256, IMAGE_PROMPT], base),
        ("image 256px + thinking off", [img256, IMAGE_PROMPT], no_think),
    ]

    for model in MODELS:
        print(f"=== {model} ===")
        for name, contents, config in cases:
            vals = []
            try:
                for _ in range(RUNS):
                    vals.append(first_token_ms(client, model, contents, config))
                    time.sleep(PAUSE_SECS)
                vals = vals[1:]
                print(
                    f"{name:28s} first token: median={statistics.median(vals):7.0f} ms, "
                    f"min={min(vals):7.0f}, max={max(vals):7.0f}"
                )
            except Exception as e:
                print(f"{name:28s} ERROR: {str(e)[:120]}")
        print()


if __name__ == "__main__":
    main()