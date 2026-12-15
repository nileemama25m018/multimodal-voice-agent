import base64
import os
import statistics
import time

from dotenv import load_dotenv
from openai import OpenAI

from benchmarks.bench_gemini import make_image, IMAGE_PROMPT

load_dotenv(override=True)
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
url = "data:image/jpeg;base64," + base64.b64encode(make_image(256)).decode()

for n in (1, 3):
    content = [{"type": "text", "text": IMAGE_PROMPT}]
    content += [{"type": "image_url", "image_url": {"url": url}}] * n
    times = []
    try:
        for i in range(5):
            t0 = time.perf_counter()
            stream = client.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[{"role": "user", "content": content}],
                stream=True,
                max_tokens=60,  # free plan limits output tokens per minute
                extra_body={"reasoning_effort": "none"},  # thinking off
            )
            first, answer = None, ""
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    if first is None:
                        first = (time.perf_counter() - t0) * 1000
                    answer += chunk.choices[0].delta.content
            print(f"  run {i + 1}: {first and round(first)} ms | {answer[:60]!r}")
            if first is not None:
                times.append(first)
            time.sleep(10)
    except Exception as e:
        print(f"{n} image(s): ERROR: {str(e)[:300]}")
    if len(times) > 1:
        # the first run is a warm-up, so it is not counted
        print(f"{n} image(s): median first word = {statistics.median(times[1:]):.0f} ms\n")