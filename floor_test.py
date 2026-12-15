import asyncio, os, subprocess, time, wave

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)
MODEL = os.getenv("LIVE_MODEL", "models/gemini-4-live")

subprocess.run(["say", "-o", "q.wav", "--data-format=LEI16@16000",
                "What is two plus two?"], check=True)
with wave.open("q.wav") as w:
    PCM = w.readframes(w.getnframes())

CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    system_instruction="Answer in one short sentence.",
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
    ),
)


async def one_run(client):
    async with client.aio.live.connect(model=MODEL, config=CONFIG) as s:
        await s.send_realtime_input(activity_start=types.ActivityStart())
        for i in range(0, len(PCM), 640):  # 640 bytes = 20 ms
            await s.send_realtime_input(audio=types.Blob(
                data=PCM[i:i + 640], mime_type="audio/pcm;rate=16000"))
            await asyncio.sleep(0.02)
        await s.send_realtime_input(activity_end=types.ActivityEnd())
        start = time.perf_counter()
        async for msg in s.receive():
            if msg.data:
                return (time.perf_counter() - start) * 1000


async def main():
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"), http_options={"api_version": "v1beta"})
    results = []
    for n in range(8):
        ms = await asyncio.wait_for(one_run(client), 30)
        results.append(ms)
        print(f"run {n + 1}: {ms:.0f} ms")
    print(f"MODEL {MODEL}  median {sorted(results)[4]:.0f} ms")


asyncio.run(main())