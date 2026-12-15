"""Phase 3 benchmark on a GPU machine: time to first audio + visual-verbal accuracy.

  python -m benchmarks.bench_gpu --core50           150 CORe50 images (downloads ~150 PNGs, needs internet)
  python -m benchmarks.bench_gpu --photos test_photos   your own photos (no accuracy score, answers are printed)
  python -m benchmarks.bench_gpu --core50 --repeat 3    time every image 3 times (median per image)

Uses gpu_pipeline.GpuEngine. The question is the
computer-made voice "What am I holding in my hand?". The camera image is read before
the timer starts (the user is still speaking); the timer covers speech-to-text, the
vision model's first phrase and the first audio chunk. --silence-ms is added to model
the pause the voice detector waits for.
"""
import argparse
import collections
import csv
import glob
import io
import os
import re
import statistics
import threading
from pathlib import Path

from PIL import Image, ImageOps

CATS = ["plug adapter", "mobile phone", "scissors", "light bulb", "can",
        "glasses", "ball", "marker", "cup", "remote control"]
WORDS = {
    "plug adapter": r"adapt[eo]r|plug|charger|socket",
    "mobile phone": r"phone|mobile|cellphone|smartphone",
    "scissors": r"scissor",
    "light bulb": r"bulb|lightbulb|lamp",
    "can": r"cans?\b|soda|drink|beer|beverage",
    "glasses": r"glasses|eyeglass|sunglasses|spectacles",
    "ball": r"ball|football",
    "marker": r"marker|highlighter|pens?\b",
    "cup": r"cups?\b|mug",
    "remote control": r"remote|controller",
}
BRANDS = r"coca|cola|pepsi|sprite"   # a can named by its brand is a can (rule added after the first run)
CORE50_URL = "http://bias.csr.unibo.it/maltoni/download/core50/core50_350x350.zip"


def load_core50():
    from remotezip import RemoteZip
    data = []
    with RemoteZip(CORE50_URL) as z:
        files = collections.defaultdict(list)
        for x in z.namelist():
            if x.endswith(".png"):
                files[tuple(x.split("/")[-3:-1])].append(x)
        for session in ["s1", "s4", "s9"]:
            for obj in range(1, 51):
                f = sorted(files[(session, f"o{obj}")])
                im = Image.open(io.BytesIO(z.read(f[len(f) // 2]))).convert("RGB")
                data.append((f"{session}_o{obj}", CATS[(obj - 1) // 5], im))
    return data


def load_photos(folder):
    out = []
    for p in sorted(glob.glob(f"{folder}/*.jpg") + glob.glob(f"{folder}/*.jpeg") + glob.glob(f"{folder}/*.png")):
        out.append((Path(p).name, None, ImageOps.exif_transpose(Image.open(p)).convert("RGB")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core50", action="store_true")
    ap.add_argument("--photos")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--silence-ms", type=int, default=100)
    ap.add_argument("--out", default="metrics/gpu_bench.csv")
    a = ap.parse_args()
    if not a.core50 and not a.photos:
        ap.error("choose --core50 and/or --photos DIR")

    data = (load_core50() if a.core50 else []) + (load_photos(a.photos) if a.photos else [])
    print(len(data), "images")

    from voice_agent.gpu_pipeline import GpuEngine
    engine = GpuEngine(os.getenv("VLM_DEVICE", "cuda:0"), os.getenv("AUDIO_DEVICE", "cuda:1"))
    wav = engine.synthetic_question()
    rows = []
    for name, truth, image in data:
        times, answer = [], ""
        for _ in range(a.repeat):
            pre = engine.prefill(image)                                # not timed
            res = engine.respond(pre, wav, "", threading.Event(), lambda k, v: None)
            times.append(res["first_audio_ms"] + a.silence_ms)
            answer = res["text"]
        ms = statistics.median(times)
        ok = ""
        if truth:
            obj = answer.split(",")[0].lower()
            ok = bool(re.search(r"\b(?:" + WORDS[truth] + ")", obj))
        rows.append((name, truth or "", answer, round(ms), ok))
        print(f"{name:16s} {round(ms):4d} ms  {answer}")

    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true_category", "answer", "ms", "auto_correct"])
        w.writerows(rows)

    t = sorted(r[3] for r in rows)
    n = len(t)
    print(f"\nimages {n} | median {t[n // 2]} ms | p90 {t[int(n * 0.9)]} | p95 {t[int(n * 0.95)]} | max {t[-1]}")
    print(f"under 500 ms: {sum(x < 500 for x in t)} of {n}")
    scored = [r for r in rows if r[1]]
    if scored:
        auto = sum(bool(r[4]) for r in scored)
        brand = sum(1 for r in scored if r[1] == "can" and not r[4] and re.search(BRANDS, r[2].split(",")[0].lower()))
        print(f"correct (automatic keyword check): {auto} of {len(scored)}")
        print(f"correct (cans named by brand also counted): {auto + brand} of {len(scored)}")
        for c in WORDS:
            sel = [r for r in scored if r[1] == c]
            print(f"  {c:15s} {sum(bool(r[4]) for r in sel):2d}/{len(sel)}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
