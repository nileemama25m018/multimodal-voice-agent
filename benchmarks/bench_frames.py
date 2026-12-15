"""Phase 2 benchmark: compute saved vs. visual information kept.

Builds a 30 fps test video of 12 scenes (5 real photos from test_photos/ if present,
otherwise synthetic textures) with camera noise and flicker, then asks a question at
random moments. For each mode it reports:

  images_sent      images that would be sent to the model over all questions
  saving_vs_all    1 - images_sent / (all 30 fps frames in the 6 s before each question)
  scene_recall     of the scenes shown in the 6 s before a question, how many
                   appear among the images sent (information kept)
  last_is_current  how often the LAST image sent is the current scene

Run:  python -m benchmarks.bench_frames   (writes metrics/phase2_filter_benchmark.csv)
"""
import csv
import glob
import os
import random

import numpy as np
from PIL import Image, ImageEnhance

from voice_agent.keyframes import KeyframeBuffer

FPS, WINDOW_S, N_SCENES, SEED = 30, 6, 12, 7
SIZE = (320, 240)


def load_scenes(rng):
    scenes = []
    for p in sorted(glob.glob("test_photos/*.jpg")):
        scenes.append(Image.open(p).convert("RGB").resize(SIZE))
    while len(scenes) < N_SCENES:
        base = rng.random()
        arr = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        for _ in range(8):  # random coloured rectangles
            x0, y0 = rng.randrange(SIZE[0] - 40), rng.randrange(SIZE[1] - 40)
            w, h = rng.randrange(30, 150), rng.randrange(30, 120)
            arr[y0:y0 + h, x0:x0 + w] = [rng.randrange(256) for _ in range(3)]
        scenes.append(Image.fromarray(arr))
    return scenes[:N_SCENES] if len(scenes) > N_SCENES else scenes


def make_video(rng):
    scenes = load_scenes(rng)
    order = list(range(len(scenes)))
    rng.shuffle(order)
    frames, scene_ids = [], []
    nrng = np.random.default_rng(SEED)
    for sid in order:
        for _ in range(rng.randrange(3 * FPS, 6 * FPS)):  # 3-6 s per scene
            img = ImageEnhance.Brightness(scenes[sid]).enhance(1 + rng.uniform(-0.04, 0.04))  # flicker
            arr = np.asarray(img, np.int16) + nrng.normal(0, 3, (SIZE[1], SIZE[0], 3))        # sensor noise
            frames.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
            scene_ids.append(sid)
    return frames, scene_ids


def run(mode, frames, scene_ids, queries, threshold=8.0):
    t = {"now": 0.0}
    buf = KeyframeBuffer(mode=mode, diff_threshold=threshold, clock=lambda: t["now"])
    sent = recall_hit = recall_total = last_ok = 0
    qset = set(queries)
    for i, img in enumerate(frames):
        t["now"] = i / FPS
        buf.offer_image(img)
        if i in qset:
            chosen = buf.select()
            sent += len(chosen)
            lo = max(0, i - WINDOW_S * FPS)
            want = set(scene_ids[lo:i + 1])
            got = set()
            for e in chosen:
                # identify the scene of a chosen image by nearest signature
                got.add(identify(e["sig"]))
            recall_total += len(want)
            recall_hit += len(want & got)
            last_ok += identify(chosen[-1]["sig"]) == scene_ids[i]
    return buf, sent, recall_hit / recall_total, last_ok / len(queries)


_SIGS = {}


def identify(sig):
    return min(_SIGS, key=lambda s: float(np.abs(_SIGS[s] - sig).mean()))


def main():
    rng = random.Random(SEED)
    frames, scene_ids = make_video(rng)
    for sid in set(scene_ids):
        i = scene_ids.index(sid)
        _SIGS[sid] = np.asarray(frames[i].convert("L").resize((32, 32)), dtype=np.int16)
    queries = sorted(rng.sample(range(WINDOW_S * FPS, len(frames)), 40))
    all_frames = sum(min(i, WINDOW_S * FPS) + 1 for i in queries)

    rows = []
    configs = [("latest", 8.0), ("all", 8.0), ("filter", 4.0), ("filter", 8.0), ("filter", 16.0), ("filter", 24.0)]
    for mode, thr in configs:
        buf, sent, recall, last_ok = run(mode, frames, scene_ids, queries, thr)
        rows.append({
            "mode": mode, "diff_threshold": thr if mode == "filter" else "",
            "camera_frames": buf.frames_in, "sampled": buf.frames_sampled,
            "kept": buf.frames_kept if mode == "filter" else "",
            "images_sent": sent, "saving_vs_all_frames": round(1 - sent / all_frames, 4),
            "scene_recall": round(recall, 3), "last_is_current": round(last_ok, 3),
        })
    print(f"video: {len(frames)} frames ({len(frames)/FPS:.0f} s), {len(set(scene_ids))} scenes, {len(queries)} questions")
    hdr = list(rows[0])
    print(" | ".join(hdr))
    for r in rows:
        print(" | ".join(str(r[h]) for h in hdr))
    os.makedirs("metrics", exist_ok=True)
    with open("metrics/phase2_filter_benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    print("saved metrics/phase2_filter_benchmark.csv")


if __name__ == "__main__":
    main()
