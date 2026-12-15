import csv
import glob
import os
import sys

STAGES = ["stt_final", "llm_request", "llm_first_token", "tts_first_audio"]
TARGET_MS = 500


def percentile(values, p):
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(p / 100 * len(ordered) + 0.5) - 1))
    return ordered[idx]


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        files = glob.glob("metrics/events_*.csv")
        if not files:
            print("No events files found in the metrics folder.")
            return
        # Newest file by modification time, not by name.
        path = max(files, key=os.path.getmtime)

    print(f"File: {path}\n")
    with open(path) as f:
        events = [(r["event"], float(r["t_ms"])) for r in csv.DictReader(f)]

    # Every offset is measured from the last VAD speech-stop before the reply.
    results, cur, last_stop = [], {}, None
    for event, t in events:
        if event == "vad_speech_stopped":
            last_stop, cur = t, {}
        elif last_stop is not None and event in STAGES:
            cur.setdefault(event, round(t - last_stop, 1))
            if event == "tts_first_audio":
                results.append(cur)
                cur = {}

    if not results:
        names = sorted({e for e, _ in events})
        print("No complete replies found (no tts_first_audio event).")
        print(f"Events present in this file: {names}")
        return

    print(f"{'reply':>5} " + " ".join(f"{s:>16}" for s in STAGES))
    for i, r in enumerate(results, 1):
        print(f"{i:>5} " + " ".join(f"{r.get(s, float('nan')):>16}" for s in STAGES))

    ttfab = [r["tts_first_audio"] for r in results]
    print(f"\nTTFAB (VAD stop -> first audio byte), n={len(ttfab)}")
    print(
        f"  p50={percentile(ttfab, 50)} ms, p95={percentile(ttfab, 95)} ms, "
        f"min={min(ttfab)} ms, max={max(ttfab)} ms"
    )
    under = sum(1 for v in ttfab if v < TARGET_MS)
    print(f"  under {TARGET_MS} ms: {under}/{len(ttfab)}")


if __name__ == "__main__":
    main()