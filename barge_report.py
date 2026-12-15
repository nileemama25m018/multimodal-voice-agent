import csv
import glob
import os
import sys

TARGET_MS = 150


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
        path = max(files, key=os.path.getmtime)

    print(f"File: {path}\n")
    with open(path) as f:
        events = [(r["event"], float(r["t_ms"])) for r in csv.DictReader(f)]

    results = []
    for i, (event, t0) in enumerate(events):
        if event != "barge_in_vad_start":
            continue
        rec = {"stale": 0}
        for e2, t2 in events[i + 1:]:
            if e2 == "barge_in_vad_start":
                break
            if e2 == "interruption_at_output" and "interrupt" not in rec:
                rec["interrupt"] = round(t2 - t0, 1)
            elif e2 == "bot_stopped_speaking" and "stopped" not in rec:
                rec["stopped"] = round(t2 - t0, 1)
            elif e2 == "audio_after_interrupt" and "stopped" not in rec:
                rec["stale"] += 1
            if "interrupt" in rec and "stopped" in rec:
                break
        results.append(rec)

    if not results:
        names = sorted({e for e, _ in events})
        print("No barge-in found (the user never spoke while the bot was speaking).")
        print(f"Events present in this file: {names}")
        return

    nan = float("nan")
    print(f"{'#':>3} {'vad_start->interrupt':>22} {'vad_start->bot_stopped':>24} {'stale_audio':>12}")
    for i, r in enumerate(results, 1):
        print(
            f"{i:>3} {r.get('interrupt', nan):>22} "
            f"{r.get('stopped', nan):>24} {r['stale']:>12}"
        )

    for key, name in [("interrupt", "interruption reaches output"), ("stopped", "bot stopped speaking")]:
        vals = [r[key] for r in results if key in r]
        if vals:
            under = sum(1 for v in vals if v <= TARGET_MS)
            print(
                f"\n{name}: n={len(vals)}, p50={percentile(vals, 50)} ms, "
                f"p95={percentile(vals, 95)} ms, max={max(vals)} ms, "
                f"within {TARGET_MS} ms: {under}/{len(vals)}"
            )
    print(
        "\nNote: server-side timing only. Audio already in the browser playback "
        "buffer is not included."
    )


if __name__ == "__main__":
    main()