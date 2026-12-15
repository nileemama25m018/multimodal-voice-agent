import csv
import glob

SILENCE_WINDOW_MS = 20000   # silent period at the start of the noise run
SHORT_UTTERANCE_MS = 600    # shorter than this is likely a false trigger
SCENARIOS = ["quiet", "noise", "pause"]


def latest(pattern):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def summarize(scenario):
    ev_path = latest(f"metrics/events_{scenario}_fb1.0_*.csv")
    ut_path = latest(f"metrics/utterances_{scenario}_fb1.0_*.csv")
    if not ut_path:
        return None

    with open(ut_path) as f:
        utterances = list(csv.DictReader(f))
    events = []
    if ev_path:
        with open(ev_path) as f:
            events = [(r["event"], float(r["t_ms"])) for r in csv.DictReader(f)]

    speech = [float(u["speech_ms"]) for u in utterances if u["speech_ms"]]
    short = sum(1 for s in speech if s < SHORT_UTTERANCE_MS)
    complete = sum(1 for u in utterances if u["first_verdict"] == "COMPLETE")
    incomplete = sum(1 for u in utterances if u["first_verdict"] == "INCOMPLETE")

    t_connect = next((t for e, t in events if e == "client_connected"), 0.0)
    false_triggers = sum(
        1 for e, t in events
        if e == "vad_speech_started" and t - t_connect <= SILENCE_WINDOW_MS
    )
    return {
        "utterances": len(utterances),
        "short(<600ms)": short,
        "complete": complete,
        "incomplete": incomplete,
        "starts_in_first_20s": false_triggers,
    }


if __name__ == "__main__":
    for name in SCENARIOS:
        result = summarize(name)
        print(f"{name:6s} ->", result if result else "no files found")