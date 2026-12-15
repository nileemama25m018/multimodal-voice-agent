"""Checks that MetricsRecorder only counts the FIRST Smart Turn verdict per utterance
and detects the 1-second silence fallback correctly."""
import csv

from voice_agent.metrics import MetricsRecorder

# Events copied from a real session. Utterances 3 and 4 each contain two
# smart_turn_incomplete events: the real verdict (~90 ms) and the 3 s fallback.
REAL_EVENTS = [
    (0, "client_connected", 210.1),
    (1, "vad_speech_started", 3270.0),
    (1, "vad_speech_stopped", 5589.3),
    (1, "smart_turn_incomplete", 5686.2),
    (2, "vad_speech_started", 7747.5),
    (2, "vad_speech_stopped", 9928.4),
    (2, "smart_turn_complete", 10013.2),
    (3, "vad_speech_started", 12907.5),
    (3, "vad_speech_stopped", 15526.3),
    (3, "smart_turn_incomplete", 15615.6),
    (3, "smart_turn_incomplete", 18528.6),
    (4, "vad_speech_started", 18669.7),
    (4, "vad_speech_stopped", 20707.8),
    (4, "smart_turn_incomplete", 20789.9),
    (4, "smart_turn_incomplete", 23706.2),
    (5, "vad_speech_started", 23948.7),
    (5, "vad_speech_stopped", 26505.0),
    (5, "smart_turn_complete", 26584.5),
]


def _summary(tmp_path):
    recorder = MetricsRecorder(out_dir=str(tmp_path))
    recorder._events = list(REAL_EVENTS)
    recorder.close()
    with open(recorder.summary_path) as f:
        return list(csv.DictReader(f))


def test_only_first_verdict_is_counted(tmp_path):
    rows = _summary(tmp_path)
    gaps = [float(r["first_verdict_ms"]) for r in rows]
    assert len(rows) == 5
    assert max(gaps) < 200, f"fallback counted as first verdict: {gaps}"


def test_fallback_is_detected(tmp_path):
    rows = {r["utterance_id"]: r for r in _summary(tmp_path)}
    assert rows["3"]["fallback_hit"] == "True" and rows["4"]["fallback_hit"] == "True"
    assert rows["2"]["fallback_hit"] == "False" and rows["5"]["fallback_hit"] == "False"
    assert float(rows["3"]["turn_end_ms"]) > 2900   # fallback turn end ~3 s after speech stop


def test_complete_turn_ends_fast(tmp_path):
    rows = {r["utterance_id"]: r for r in _summary(tmp_path)}
    assert float(rows["2"]["turn_end_ms"]) < 200
    assert rows["1"]["turn_end_ms"] == ""        # incomplete, user resumed: no turn end
