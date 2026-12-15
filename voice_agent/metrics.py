import csv
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

from loguru import logger


def _fmt(values):
    """Format median/max of a list, or 'n/a' when the list is empty."""
    if not values:
        return "n/a"
    return f"median={statistics.median(values)}, max={max(values)}"


class MetricsRecorder:
    """Records timestamped events to CSV and computes per-utterance latency.

    One utterance = one VAD speech start -> VAD speech stop pair.
    """

    def __init__(self, out_dir: str = "metrics", label: str = "run"):
        Path(out_dir).mkdir(exist_ok=True)
        self.label = label
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.events_path = Path(out_dir) / f"events_{label}_{stamp}.csv"
        self.summary_path = Path(out_dir) / f"utterances_{label}_{stamp}.csv"

        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._file = open(self.events_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["utterance_id", "event", "t_ms"])

        self._events = []
        self._utterance_id = 0
        self._closed = False

        # Smart Turn does not emit a frame we can observe, so we read its log line.
        self._sink_id = logger.add(
            self._smart_turn_sink,
            level="DEBUG",
            filter=lambda record: "smart_turn" in record["name"],
        )

    def _smart_turn_sink(self, message):
        text = message.record["message"]
        if "End of Turn result" not in text:
            return
        if "INCOMPLETE" in text:
            self.mark("smart_turn_incomplete")
        elif "COMPLETE" in text:
            self.mark("smart_turn_complete")

    def mark(self, event: str):
        """Save one event with the time (ms) since the session started."""
        with self._lock:
            if self._closed:
                return
            t_ms = round((time.perf_counter() - self._t0) * 1000, 1)
            if event == "vad_speech_started":
                self._utterance_id += 1
            row = (self._utterance_id, event, t_ms)
            self._events.append(row)
            self._writer.writerow(row)
            self._file.flush()

    def close(self):
        """Write the per-utterance summary CSV and print stats. Safe to call twice."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._file.close()
        logger.remove(self._sink_id)

        utterances = {}
        for uid, event, t_ms in self._events:
            if uid == 0:
                continue
            d = utterances.setdefault(uid, {"verdicts": []})
            if event == "vad_speech_started":
                d["start"] = t_ms
            elif event == "vad_speech_stopped":
                d["stop"] = t_ms
            elif event == "smart_turn_complete":
                d["verdicts"].append(("COMPLETE", t_ms))
            elif event == "smart_turn_incomplete":
                d["verdicts"].append(("INCOMPLETE", t_ms))

        first_list, effective_list = [], []
        n_complete = n_incomplete = n_fallback = 0

        with open(self.summary_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "utterance_id", "speech_ms", "first_verdict", "first_verdict_ms",
                "fallback_hit", "turn_end_ms",
            ])
            for uid, d in utterances.items():
                start, stop, verdicts = d.get("start"), d.get("stop"), d["verdicts"]
                speech = (
                    round(stop - start, 1)
                    if start is not None and stop is not None else ""
                )
                first_res, first_ms, effective, fallback = "", "", "", False

                if verdicts and stop is not None:
                    first_res, t1 = verdicts[0]
                    first_ms = round(t1 - stop, 1)
                    first_list.append(first_ms)
                    if first_res == "COMPLETE":
                        n_complete += 1
                        effective = first_ms
                    else:
                        n_incomplete += 1
                        # A second verdict means the silence fallback fired.
                        if len(verdicts) >= 2:
                            fallback = True
                            n_fallback += 1
                            effective = round(verdicts[1][1] - stop, 1)
                        # else: the user resumed speaking, no turn end happened.
                    if effective != "":
                        effective_list.append(effective)

                w.writerow([uid, speech, first_res, first_ms, fallback, effective])

        logger.info(
            f"METRICS [{self.label}] utterances={len(utterances)} | "
            f"first_verdict_ms {_fmt(first_list)} | "
            f"complete={n_complete}, incomplete={n_incomplete}, "
            f"fallback_hits={n_fallback} | "
            f"turn_end_ms {_fmt(effective_list)}"
        )
        logger.info(f"METRICS saved: {self.events_path} and {self.summary_path}")