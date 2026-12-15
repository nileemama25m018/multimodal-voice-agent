import csv
import re
import sys

rows = []
for path in sys.argv[1:]:
    stt = None
    with open(path, errors="ignore") as f:
        for line in f:
            # loguru prints repr(text): quotes are ' or " (when the text has an apostrophe)
            m = re.search(r"STT: (['\"])(.*)\1\s*$", line)
            if m:
                stt = m.group(2).strip()
            m = re.search(r"BOT: (['\"])(.*)\1\s*$", line)
            if m and m.group(2).strip():
                rows.append((path, stt, m.group(2).strip()))

with open("data/accuracy_sheet.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n", "log", "heard_by_whisper", "gemini_answer", "correct_1_or_0", "stt_ok_1_or_0"])
    for i, (p, q, a) in enumerate(rows, 1):
        w.writerow([i, p, q, a, "", ""])

print(f"Wrote data/accuracy_sheet.csv with {len(rows)} answers")