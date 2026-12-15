"""Summarises data/accuracy_sheet.csv (marks written by hand).

correct_1_or_0 : 1 if the bot's answer matched what the camera showed
stt_ok_1_or_0  : 1 if Whisper heard the question correctly
"""
import csv

rows = list(csv.DictReader(open("data/accuracy_sheet.csv")))
done = [r for r in rows if r["correct_1_or_0"] in ("0", "1")]
ok = sum(r["correct_1_or_0"] == "1" for r in done)
stt = [r for r in rows if r["stt_ok_1_or_0"] in ("0", "1")]
stt_ok = sum(r["stt_ok_1_or_0"] == "1" for r in stt)
print(f"answers marked: {len(done)} of {len(rows)}")
print(f"visual-verbal accuracy: {ok}/{len(done)} = {100 * ok / len(done):.0f}%")
print(f"speech heard correctly: {stt_ok}/{len(stt)} = {100 * stt_ok / len(stt):.0f}%")
for log in sorted({r['log'] for r in done}):
    sel = [r for r in done if r["log"] == log]
    print(f"  {log}: {sum(r['correct_1_or_0'] == '1' for r in sel)}/{len(sel)}")
