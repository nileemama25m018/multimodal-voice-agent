# Real-Time Multimodal Voice Agent

This is my solution for the challenge "Real-Time Multimodal Voice Agent (Sub-500ms Video-to-Speech Streaming)".

The idea: you show something to your webcam, ask a question out loud, and the computer answers in speech.
The challenge wants the first sound of the answer to start in **less than 500 ms** after you stop talking,
and wants the assistant to stop talking quickly if you interrupt it.

I built it in three versions, because my first versions were too slow and I had to find a faster way.
The honest short result is in the next section.

## Short result

| What the challenge asks | What I got | Done? |
|---|---|---|
| First audio under 500 ms after the user stops talking | **454 ms** median in my GPU test (150 images). My live apps on the Mac were slower: about 1.1 s with Gemini Live and about 4.4 s with separate stages | Only in the GPU test |
| Camera and microphone over WebRTC or WebSocket | Yes, WebRTC with Pipecat (Mac apps) | Yes |
| Voice activity detection | Silero VAD plus Smart Turn v3. Tested in quiet, noisy and pause cases | Yes |
| Pick key frames, not every frame | Yes, a change filter that keeps about 45% of sampled frames in live use | Yes |
| Remember the conversation | Yes, the last few turns are kept | Yes |
| Stream audio in chunks | Yes | Yes |
| Stop when interrupted within 150 ms | 7 interruptions: the bot stopped a median **9.2 ms** (max 10.0 ms) after the voice detector heard me. The detector needs 0.1 s of speech first, so counted from when I start speaking it is about **110 ms**. These are server times | Yes (server times) |

Version C (the GPU pipeline) is a speed and accuracy test with saved pictures, not a live app.
I tried a live camera demo of it on Kaggle. With a wide webcam picture the small vision model often named the wrong
object (it said "glasses" because of my face), so I removed the live demo. The numbers below say clearly which test they come from.

## The three versions

| Version | Files | What it is | First audio (median) |
|---|---|---|---|
| A. Separate stages | `apps/bot.py` | Whisper (speech to text), Gemini (text model in the cloud), Kokoro (voice). Runs on my MacBook | about 4.4 s |
| B. Gemini Live | `apps/bot_live.py`, `apps/bot_fast.py` | One model that listens and talks. Runs on my MacBook. `bot_fast.py` is a side experiment that first plays a saved "Okay" sound (`data/okay.wav`). I never count that sound in the speed numbers | about 1.1 s |
| C. GPU pipeline | `voice_agent/gpu_pipeline.py`, `benchmarks/bench_gpu.py` | My own vision model, speech-to-text and voice on a GPU. Tested with saved pictures on Kaggle | 454 ms (test only) |

Version A is slow because the cloud text model takes about 3 seconds just to send its first word.
Version B is faster but I can't control what happens inside it. So I built version C with models I can speed up myself.

## How version C gets under 500 ms

1. **Look at the picture while the user is still talking.** When speech starts, the vision model already reads the newest camera frame. When you stop, it only has to read your question.
2. **Say the object first.** I tell the model to answer like "Red apple, shiny skin." The voice starts on "Red apple," while the rest is still being written.
3. **Use two GPUs.** One has the vision model. The other has speech-to-text and the voice.
4. **Keep things small.** Image size 336 px, no random sampling, models loaded and warmed up before the first question.

On one test photo, each trick helped like this:

| Step | Time to first audio |
|---|---|
| First working pipeline | 673 ms |
| Name the object first | 555 ms |
| Also read the image early | about 404 ms |

## The four phases

### Phase 1: Streaming input and voice detection
**What it asks:** take webcam and microphone over WebRTC or WebSockets, and detect when the user starts and stops talking.

**What I did:**
- Versions A and B use Pipecat with SmallWebRTC. Version C is not a live app, so it has no input stage.
- Voice detection uses Silero VAD. In version A, Smart Turn v3 also decides if a sentence is finished.
- I wrote `voice_agent/metrics.py` to save the time of every event to a CSV file.

**Result (version A, 37 sentences in three situations):** Smart Turn gave its answer about 82 ms after the VAD saw silence (max 101 ms).
Sometimes it says "not finished" and a 1 second silence timer ends the turn instead. This happened 17 times out of 37, and it is the reason some replies wait one extra second.

| Situation | Sentences | Used the 1 s timer |
|---|---|---|
| Quiet room | 7 | 3 |
| Background noise | 18 | 5 |
| Pauses while speaking | 12 | 9 |

Run `python -m reports.summarize` to print this from the saved files.

### Phase 2: Visual buffering and token saving
**What it asks:** do not send every video frame to the model. Keep only useful ones.

**What I did** (`voice_agent/keyframes.py`, used by all three versions):
1. The camera gives 30 pictures per second. I only look at 3 per second.
2. I shrink each picture to a 32x32 grey image and compare it with the last picture I kept.
3. If it changed enough, I keep it. If not, I throw it away.
4. At most 3 pictures are kept, shrunk to 256 px (336 px in version C). The newest picture is always the last one.
5. A small brightness change (camera auto-exposure) is ignored. A big one, like lights off, still counts as a change.

**Result in live use:** the filter kept 335 of 710 and 234 of 531 sampled frames, so about 45%.

**Result in my test video** (`python -m benchmarks.bench_frames`: 12 scenes, camera noise, flicker, 40 questions):

| Method | Images sent | Scenes still available to the model |
|---|---|---|
| Only the newest frame | 40 | 45% |
| Last 3 frames | 120 | 53% |
| **My change filter** | 114 | **99%** |

So the filter sends about the same number of pictures as "last 3 frames" but keeps far more of the scenes that matter.
Compared with sending every 30 fps frame of the last 6 seconds, it saves 98% of the images.
The test video uses 5 of my own photos (not published) and 7 made-up scenes, so it only shows how the filter behaves.

### Phase 3: Streaming answers and speed
**What it asks:** stream the speech while the answer is still being made, measure the time to the first audio over many runs, and check that the answers are right.

**What I did:** the answer is spoken in pieces. In version C the first piece is the object name. Versions A and B stream from the model too.

**Speed results** (time from when the voice detector says "stopped" to the first audio):

| Test | Runs | Median | Under 500 ms? |
|---|---|---|---|
| A. Separate stages | several runs (saved in `metrics/`) | about 4.4 s (4.2 to 4.5 s in each file) | No |
| B. Gemini Live | 20 replies (`metrics/live_latency_*.csv`) | **about 1.1 s** (fastest 765 ms, slowest 3.8 s, none under 500 ms) | No |
| C. GPU pipeline, 150 CORe50 images (Kaggle) | 150 | **454 ms** (95% under 547 ms, max 599) | 127 of 150 |
| C. GPU pipeline, 14 photos | 14 | 415 ms | 10 of 14 |

For version C I used the same computer-made question each time ("What am I holding in my hand?"), the image was read before the timer
started, I added 100 ms for the silence wait, and network and playback time are not included.

**Accuracy results** (does the answer match what the camera sees?):

| Test | Result |
|---|---|
| C, 150 CORe50 images, automatic word check | 107 of 150 (71%) |
| C, same, counting cans named by brand ("Pepsi") as correct | 112 of 150 (75%). I added this rule after seeing the results |
| C, 14 photos, main object right | 14 of 14 (colours and small details were sometimes wrong) |
| A, 30 live questions, checked by me by hand | 27 of 30 (90%) |

The weakest objects in CORe50 were light bulbs (7 of 15) and glasses (9 of 15).

### Phase 4: Interrupting the bot
**What it asks:** when the user speaks while the bot is talking, stop generating and stop playing within 150 ms.

**What I did:** in version A, Pipecat cancels the bot when the VAD hears speech.

**Result (version A, 7 interruptions with the 0.1 s setting, `python -m reports.barge_report`):** the bot stopped a median of **9.2 ms** (max 10.0 ms) after the VAD heard me,
and the "stop" signal reached the output in 5.5 ms (max 6.1 ms). All 7 were within 150 ms, and no old audio leaked after the stop.
My VAD needs 0.1 s of speech before it says "speech started", so counted from when I begin speaking it is about 110 ms.
My first test used a 0.2 s start time: 5 interruptions, the same 8.7 ms after the VAD, but about 210 ms from when I started speaking, which was too slow. Changing the setting fixed it.
These are server times. Sound that is already in the browser's buffer is not counted. I tested with headphones in a quiet room only.

## Design

The program is split into parts that run on their own and talk through queues or Pipecat frames:

```
browser camera + mic
   |
[input]    VAD (speech start/stop) and frame filter
   |
[thinking] speech to text -> vision model -> text to speech      (separate worker thread or GPU)
   |
[output]   a sender task streams each audio chunk as soon as it exists
```

Because they are separate, the sender can stop at once when an interruption comes, even if the model is still running.

## Folder guide

```
apps/            the Mac apps: bot.py (A), bot_live.py and bot_fast.py (B)
voice_agent/     shared code: keyframes.py (Phase 2 frame filter), metrics.py (timing events to CSV), gpu_pipeline.py (version C GPU models)
benchmarks/      bench_frames.py, bench_gpu.py (Phase 2 and 3), bench_gemini.py, bench_groq.py, floor_test.py (early speed experiments)
reports/         latency_report.py, barge_report.py, summarize.py, accuracy_summary.py, make_sheet.py (turn saved data into numbers)
tests/           test_keyframes.py, test_metrics.py
notebooks/       kagglenotebook_clean.ipynb (GPU experiments)
data/            okay.wav, accuracy_sheet.csv, core50_results.csv (150-image results)
metrics/         raw measurements written by every run
logs/            saved run and benchmark logs
```

## How to run

**On a Mac with Apple Silicon (versions A and B)**
```bash
bash setup.sh          # makes a virtual environment, installs everything, runs the tests
# open .env and put your Google AI Studio key in GOOGLE_API_KEY
python -m apps.bot          # then open http://localhost:7860
python -m apps.bot_live     # Gemini Live version
```
Settings are environment variables, for example `FRAME_MODE=filter|latest|all`, `VAD_START_SECS=0.1`, `SCENARIO=myrun`, `REPLY_STYLE=long`.
Every run writes CSV files to `metrics/`. Then:
```bash
python -m reports.latency_report    # speed of each stage
python -m reports.barge_report      # interruption times
python -m reports.summarize         # voice detection
python -m benchmarks.bench_frames      # Phase 2 test
```

**On a GPU machine (version C)**
```bash
pip install -r requirements-gpu.txt       # also install espeak-ng
python -m benchmarks.bench_gpu --core50              # Phase 3 test (about 150 images)
```
On Kaggle I ran the same test in a notebook (`notebooks/kagglenotebook_clean.ipynb`). There is also a `Dockerfile` for `benchmarks/bench_gpu.py`, but I have not built it.

## Tests
```bash
python -m pytest -q
```
There are 13 tests. They check the frame filter (including a bug I found where an old picture was sent as the "current view"), the timing code,
and the speed and accuracy summary code.
They do not need a GPU or an API key.

## Problems I faced

- **Rate limit on a faster API.** Groq stopped my test with an error 429 about too many output tokens. Limiting the reply length fixed it.
- **Wrong API version.** My Gemini test gave a 404. The library used API version `v1` by default, but my model needed `v1beta`.
- **Kokoro would not install on Python 3.13.** I installed it without its dependency check and added the needed packages by hand.
- **Reading the image early gave broken answers.** Answers started with "A high" and stopped. Passing the saved memory under the name `past_key_values` fixed it. I do not fully know why the first name failed.
- **iPhone photos (HEIC) were not found.** I converted them to JPG.
- **Cans were marked wrong.** The model said "Pepsi" instead of "can". I count brand names as correct but I show both scores.
- **Brightness flicker looked like new scenes.** The first version of my filter kept too many frames. Ignoring small brightness changes fixed it.

## Limits

- Under 500 ms was only shown in the GPU test with saved images. A live webcam run would also add network time, and my short live try with a wide camera picture was not accurate enough.
- In version C the first sound is only the object name. I did not measure the gap before the next words.
- In the version C test I add 100 ms for a silence wait. A real live app with such a short wait could cut in when someone pauses to think.
- The 150-image accuracy uses an automatic word check, and I also changed my counting rule after seeing the results.
- My 30 live answers were marked by hand, so the 90% is only a rough number.
- Version A cannot reach 500 ms because the cloud model is too slow.

## Credits
- Object images: CORe50 by Lomonaco and Maltoni (2017), licence CC BY 4.0, https://vlomonaco.github.io/core50 (downloaded by the benchmark, not stored here).
- Models and tools: Pipecat, Silero VAD, Smart Turn v3, Whisper, Qwen2.5-VL-3B-Instruct, Kokoro, Gemini.
- My API key is read from `.env`, which is not uploaded.
