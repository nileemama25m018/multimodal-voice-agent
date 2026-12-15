import base64
import io
import os
import time

from dotenv import load_dotenv
from loguru import logger
from PIL import Image

from voice_agent.keyframes import KeyframeBuffer, message_role
from voice_agent.metrics import MetricsRecorder
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputImageRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    UserImageRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

try:
    from pipecat.frames.frames import InterruptionFrame
except ImportError:  # older naming
    from pipecat.frames.frames import StartInterruptionFrame as InterruptionFrame

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import MLXModel, WhisperSTTServiceMLX
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

load_dotenv(override=True)

# Settings are read from environment variables so every run can be labelled.
SMART_TURN_STOP_SECS = float(os.getenv("SMART_TURN_STOP_SECS", "1.0"))
VAD_START_SECS = float(os.getenv("VAD_START_SECS", "0.1"))
SCENARIO = os.getenv("SCENARIO", "e2e")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "TINY")  # TINY, MEDIUM, LARGE_V3_TURBO_Q4
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "af_heart")
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "256"))
REPLY_STYLE = os.getenv("REPLY_STYLE", "short")  # short (default) or long (barge-in tests)

# Visual buffer settings (Phase 2).
FRAME_MODE = os.getenv("FRAME_MODE", "filter")  # filter | latest | all
SAMPLE_FPS = float(os.getenv("SAMPLE_FPS", "3"))
# Mean absolute pixel difference (0-255) on a 32x32 grayscale thumbnail.
DIFF_THRESHOLD = float(os.getenv("DIFF_THRESHOLD", "8"))
IMAGES_PER_QUERY = int(os.getenv("IMAGES_PER_QUERY", "3"))
# Conversation memory: keep the last N text messages (user + assistant) in the context.
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

_BASE_PROMPT = (
    "You are a real-time voice assistant that can see the user's camera. "
    "Recent camera frames are attached to each question, oldest first; "
    "the last frame is the current view. "
)
if REPLY_STYLE == "long":
    SYSTEM_PROMPT = (
        _BASE_PROMPT
        + "Answer in detail, in at least five sentences, speaking naturally. "
        "Do not use lists, markdown, or emojis."
    )
else:
    SYSTEM_PROMPT = (
        _BASE_PROMPT
        + "Answer in one short sentence of at most 15 words. "
        "Do not use lists, markdown, or emojis."
    )

transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        video_in_enabled=True,
    ),
}


class EventLogger(FrameProcessor):
    """Passive observer for VAD, turn, bot-speaking and video events."""

    def __init__(self, recorder: MetricsRecorder):
        super().__init__()
        self._recorder = recorder
        self._last_video_log = 0.0
        self._video_count = 0
        self._bot_speaking = False

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._recorder.mark("vad_speech_started")
            if self._bot_speaking:
                self._recorder.mark("barge_in_vad_start")
                logger.info("VAD: speech started while the bot was speaking (barge-in)")
            else:
                logger.info("VAD: speech started")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._recorder.mark("vad_speech_stopped")
            logger.info("VAD: speech stopped")
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._recorder.mark("turn_started")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._recorder.mark("turn_stopped")
            logger.info("TURN: stopped")
        elif isinstance(frame, BotStartedSpeakingFrame):
            if direction == FrameDirection.UPSTREAM:
                self._bot_speaking = True
                self._recorder.mark("bot_started_speaking")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if direction == FrameDirection.UPSTREAM:
                self._bot_speaking = False
                self._recorder.mark("bot_stopped_speaking")
        elif isinstance(frame, (InputImageRawFrame, UserImageRawFrame)):
            self._video_count += 1
            now = time.time()
            if now - self._last_video_log >= 1.0:
                logger.debug(f"VIDEO: {self._video_count} frames/s, size={frame.size}")
                self._video_count = 0
                self._last_video_log = now

        await self.push_frame(frame, direction)


class VisionInjector(FrameProcessor):
    """Feeds camera frames to the KeyframeBuffer and attaches keyframes to LLM requests.

    Raw video frames are consumed here (not forwarded). When the user aggregator
    asks the LLM to run, images from earlier turns are removed from the context
    history and the currently selected keyframes are added.
    """

    def __init__(self, recorder: MetricsRecorder):
        super().__init__()
        self._recorder = recorder
        self._buffer = KeyframeBuffer(
            mode=FRAME_MODE, sample_fps=SAMPLE_FPS, diff_threshold=DIFF_THRESHOLD,
            max_frames=IMAGES_PER_QUERY, max_side=IMAGE_MAX_SIDE,
        )
        self._requests = 0
        self._images_sent = 0
        self._bytes_sent = 0

    @staticmethod
    def _encode(img) -> str:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def _has_image(message) -> bool:
        if not isinstance(message, dict):
            return False
        content = message.get("content")
        if isinstance(content, list):
            return any(
                isinstance(part, dict) and part.get("type") == "image_url"
                for part in content
            )
        return False

    def write_summary(self, label: str):
        """Save the frame statistics of this session (used in the report)."""
        b = self._buffer
        try:
            os.makedirs("metrics", exist_ok=True)
            path = f"metrics/frames_{label}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            with open(path, "w") as f:
                f.write(
                    "mode,sample_fps,diff_threshold,max_images_per_query,frames_in,"
                    "frames_sampled,frames_kept,requests,images_sent,kb_sent\n"
                )
                f.write(
                    f"{FRAME_MODE},{SAMPLE_FPS},{DIFF_THRESHOLD},{IMAGES_PER_QUERY},"
                    f"{b.frames_in},{b.frames_sampled},{b.frames_kept},"
                    f"{self._requests},{self._images_sent},{self._bytes_sent // 1024}\n"
                )
            logger.info(
                f"FRAMES summary [{FRAME_MODE}]: in={b.frames_in}, sampled={b.frames_sampled}, "
                f"kept={b.frames_kept}, requests={self._requests}, "
                f"images_sent={self._images_sent}, {self._bytes_sent // 1024} KB sent. Saved {path}"
            )
        except Exception as e:
            logger.error(f"Could not write frame summary: {e}")

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, (InputImageRawFrame, UserImageRawFrame)):
            try:
                self._buffer.offer(frame)
            except Exception as e:
                logger.error(f"Keyframe buffer error: {e}")
            return  # consume: do not forward raw video downstream

        if isinstance(frame, LLMContextFrame):
            self._recorder.mark("llm_request")
            chosen = self._buffer.select()
            if chosen:
                try:
                    ctx = frame.context
                    old = ctx.get_messages()
                    kept_msgs = [m for m in old if not self._has_image(m)]
                    removed = len(old) - len(kept_msgs)
                    # Keep the context small: only the last MAX_HISTORY_MESSAGES texts.
                    trimmed = kept_msgs[-MAX_HISTORY_MESSAGES:]
                    while trimmed and message_role(trimmed[0]) != "user":
                        trimmed = trimmed[1:]  # a conversation must start with the user
                    if removed or len(trimmed) != len(kept_msgs):
                        ctx.set_messages(trimmed)

                    t0 = time.perf_counter()
                    parts = [{
                        "type": "text",
                        "text": "Camera frames, oldest to newest (the last one is the current view):",
                    }]
                    nbytes = 0
                    for entry in chosen:
                        b64 = self._encode(entry["img"])
                        nbytes += len(b64)
                        parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        })
                    ctx.add_message({"role": "user", "content": parts})

                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    self._requests += 1
                    self._images_sent += len(chosen)
                    self._bytes_sent += nbytes
                    b = self._buffer
                    logger.info(
                        f"KEYFRAMES mode={FRAME_MODE}: camera_in={b.frames_in}, "
                        f"sampled={b.frames_sampled}, kept={b.frames_kept}, "
                        f"sent_now={len(chosen)} ({nbytes // 1024} KB b64, encode {ms} ms, "
                        f"old images removed: {removed})"
                    )
                    self._recorder.mark("image_attached")
                except Exception as e:
                    logger.error(f"Image attach failed: {e}")
            else:
                logger.warning("No camera frame available yet")

        await self.push_frame(frame, direction)


class StageTap(FrameProcessor):
    """Records the first event of each stage: STT text, LLM token, TTS audio.

    The 'tts' tap sits right before the output transport, so it also records
    the moment an interruption reaches the output and any audio that still
    leaks through after it.
    """

    def __init__(self, recorder: MetricsRecorder, position: str):
        super().__init__()
        self._recorder = recorder
        self._position = position
        self._first = False
        self._interrupted = False
        self._reply = []

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        r = self._recorder

        if self._position == "stt":
            if isinstance(frame, TranscriptionFrame):
                r.mark("stt_final")
                logger.info(f"STT: {frame.text!r}")
        elif self._position == "llm":
            if isinstance(frame, LLMFullResponseStartFrame):
                self._first = True
                self._reply = []
                r.mark("llm_response_start")
            elif isinstance(frame, LLMTextFrame):
                if self._first:
                    self._first = False
                    r.mark("llm_first_token")
                self._reply.append(frame.text)
            elif isinstance(frame, LLMFullResponseEndFrame):
                logger.info(f"BOT: {''.join(self._reply).strip()!r}")
        elif self._position == "tts":
            if isinstance(frame, InterruptionFrame):
                r.mark("interruption_at_output")
                self._interrupted = True
            elif isinstance(frame, TTSStartedFrame):
                self._first = True
                self._interrupted = False
                r.mark("tts_started")
            elif isinstance(frame, TTSAudioRawFrame):
                if self._interrupted:
                    r.mark("audio_after_interrupt")
                    self._interrupted = False
                elif self._first:
                    self._first = False
                    r.mark("tts_first_audio")

        await self.push_frame(frame, direction)


async def run_bot(transport, runner_args: RunnerArguments):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Put it in the .env file.")

    label = f"{SCENARIO}_fb{SMART_TURN_STOP_SECS}_vs{VAD_START_SECS}_{FRAME_MODE}"
    recorder = MetricsRecorder(label=label)
    vision = VisionInjector(recorder)
    logger.info(
        f"CONFIG: scenario={SCENARIO}, fallback={SMART_TURN_STOP_SECS}s, "
        f"vad_start={VAD_START_SECS}s, llm={GEMINI_MODEL}, whisper={WHISPER_MODEL}, "
        f"voice={KOKORO_VOICE}, image_max_side={IMAGE_MAX_SIDE}, reply_style={REPLY_STYLE}, "
        f"frame_mode={FRAME_MODE}, sample_fps={SAMPLE_FPS}, diff_threshold={DIFF_THRESHOLD}, "
        f"images_per_query={IMAGES_PER_QUERY}, max_history={MAX_HISTORY_MESSAGES}"
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        recorder.mark("client_connected")
        logger.info("Client connected, starting camera capture")
        try:
            await transport.input().capture_participant_media("camera")
        except Exception as e:
            logger.error(f"Camera capture failed: {e}")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        vision.write_summary(label)
        recorder.close()

    stt = WhisperSTTServiceMLX(
        settings=WhisperSTTServiceMLX.Settings(
            model=getattr(MLXModel, WHISPER_MODEL),
            language=Language.EN,
        ),
    )
    llm = GoogleLLMService(
        api_key=api_key,
        settings=GoogleLLMService.Settings(
            model=GEMINI_MODEL,
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    tts = KokoroTTSService(settings=KokoroTTSService.Settings(voice=KOKORO_VOICE))

    turn_analyzer = LocalSmartTurnAnalyzerV3(
        params=SmartTurnParams(stop_secs=SMART_TURN_STOP_SECS)
    )

    context = LLMContext([])
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(start_secs=VAD_START_SECS, stop_secs=0.2)
            ),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=turn_analyzer)],
            ),
        ),
    )

    pipeline = Pipeline([
        transport.input(),
        stt,
        StageTap(recorder, "stt"),
        user_agg,
        EventLogger(recorder),
        vision,
        llm,
        StageTap(recorder, "llm"),
        tts,
        StageTap(recorder, "tts"),
        transport.output(),
        assistant_agg,
    ])

    task = PipelineTask(pipeline, params=PipelineParams(enable_metrics=True))
    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)
    recorder.close()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()