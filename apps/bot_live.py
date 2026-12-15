import os
import time

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from voice_agent.keyframes import KeyframeBuffer
from pipecat.frames.frames import (
    InputImageRawFrame, LLMRunFrame, UserImageRawFrame, TTSAudioRawFrame, VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair, LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.google.gemini_live.llm import (
    GeminiLiveLLMService, GeminiVADParams,
)
from pipecat.transports.base_transport import TransportParams

load_dotenv(override=True)
MODEL = os.getenv("LIVE_MODEL", "models/gemini-4-live")

transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True, audio_out_enabled=True, video_in_enabled=True
    ),
}


class FrameGate(FrameProcessor):
    """Phase 2 for Gemini Live: only camera frames that CHANGED reach the model.

    Camera frames are sampled at 3 fps, compared with the last kept frame
    (32x32 grayscale difference) and dropped when the scene did not change.
    This saves upload bandwidth and model tokens.
    """

    def __init__(self):
        super().__init__()
        self._buffer = KeyframeBuffer(
            mode="filter", sample_fps=float(os.getenv("SAMPLE_FPS", "3")),
            diff_threshold=float(os.getenv("DIFF_THRESHOLD", "8")),
        )

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (InputImageRawFrame, UserImageRawFrame)):
            try:
                keep = self._buffer.offer(frame)
            except Exception as e:
                logger.error(f"Frame gate error: {e}")
                keep = True
            b = self._buffer
            if keep:
                logger.info(f"FRAME GATE: sent a changed frame (camera={b.frames_in}, "
                            f"sampled={b.frames_sampled}, sent={b.frames_kept})")
                await self.push_frame(frame, direction)
            return
        await self.push_frame(frame, direction)


class Timer(FrameProcessor):
    """Time from 'user stopped' (VAD) to the first audio of the reply."""

    def __init__(self):
        super().__init__()
        self._stop = None
        self._all = []
        os.makedirs("metrics", exist_ok=True)
        self._path = f"metrics/live_latency_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        with open(self._path, "w") as f:
            f.write("turn,vad_stop_to_first_audio_ms\n")

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._stop = None
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._stop = time.perf_counter()
        elif isinstance(frame, TTSAudioRawFrame) and self._stop:
            ms = (time.perf_counter() - self._stop) * 1000
            self._stop = None
            self._all.append(ms)
            with open(self._path, "a") as f:        # saved after every turn
                f.write(f"{len(self._all)},{ms:.0f}\n")
            median = sorted(self._all)[len(self._all) // 2]
            logger.info(f"LATENCY: {ms:.0f} ms (median {median:.0f}, n={len(self._all)})")
        await self.push_frame(frame, direction)


async def run_bot(transport, runner_args: RunnerArguments):
    llm = GeminiLiveLLMService(
        api_key=os.getenv("GOOGLE_API_KEY"),
        settings=GeminiLiveLLMService.Settings(
            model=MODEL,
            system_instruction=(
                "You can see the user's camera. "
                "Answer in one short sentence."
            ),
            vad=GeminiVADParams(silence_duration_ms=200),
        ),
    )
    user_agg, assistant_agg = LLMContextAggregatorPair(
        LLMContext([]),
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2))
        ),
    )
    pipeline = Pipeline([
        transport.input(), FrameGate(), user_agg, llm, Timer(),
        transport.output(), assistant_agg,
    ])
    task = PipelineTask(pipeline, params=PipelineParams(enable_metrics=True))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        await transport.input().capture_participant_media("camera")
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await task.cancel()

    await PipelineRunner(handle_sigint=runner_args.handle_sigint).run(task)


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main
    main()