import wave

from pipecat.frames.frames import OutputAudioRawFrame, VADUserStoppedSpeakingFrame

from apps import bot_live

with wave.open("data/okay.wav") as w:
    OKAY = w.readframes(w.getnframes())


class FillerTimer(bot_live.Timer):
    """Plays a cached 'Okay' when the user goes quiet; still times the real answer."""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.push_frame(
                OutputAudioRawFrame(audio=OKAY, sample_rate=24000, num_channels=1)
            )


bot_live.Timer = FillerTimer
bot = bot_live.bot

if __name__ == "__main__":
    from pipecat.runner.run import main
    main()