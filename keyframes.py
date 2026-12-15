"""Phase 2: dynamic visual buffering.

Turns a 30 fps camera stream into a few meaningful key frames.

1. Sampling:  only `sample_fps` frames per second are looked at.
2. Change detection: a sampled frame is kept only if it differs enough from the
   last kept frame. On a 32x32 grayscale thumbnail we compare the picture itself
   (mean absolute difference AFTER removing the overall brightness shift, so camera
   auto-exposure and lamp flicker are ignored) and, separately, the overall brightness
   (a big jump, for example lights switched off, still counts as a change).
3. Resize: kept frames are shrunk so the longest side is `max_side` pixels.
4. Freshness: the LAST frame returned by select() is always the newest sampled
   frame, so "the last frame is the current view" is always true.

This module has no Pipecat dependency, so it can be unit-tested and benchmarked
offline (see test_keyframes.py and bench_frames.py).
"""
import time
from collections import deque

import numpy as np
from PIL import Image

MODES = ("filter", "latest", "all")


class KeyframeBuffer:
    def __init__(self, mode="filter", sample_fps=3.0, diff_threshold=8.0,
                 max_frames=3, max_side=256, brightness_threshold=25.0,
                 clock=time.monotonic):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.sample_fps = sample_fps
        self.diff_threshold = diff_threshold
        self.max_frames = max_frames
        self.max_side = max_side
        self.brightness_threshold = brightness_threshold
        self._clock = clock

        self.frames_in = 0
        self.frames_sampled = 0
        self.frames_kept = 0
        self._last_sample_t = None
        self._kept = deque(maxlen=max_frames)
        self._recent = deque(maxlen=max_frames)
        self._latest = None
        self._latest_was_kept = False

    def _entry(self, img):
        img = img.convert("RGB")
        img.thumbnail((self.max_side, self.max_side))
        sig = np.asarray(img.convert("L").resize((32, 32)), dtype=np.int16)
        return {"img": img, "sig": sig}

    def offer(self, frame):
        """Offer a Pipecat image frame (has .format, .size, .image)."""
        self.frames_in += 1
        if not self._due():
            return False
        img = Image.frombytes(frame.format or "RGB", frame.size, frame.image)
        return self._take(img)

    def offer_image(self, img):
        """Offer a PIL image (used by tests and the offline benchmark)."""
        self.frames_in += 1
        if not self._due():
            return False
        return self._take(img)

    def _due(self):
        now = self._clock()
        if self._last_sample_t is not None and now - self._last_sample_t < 1.0 / self.sample_fps:
            return False
        self._last_sample_t = now
        return True

    def _take(self, img):
        self.frames_sampled += 1
        entry = self._entry(img)
        self._latest = entry
        self._recent.append(entry)
        last = self._kept[-1] if self._kept else None
        keep = last is None or self._changed(entry["sig"], last["sig"])
        if keep:
            self._kept.append(entry)
            self.frames_kept += 1
        self._latest_was_kept = keep
        return keep

    def _changed(self, new, old):
        diff = new - old
        shift = float(diff.mean())                       # overall brightness change
        texture = float(np.abs(diff - shift).mean())     # what changed in the picture
        return texture > self.diff_threshold or abs(shift) > self.brightness_threshold

    def select(self):
        """Return the list of entries ({'img': PIL image, 'sig': array}) to send, oldest first."""
        if self._latest is None:
            return []
        if self.mode == "latest":
            return [self._latest]
        if self.mode == "all":
            return list(self._recent)
        chosen = list(self._kept)
        if not self._latest_was_kept:
            # Same scene as the last kept frame: show its NEWEST view instead.
            chosen[-1] = self._latest
        return chosen


def message_role(message):
    """Role of a chat message. Works for plain dicts and for wrapper objects
    (Gemini adds 'thought signature' messages that are not dicts)."""
    if isinstance(message, dict):
        return message.get("role")
    inner = getattr(message, "message", None)
    if isinstance(inner, dict):
        return inner.get("role")
    return getattr(message, "role", None)
