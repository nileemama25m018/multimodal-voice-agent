"""Unit tests for the Phase 2 key-frame buffer."""
import numpy as np
from PIL import Image

from voice_agent.keyframes import KeyframeBuffer


def solid(v, size=(160, 120)):
    return Image.fromarray(np.full((size[1], size[0], 3), v, np.uint8))


def feed(buf, clock, images, fps=30):
    for img in images:
        buf.offer_image(img)
        clock["t"] += 1 / fps


def make(mode="filter", **kw):
    clock = {"t": 0.0}
    return KeyframeBuffer(mode=mode, clock=lambda: clock["t"], **kw), clock


def test_sampling_rate():
    buf, clock = make(sample_fps=3)
    feed(buf, clock, [solid(100)] * 90)            # 3 s of video at 30 fps
    assert buf.frames_in == 90
    assert 8 <= buf.frames_sampled <= 10           # about 3 fps


def test_static_scene_keeps_one_frame():
    buf, clock = make()
    feed(buf, clock, [solid(100)] * 150)
    assert buf.frames_kept == 1
    assert len(buf.select()) == 1


def test_scene_change_is_kept():
    buf, clock = make()
    feed(buf, clock, [solid(40)] * 60 + [solid(200)] * 60)
    assert buf.frames_kept == 2


def test_small_noise_is_ignored():
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(np.clip(100 + rng.normal(0, 3, (120, 160, 3)), 0, 255).astype(np.uint8))
            for _ in range(150)]
    buf, clock = make()
    feed(buf, clock, imgs)
    assert buf.frames_kept == 1


def test_last_selected_frame_is_the_newest_view():
    """Regression test: filter mode used to return an OLD kept frame as 'current view'."""
    buf, clock = make()
    feed(buf, clock, [solid(40)] * 30)                          # scene A
    newest = solid(42)                                          # tiny change, not kept
    feed(buf, clock, [newest] * 30)
    chosen = buf.select()
    assert buf.frames_kept == 1
    assert np.abs(np.asarray(chosen[-1]["img"], np.int16) - 42).max() <= 1


def test_max_frames_and_size_limit():
    buf, clock = make(max_frames=3, max_side=64)
    for v in (10, 80, 150, 220, 30):
        feed(buf, clock, [solid(v, (320, 240))] * 15)
    chosen = buf.select()
    assert len(chosen) <= 3
    assert max(chosen[0]["img"].size) <= 64


def test_modes():
    for mode, n in (("latest", 1),):
        buf, clock = make(mode)
        feed(buf, clock, [solid(10)] * 20 + [solid(200)] * 20)
        assert len(buf.select()) == n
    buf, clock = make("all")
    feed(buf, clock, [solid(10)] * 20 + [solid(200)] * 20)
    assert len(buf.select()) >= 2


def test_empty_buffer():
    buf, _ = make()
    assert buf.select() == []


def test_flicker_is_ignored_but_lights_off_is_kept():
    rng = np.random.default_rng(1)
    base = rng.integers(60, 200, (120, 160, 3)).astype(np.int16)

    def img(shift):
        return Image.fromarray(np.clip(base + shift, 0, 255).astype(np.uint8))

    buf, clock = make()
    feed(buf, clock, [img(0)] * 30 + [img(10)] * 30 + [img(-10)] * 30)   # exposure flicker
    assert buf.frames_kept == 1
    feed(buf, clock, [img(-120)] * 30)                                    # lights off
    assert buf.frames_kept == 2


def test_message_role_handles_wrapper_objects():
    """Regression: Gemini adds non-dict messages; .get() on them crashed the image attach."""
    from voice_agent.keyframes import message_role

    class Wrapped:                     # looks like Pipecat's LLMSpecificMessage
        def __init__(self, message):
            self.message = message

    assert message_role({"role": "user", "content": "hi"}) == "user"
    assert message_role(Wrapped({"role": "model"})) == "model"
    assert message_role(object()) is None
