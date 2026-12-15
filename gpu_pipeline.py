"""GPU models for the sub-500 ms pipeline (the code tested in the Kaggle notebook).

Speed tricks (see README):
  1. The camera image is read by the vision model WHILE the user is still talking
     (prefill of the KV cache). Only the question is processed after speech ends.
  2. The model is told to name the object first, so the voice can start on a short
     first phrase (for example "Red apple,") before the full answer exists.
  3. Models sit on two GPUs: vision model on vlm_device, speech models on audio_device.

Needs: torch, transformers (>=5), kokoro 0.9.4, scipy, pillow. Not imported by the tests.
"""
import re
import time

import numpy as np

VLM_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
STT_NAME = "openai/whisper-base.en"
VOICE = "af_heart"
IMAGE_SIDE = 336
INSTRUCTION = "Name the object first, then a comma, then one short detail."
MAX_NEW_TOKENS = 40
FIRST_PHRASE = re.compile(r"[,.!?]")


def first_phrase_ready(text):
    """True when the text is long enough to start speaking."""
    return bool(FIRST_PHRASE.search(text)) or len(text.split()) > 4


class GpuEngine:
    sample_rate_out = 24000

    def __init__(self, vlm_device="cuda:0", audio_device="cuda:1"):
        import torch
        from kokoro import KPipeline
        from transformers import (AutoModelForImageTextToText, AutoProcessor,
                                  WhisperForConditionalGeneration, WhisperProcessor)
        self.torch = torch
        self.vdev, self.adev = vlm_device, audio_device
        self.proc_v = AutoProcessor.from_pretrained(VLM_NAME)
        self.vlm = AutoModelForImageTextToText.from_pretrained(
            VLM_NAME, dtype=torch.float16, device_map=vlm_device).eval()
        self.tts = KPipeline(lang_code="a", device=audio_device)
        self.proc_s = WhisperProcessor.from_pretrained(STT_NAME)
        self.stt = WhisperForConditionalGeneration.from_pretrained(
            STT_NAME, dtype=torch.float16).to(audio_device).eval()
        eos = self.vlm.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.warm_up()

    # ---------- speech in / out ----------
    def transcribe(self, wav16k):
        torch = self.torch
        feats = self.proc_s(wav16k, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            out = self.stt.generate(feats.to(self.adev, torch.float16))
        return self.proc_s.batch_decode(out, skip_special_tokens=True)[0].strip()

    def synthesize(self, text):
        """Yield audio chunks (float32, 24 kHz) as Kokoro produces them."""
        for part in self.tts(text, voice=VOICE):
            yield part.audio.cpu().numpy()

    def synthetic_question(self, text="What am I holding in my hand?"):
        from scipy.signal import resample_poly
        audio = next(iter(self.synthesize(text)))
        return resample_poly(audio, 2, 3).astype(np.float32)  # 24 kHz -> 16 kHz

    # ---------- vision ----------
    def _messages(self, pic, text):
        return [{"role": "user", "content": [
            {"type": "image", "image": pic}, {"type": "text", "text": text}]}]

    def prefill(self, image):
        """Read the image into the KV cache. Call while the user is still speaking."""
        torch = self.torch
        pic = image.copy()
        pic.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        with torch.inference_mode():
            base = self.proc_v.apply_chat_template(
                self._messages(pic, "x"), add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt").to(self.vdev, torch.float16)
            ids = base["input_ids"]
            cut = ids[0].tolist().index(self.vlm.config.vision_end_token_id) + 1
            prefix, grid = ids[:, :cut], base["image_grid_thw"]
            pmm = (prefix == self.vlm.config.image_token_id).int()
            ppos, _ = self.vlm.model.get_rope_index(prefix, pmm, image_grid_thw=grid)
            pre = self.vlm(input_ids=prefix, position_ids=ppos, mm_token_type_ids=pmm,
                           pixel_values=base["pixel_values"], image_grid_thw=grid,
                           use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize(self.vdev)
        return {"pic": pic, "prefix": prefix, "grid": grid, "cut": cut,
                "cache": pre.past_key_values}

    def respond(self, pre, wav16k, history, cancel, emit):
        """Question audio -> text -> answer. Calls emit(kind, value) from this thread.

        kinds: "transcript" (str), "audio" (float32 array), "answer" (str).
        Stops quickly when cancel (threading.Event) is set.
        Returns timings in ms, measured from the start of this call.
        """
        torch = self.torch
        start = time.perf_counter()
        ms = lambda: (time.perf_counter() - start) * 1000
        t_first = [None]  # time of the first audio chunk
        raw_emit = emit

        def emit(kind, value):
            if kind == "audio" and t_first[0] is None:
                t_first[0] = ms()
            raw_emit(kind, value)

        heard = self.transcribe(wav16k)
        stt_ms = ms()
        emit("transcript", heard)
        if cancel.is_set():
            return {"heard": heard, "text": "", "stt_ms": stt_ms, "first_audio_ms": t_first[0], "cancelled": True}

        question = (history + heard).strip()
        text_in = self.proc_v.apply_chat_template(
            self._messages(pre["pic"], question + " " + INSTRUCTION),
            add_generation_prompt=True, tokenize=False)
        tail = text_in.split("<|vision_end|>", 1)[1]
        text, first_text, tokens = "", None, []
        with torch.inference_mode():
            suffix = self.proc_v.tokenizer(tail, add_special_tokens=False,
                                           return_tensors="pt").input_ids.to(self.vdev)
            full = torch.cat([pre["prefix"], suffix], dim=1)
            mm = (full == self.vlm.config.image_token_id).int()
            pos, _ = self.vlm.model.get_rope_index(full, mm, image_grid_thw=pre["grid"])
            out = self.vlm(input_ids=suffix, position_ids=pos[..., pre["cut"]:],
                           past_key_values=pre["cache"], use_cache=True, logits_to_keep=1)
            nxt = pos[..., -1:] + 1
            for _ in range(MAX_NEW_TOKENS):
                if cancel.is_set():
                    break
                tok = out.logits[:, -1:].argmax(-1)
                if tok.item() in self.eos:
                    break
                tokens.append(tok.item())
                text = self.proc_v.tokenizer.decode(tokens, skip_special_tokens=True)
                if first_text is None and first_phrase_ready(text):
                    first_text = text
                    self._speak(first_text, cancel, emit)
                out = self.vlm(input_ids=tok, position_ids=nxt, past_key_values=out.past_key_values,
                               use_cache=True, logits_to_keep=1)
                nxt = nxt + 1
        if not cancel.is_set():
            if first_text is None and text:
                first_text = text
                self._speak(text, cancel, emit)
                rest = ""
            else:
                rest = text[len(first_text or ""):].strip(" ,.")
            if rest:
                self._speak(rest, cancel, emit)
        emit("answer", text)
        return {"heard": heard, "text": text, "stt_ms": stt_ms,
                "first_audio_ms": t_first[0], "cancelled": cancel.is_set()}

    def _speak(self, text, cancel, emit):
        for chunk in self.synthesize(text):
            if cancel.is_set():
                return
            emit("audio", chunk)

    def warm_up(self):
        import threading
        from PIL import Image
        img = Image.new("RGB", (336, 336), "gray")
        wav = self.synthetic_question()
        for _ in range(3):
            self.respond(self.prefill(img), wav, "", threading.Event(), lambda k, v: None)
