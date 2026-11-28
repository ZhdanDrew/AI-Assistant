"""Development-only synthetic question fixtures. No audio playback or answer synthesis."""

import ctypes as c
import json
import wave
from pathlib import Path

import numpy as np

CASES = [
    ("en_clear", "en-us", "What is a lifeboat?", 150, 0),
    ("en_fast", "en-gb-x-rp", "What is a risk assessment?", 190, 0),
    ("en_noise", "en-us", "What is a life jacket?", 160, 0.008),
    ("ru_clear", "ru", "Что такое оценка риска?", 155, 0),
    ("uk_clear", "uk", "Що таке рятувальний жилет?", 150, 0),
    ("ru_mixed", "ru", "Что такое risk assessment?", 145, 0.002),
    ("uk_fast", "uk", "Що таке якір?", 185, 0),
    ("en_slow", "en-gb-x-rp", "What is a cargo hold?", 120, 0.003),
]


def generate(out):
    import espeakng_loader as loader

    dll = c.CDLL(str(loader.get_library_path()))
    rate = dll.espeak_Initialize(
        2, 0, str(Path(loader.get_data_path()).parent).encode("utf-8"), 0
    )
    if rate < 0:
        raise RuntimeError("Could not initialize fixture generator")
    samples = []

    @c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
    def collect(wav, n, events):
        if wav and n:
            samples.append(c.string_at(wav, 2 * n))
        return 0

    dll.espeak_SetSynthCallback(collect)
    out.mkdir(parents=True, exist_ok=True)
    boundaries = {}
    for name, voice, text, speed, noise in CASES:
        samples.clear()
        if dll.espeak_SetVoiceByName(voice.encode()) != 0:
            raise RuntimeError(voice)
        dll.espeak_SetParameter(1, speed, 0)
        encoded = text.encode() + b"\0"
        if dll.espeak_Synth(encoded, len(encoded), 0, 1, 0, 1, None, None) != 0:
            raise RuntimeError(text)
        dll.espeak_Synchronize()
        values = np.frombuffer(b"".join(samples), "<i2").astype(np.float32)
        boundaries[name] = float(np.flatnonzero(np.abs(values) > 150)[-1] + 1) / rate
        if noise:
            values += np.random.default_rng(42).normal(0, noise * 32768, len(values))
        with wave.open(str(out / (name + ".wav")), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", ""))
            f.writeframes(values.clip(-32768, 32767).astype("<i2").tobytes())
    dll.espeak_Terminate()
    (out / "speech_ends.json").write_text(
        json.dumps(boundaries, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    generate(Path(__file__).parent / "audio")
