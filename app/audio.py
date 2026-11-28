"""20 ms frames, bounded capture queues and a client-side speech endpoint."""

import asyncio
import math
import queue
import threading
import time
import wave
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import pyaudiowpatch as pa
import soxr
import webrtcvad

RATE, SAMPLES, FRAME_MS = 16000, 320, 20
CLOCK = time.perf_counter


def input_devices():
    with pa.PyAudio() as audio:
        return [
            d for d in audio.get_device_info_generator() if d["maxInputChannels"] > 0
        ]


def device_key(d):
    return f"{d['hostApi']} / {d['name']}"


class Converter:
    def __init__(self, rate, channels, suppress):
        self.channels, self.suppress = channels, suppress
        self.converter = (
            soxr.ResampleStream(rate, RATE, 1, dtype="float32", quality="LQ")
            if rate != RATE
            else None
        )
        self.pending = bytearray()
        self.envelope = 0.0

    def feed(self, raw, last=False):
        values = (
            np.frombuffer(raw, "<i2")
            .reshape(-1, self.channels)
            .astype(np.float32)
            .mean(axis=1)
        )
        if values.size:
            values -= values.mean()
            rms = float(np.sqrt(np.mean(values * values)))
            self.envelope = max(rms, self.envelope * 0.94)
            gain = min(32.0, max(1.0, 1100 / max(self.envelope, 1.0)))
            values *= gain
            if self.suppress and rms * gain < 35:
                values *= 0.5
        if self.converter:
            values = self.converter.resample_chunk(values, last=last)
        self.pending.extend(values.clip(-32768, 32767).astype("<i2").tobytes())
        while len(self.pending) >= SAMPLES * 2:
            frame = bytes(self.pending[: SAMPLES * 2])
            del self.pending[: SAMPLES * 2]
            yield frame


class Capture:
    def __init__(self, settings, on_status, wav=None):
        self.s, self.wav, self.status = settings, wav, on_status
        self.frames = queue.Queue(maxsize=150)
        self.stop = threading.Event()
        self.dropped = 0
        self.drop_segments = self.frame_count = 0
        self.overrun = False
        self.thread = threading.Thread(
            target=self.run, name="audio-capture", daemon=True
        )

    def put(self, data):
        if data is not None:
            self.frame_count += 1
        if self.frames.full():
            try:
                self.frames.get_nowait()
                self.dropped += 1
                if not self.overrun:
                    self.drop_segments += 1
                self.overrun = True
            except queue.Empty:
                pass
        else:
            self.overrun = False
        self.frames.put_nowait((CLOCK(), data))

    def file(self):
        with wave.open(str(self.wav), "rb") as source:
            if source.getsampwidth() != 2:
                raise ValueError("WAV input requires signed 16-bit PCM")
            rate = source.getframerate()
            converter = Converter(rate, source.getnchannels(), self.s.suppress)
            due = CLOCK()
            self.file_origin = due
            while not self.stop.is_set():
                data = source.readframes(max(1, rate // 50))
                for frame in converter.feed(data, last=not data):
                    self.put(frame)
                    due += 0.02
                    self.stop.wait(max(0, due - CLOCK()))
                if not data:
                    break
            for _ in range(35):
                if self.stop.wait(0.02):
                    break
                self.put(bytes(SAMPLES * 2))

    def device(self):
        with pa.PyAudio() as audio, ExitStack() as stack:
            devices = {
                device_key(d): d
                for d in audio.get_device_info_generator()
                if d["maxInputChannels"] > 0
            }
            selected = [
                devices[self.s.device]
                if self.s.device
                else audio.get_default_input_device_info()
            ]
            if self.s.secondary and self.s.secondary != device_key(selected[0]):
                selected.append(devices[self.s.secondary])
            streams = []
            for d in selected:
                rate = int(d["defaultSampleRate"])
                channels = min(2, d["maxInputChannels"])
                block = max(1, rate // 50)
                stream = audio.open(
                    format=pa.paInt16,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=d["index"],
                    frames_per_buffer=block,
                )
                stack.callback(stream.close)
                streams.append(
                    (stream, block, Converter(rate, channels, self.s.suppress))
                )
            self.status("capture_ready")
            pending = [deque(maxlen=8) for _ in streams]
            while not self.stop.is_set():
                for i, (stream, block, conv) in enumerate(streams):
                    pending[i].extend(
                        conv.feed(stream.read(block, exception_on_overflow=False))
                    )
                while all(pending):
                    frames = [p.popleft() for p in pending]
                    if len(frames) == 2:
                        # Select the louder source per frame; correlated loopback is never added twice.
                        frames.sort(
                            key=lambda b: np.abs(
                                np.frombuffer(b, "<i2").astype(np.int32)
                            ).mean(),
                            reverse=True,
                        )
                    self.put(frames[0])

    def run(self):
        try:
            if self.wav:
                self.file()
            else:
                backoff = 0.4
                while not self.stop.is_set():
                    try:
                        self.device()
                    except (OSError, ValueError, KeyError) as exc:
                        self.status(f"Audio • {exc}")
                        self.stop.wait(backoff)
                        backoff = min(backoff * 2, 5)
        except Exception as exc:
            self.status(f"Audio • {exc}")
        finally:
            self.put(None)

    async def read(self):
        while True:
            try:
                return self.frames.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.005)


@dataclass
class Speech:
    serial: int
    capture: float
    last_voice: float
    endpoint: float = 0.0


class Endpoint:
    def __init__(self, settings):
        self.s = settings
        self.detector = webrtcvad.Vad(settings.vad)
        self.lead = deque(maxlen=8)
        self.active = None
        self.counter = self.quiet = self.length = 0
        self.noise_floor = 0.0
        self.pauses = deque(maxlen=12)

    def feed(self, stamp, frame):
        values = np.frombuffer(frame, "<i2").astype(np.float32)
        rms = math.sqrt(np.mean(values * values))
        detected = self.detector.is_speech(frame, RATE)
        if not detected and not self.active:
            self.noise_floor = self.noise_floor * 0.97 + min(rms, 500) * 0.03
        voice = detected and rms >= max(
            self.s.sensitivity, min(self.s.sensitivity * 2, self.noise_floor * 1.35)
        )
        if not self.active:
            self.lead.append((stamp, frame))
            if not voice:
                return rms, None, [], False
            self.counter += 1
            self.active = Speech(self.counter, self.lead[0][0], stamp)
            chunk = [b for _, b in self.lead]
            self.lead.clear()
            self.quiet = self.length = 0
        else:
            chunk = [frame]
        self.length += len(chunk)
        if voice and self.quiet >= 60:
            self.pauses.append(self.quiet)
        self.quiet = 0 if voice else self.quiet + FRAME_MS
        if voice:
            self.active.last_voice = stamp
        turn = self.active
        endpoint = self.s.endpoint
        if self.pauses:
            endpoint = max(endpoint, min(endpoint + 180, max(self.pauses) + 80))
        end = self.quiet >= endpoint or self.length >= 1250
        if end:
            turn.endpoint = stamp
            self.active = None
        return rms, turn, chunk, end
