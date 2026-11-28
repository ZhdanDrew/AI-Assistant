"""Persistent transcription, local partial decoding, and bounded turn recovery."""

import asyncio
import base64
import functools
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import numpy as np
import soxr
from websockets.asyncio.client import connect

from .audio import Capture, CLOCK, Endpoint
from .billing import AUDIO, Limit
from .language import parse
from .models import locate, speech_size
from .language import LANGS


def whisper_class():
    from faster_whisper import WhisperModel

    class PracticeWhisper(WhisperModel):
        def detect_language(self, *args, **kwargs):
            _, _, probabilities = super().detect_language(*args, **kwargs)
            language, probability = max(
                (p for p in probabilities if p[0] in self.recognition_languages),
                key=lambda p: p[1],
            )
            return language, probability, probabilities

    return PracticeWhisper


class LocalSpeech:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
        self.model = self.signature = None

    def load(self, size, device):
        if self.model is not None and self.signature == (size, device):
            return
        import ctranslate2
        from .hardware import cuda_runtime

        WhisperModel = whisper_class()
        path = locate(size)
        if not path:
            raise RuntimeError("missing_model")
        use_gpu = (
            device != "cpu" and ctranslate2.get_cuda_device_count() and cuda_runtime()
        )
        self.device = "cuda" if use_gpu else "cpu"
        try:
            self.model = WhisperModel(
                str(path),
                device=self.device,
                compute_type="float16" if use_gpu else "int8",
                cpu_threads=min(6, os.cpu_count() or 2),
                local_files_only=True,
            )
        except RuntimeError:
            self.model = WhisperModel(
                str(path),
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                local_files_only=True,
            )
            self.device = "cpu"
        self.signature = (size, device)

    def decode(self, raw, size, device, lang):
        self.load(size, device)
        allowed = LANGS if lang == "auto" else tuple(lang.split("+"))
        self.model.recognition_languages = allowed
        audio = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        try:
            segments, info = self.model.transcribe(
                audio,
                language=allowed[0] if len(allowed) == 1 else None,
                beam_size=3,
                temperature=0,
                condition_on_previous_text=False,
                vad_filter=False,
                task="transcribe",
            )
            return " ".join(
                s.text.strip() for s in segments if s.no_speech_prob < 0.8
            ).strip(), info.language
        except RuntimeError:
            if self.device == "cpu":
                raise
            self.load(size, "cpu")
            self.signature = (size, device)
            return self.decode(raw, size, device, lang)

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, functools.partial(fn, *args)
        )


def session_config(s):
    cfg = dict(
        model=s.stt,
        languages=list(LANGS)
        if s.input_language == "auto"
        else s.input_language.split("+"),
    )
    keywords = [word.strip() for word in s.speech_keywords.split(",") if word.strip()]
    if keywords:
        cfg["keywords"] = keywords
    if s.stt == "gpt-live-transcribe":
        cfg["delay"] = "minimal" if s.performance == "speed" else "low"
    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": cfg,
                    "turn_detection": None,
                }
            },
        },
    }


class Realtime:
    def __init__(self, s, key, ledger, transcript, failure):
        self.s, self.key, self.ledger = s, key, ledger
        self.transcript, self.failure = transcript, failure
        self.ws = self.reader = None
        self.active = None
        self.awaiting, self.items, self.partials = deque(), {}, {}
        self.duration = 0
        self.ticket = None

    async def open(self):
        self.ws = await connect(
            "wss://api.openai.com/v1/realtime?intent=transcription",
            additional_headers={"Authorization": "Bearer " + self.key},
            open_timeout=min(8, self.s.timeout),
            max_queue=64,
            proxy=None,
        )
        try:
            await self.send(session_config(self.s))
            async with asyncio.timeout(8):
                while True:
                    event = json.loads(await self.ws.recv())
                    if event["type"] == "session.updated":
                        break
                    if event["type"] == "error":
                        raise RuntimeError("transcription_configuration")
            self.reader = asyncio.create_task(self.receive())
        except BaseException:
            await self.ws.close()
            raise

    async def send(self, event):
        await self.ws.send(json.dumps(event))

    async def append(self, turn, raw, ended):
        rate = AUDIO[self.s.stt]
        if self.active is None:
            self.ticket = self.ledger.reserve(
                self.s, "transcription", self.s.stt, 26 * rate / 60
            )
            self.active, self.duration = turn, 0
            self.converter = soxr.ResampleStream(
                16000, 24000, 1, dtype="float32", quality="LQ"
            )
        converted = self.converter.resample_chunk(
            np.frombuffer(raw, "<i2").astype(np.float32), last=ended
        )
        pcm = converted.clip(-32768, 32767).astype("<i2").tobytes()
        if pcm:
            self.duration += len(pcm) / 48000
            await self.send(
                dict(
                    type="input_audio_buffer.append",
                    audio=base64.b64encode(pcm).decode(),
                )
            )
        if ended:
            self.awaiting.append(turn)
            await self.send(dict(type="input_audio_buffer.commit"))
            self.settle()
            self.active = None

    def settle(self):
        if self.ticket is not None:
            self.ledger.settle(
                self.ticket,
                self.duration * AUDIO[self.s.stt] / 60,
                seconds=self.duration,
            )
            self.ticket = None

    async def receive(self):
        early_finals = {}
        closed = deque(maxlen=128)
        acknowledged = set()
        try:
            async for raw in self.ws:
                e = json.loads(raw)
                kind, item = e["type"], e.get("item_id")
                if item and item in closed:
                    continue
                if kind == "input_audio_buffer.committed" and self.awaiting:
                    already_streaming = item in self.items
                    self.items[item] = self.awaiting.popleft()
                    acknowledged.add(item)
                    if item in self.partials and not already_streaming:
                        self.transcript(
                            self.items[item], self.partials[item], False, ""
                        )
                    if item in early_finals:
                        e = early_finals.pop(item)
                        kind = e["type"]
                turn = self.items.get(item)
                if kind.endswith("transcription.delta") and item:
                    if turn is None and self.active and not self.awaiting:
                        turn = self.items[item] = self.active
                    self.partials[item] = self.partials.get(item, "") + e.get(
                        "delta", ""
                    )
                    if turn:
                        self.transcript(turn, self.partials[item], False, "")
                elif kind.endswith("transcription.completed") and item in acknowledged:
                    codes = e.get("languages") or [{}]
                    self.transcript(
                        self.items.pop(item),
                        e["transcript"],
                        True,
                        codes[0].get("code", ""),
                    )
                    self.partials.pop(item, None)
                    closed.append(item)
                    acknowledged.remove(item)
                elif kind.endswith("transcription.completed") and item:
                    early_finals[item] = e
                elif kind in (
                    "error",
                    "conversation.item.input_audio_transcription.failed",
                ):
                    raise RuntimeError("transcription_failed")
                if len(self.partials) + len(early_finals) > 128:
                    raise RuntimeError("transcription_failed")
        finally:
            self.failure()

    async def close(self):
        self.settle()
        if self.reader:
            self.reader.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await self.reader
        if self.ws:
            await self.ws.close()


class Listener:
    def __init__(self, s, key, ledger, local, events):
        self.s, self.key, self.ledger, self.local, self.events = (
            s,
            key,
            ledger,
            local,
            events,
        )
        self.size = speech_size(s.local_model, s.performance, s.accelerator)
        self.buffers, self.jobs = {}, set()
        self.cloud = self.connecting = self.partial_job = None
        self.sender = self.outgoing = None
        self.committed_at = {}
        self.backlog = deque()
        self.decoding = set()
        self.can_decode = bool(locate(self.size))
        self.budget_blocked = False
        self.broken = False
        self.retry_at = 0
        self.latest = 0
        self.delay = 1.0
        self.finished = deque(maxlen=256)
        self.previous_audio = None
        self.previous_closed = False
        self.last_preview_time = 0.0

    def job(self, coro):
        job = asyncio.create_task(coro)
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)
        return job

    def transcript(self, turn, text, final, lang):
        if final:
            self.buffers.pop(turn.serial, None)
            self.committed_at.pop(turn.serial, None)
            if self.previous_audio and self.previous_audio[0].serial == turn.serial:
                self.previous_closed = bool(text and parse(text, self.s).question)
        if (not final and turn.serial < self.latest) or turn.serial in self.finished:
            return
        if final:
            self.finished.append(turn.serial)
        if text.strip() or final:
            self.events("final" if final else "partial", (turn, text.strip(), lang))

    async def offline(self, turn, raw, final):
        try:
            text, lang = await self.local.run(
                self.local.decode,
                raw,
                self.size,
                self.s.accelerator,
                self.s.input_language,
            )
            self.transcript(turn, text, final, lang)
        except Exception as exc:
            self.events("status", str(exc) or type(exc).__name__)
            if final:
                self.buffers.pop(turn.serial, None)
                self.transcript(turn, "", True, "")

    def disconnected(self):
        self.broken = True

    def recover(self, turn, raw):
        if turn.serial in self.finished or turn.serial in self.decoding:
            return
        if self.can_decode:
            if len(self.decoding) >= 24:
                self.events("status", "speech_buffer_full")
                self.transcript(turn, "", True, "")
                return
            self.decoding.add(turn.serial)
            job = self.job(self.offline(turn, raw, True))
            job.add_done_callback(lambda _: self.decoding.discard(turn.serial))
        elif not self.budget_blocked and self.key and self.s.cloud_audio:
            if self.cloud and not self.broken and not self.outgoing.full():
                self.buffers[turn.serial] = (turn, bytearray(raw))
                self.outgoing.put_nowait((turn, raw, True))
            else:
                if len(self.backlog) >= 16:
                    evicted, _ = self.backlog.popleft()
                    self.events("status", "speech_buffer_full")
                    self.transcript(evicted, "", True, "")
                self.backlog.append((turn, raw))
        else:
            self.events("status", "missing_model")
            self.transcript(turn, "", True, "")

    async def send_audio(self, link, outgoing):
        try:
            while True:
                turn, raw, ended = await outgoing.get()
                if ended:
                    self.committed_at[turn.serial] = CLOCK()
                async with asyncio.timeout(min(4, self.s.timeout)):
                    await link.append(turn, raw, ended)
        except Limit:
            self.budget_blocked = True
            self.events("status", "budget_limit")
        except Exception as exc:
            self.events("status", f"Offline • {type(exc).__name__}")
        finally:
            if self.cloud is link:
                self.broken = True

    async def connect(self):
        def failed():
            if self.cloud is link:
                self.disconnected()

        link = Realtime(self.s, self.key, self.ledger, self.transcript, failed)
        try:
            await link.open()
            self.cloud, self.broken, self.delay = link, False, 1.0
            self.outgoing = asyncio.Queue(maxsize=150)
            self.sender = asyncio.create_task(self.send_audio(link, self.outgoing))
            while self.backlog:
                turn, raw = self.backlog.popleft()
                self.buffers[turn.serial] = (turn, bytearray(raw))
                self.outgoing.put_nowait((turn, raw, True))
            self.events("status", "cloud_ready")
        except Exception as exc:
            self.events("status", f"Offline • {type(exc).__name__}")
            self.retry_at = CLOCK() + self.delay
            self.delay = min(self.delay * 2, 30.0)

    async def run(self, wav=None):
        seg = Endpoint(self.s)
        cap = Capture(self.s, lambda msg: self.events("status", msg), wav)
        cloud_allowed = (
            self.s.cloud_audio and self.s.performance != "offline" and self.key
        )
        warm = None
        if self.can_decode:
            warm = self.job(
                self.local.run(self.local.load, self.size, self.s.accelerator)
            )
            warm.add_done_callback(
                lambda f: f.exception() if not f.cancelled() else None
            )
        if not cloud_allowed and not warm:
            raise RuntimeError("missing_model")
        if cloud_allowed:
            self.connecting = self.job(self.connect())
        cap.thread.start()
        using_cloud = False
        last_meter = 0.0
        try:
            while True:
                stamp, frame = await cap.read()
                if frame is None:
                    if wav and hasattr(cap, "file_origin"):
                        self.events("file_origin", cap.file_origin)
                    break
                if self.cloud and any(
                    CLOCK() - t > self.s.timeout for t in self.committed_at.values()
                ):
                    self.broken = True
                if self.broken and self.cloud:
                    link = self.cloud
                    self.cloud, self.broken, using_cloud = None, False, False
                    self.sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await self.sender
                    self.job(link.close())
                    self.committed_at.clear()
                    self.retry_at = CLOCK() + self.delay
                    self.events("status", "offline_recovery")
                    for t, b in list(self.buffers.values()):
                        if t.endpoint:
                            self.buffers.pop(t.serial, None)
                            self.recover(t, bytes(b))
                if (
                    cloud_allowed
                    and not self.budget_blocked
                    and not self.cloud
                    and (not self.connecting or self.connecting.done())
                    and CLOCK() >= self.retry_at
                ):
                    self.connecting = self.job(self.connect())
                rms, turn, chunks, ended = seg.feed(stamp, frame)
                if stamp - last_meter >= 0.08:
                    self.events("meter", (min(100, int(rms / 45)), cap.dropped))
                    last_meter = stamp
                if not turn:
                    continue
                if turn.serial > self.latest:
                    self.latest, using_cloud = turn.serial, bool(self.cloud)
                    prefix = bytearray()
                    if (
                        not using_cloud
                        and self.previous_audio
                        and self.previous_closed is False
                    ):
                        previous, recording = self.previous_audio
                        gap = turn.capture - previous.endpoint
                        if -0.2 <= gap <= 1.15 and len(recording) < 16 * 32000:
                            prefix.extend(recording)
                            prefix.extend(bytes(2 * int(max(0, gap) * 16000)))
                            turn.capture = previous.capture
                    self.events("speech", turn)
                    self.buffers[turn.serial] = (turn, prefix)
                buf = self.buffers[turn.serial][1]
                raw = b"".join(chunks)
                buf.extend(raw)
                if ended:
                    self.events("endpoint", turn)
                if using_cloud:
                    try:
                        self.outgoing.put_nowait((turn, raw, ended))
                    except asyncio.QueueFull:
                        self.broken, using_cloud = True, False
                if not using_cloud:
                    if ended:
                        self.buffers.pop(turn.serial, None)
                        self.previous_audio = (turn, bytes(buf))
                        self.previous_closed = None
                        self.recover(turn, bytes(buf))
                    elif (
                        self.s.performance != "economy"
                        and self.can_decode
                        and not self.decoding
                        and turn.last_voice == stamp
                        and len(buf) >= 19200
                        and stamp - self.last_preview_time >= 0.7
                        and (not self.partial_job or self.partial_job.done())
                    ):
                        self.last_preview_time = stamp
                        self.partial_job = self.job(
                            self.offline(turn, bytes(buf), False)
                        )
            if self.cloud and self.buffers:
                until = CLOCK() + self.s.timeout
                while self.buffers and not self.broken and CLOCK() < until:
                    await asyncio.sleep(0.05)
                for t, b in list(self.buffers.values()):
                    if t.endpoint:
                        if self.can_decode:
                            self.recover(t, bytes(b))
                        else:
                            self.events("status", "stream_interrupted")
            if self.backlog:
                self.events("status", "stream_interrupted")
            if self.jobs:
                await asyncio.gather(*list(self.jobs), return_exceptions=True)
        finally:
            cap.stop.set()
            for job in self.jobs.copy():
                job.cancel()
            if self.jobs:
                await asyncio.gather(*list(self.jobs), return_exceptions=True)
            if self.sender:
                self.sender.cancel()
                with suppress(asyncio.CancelledError):
                    await self.sender
            if self.cloud:
                await self.cloud.close()
            await asyncio.to_thread(cap.thread.join, 2)
            self.events(
                "capture_stats", (cap.frame_count, cap.dropped, cap.drop_segments)
            )
