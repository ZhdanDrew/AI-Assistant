"""Wall-clock continuous-session test through the WAV, ASR, SQLite and Qt paths."""

import argparse
import json
import os
import tempfile
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import psutil
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

from app.config import Settings
from app.language import norm
from app.ui import Window


def make_audio(path, seconds, examples):
    folder = Path(__file__).parent / "human"
    slots = []
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))

        def add(start):
            example = examples[len(slots) % len(examples)]
            with wave.open(str(folder / example["file"]), "rb") as audio:
                assert audio.getparams()[:3] == (1, 2, 16000)
                raw = audio.readframes(audio.getnframes())
            out.writeframes(bytes(2 * (round(16000 * start) - out.getnframes())))
            out.writeframes(raw)
            slots.append((start, example))

        for i, start in enumerate(range(3, seconds - 10, 30)):
            add(start)
            if i % 10 == 0 and start + 25 < seconds:
                add(out.getnframes() / 16000 + 0.8)
        out.writeframes(bytes(2 * (16000 * seconds - out.getnframes())))
    return slots


def run(seconds, output, temp):
    os.environ["INSTANT_INTERVIEW_HOME"] = str(temp)
    if os.name == "nt" and os.getenv("QT_QPA_PLATFORM") == "offscreen":
        os.environ.setdefault(
            "QT_QPA_FONTDIR", str(Path(os.environ["WINDIR"]) / "Fonts")
        )
    examples = json.loads(
        (Path(__file__).parent / "human/questions.json").read_text("utf-8")
    )
    wav = temp / "continuous.wav"
    slots = make_audio(wav, seconds, examples)
    app = QApplication.instance() or QApplication([])
    if not QFontDatabase.families():
        raise RuntimeError("The Qt platform requires fonts for the rendering benchmark")
    w = Window(
        Settings(
            performance="balanced",
            local_model="small",
            accelerator="auto",
            cloud_audio=False,
            cloud_text=False,
            answer_language="en",
        )
    )
    for item in examples:
        w.kb.save_qa(
            item["reference"],
            "We usually do not feel the Earth rotating because we move with it.",
        )
    w.show()
    w.overlay.show()
    process = psutil.Process()
    answers = {}
    capture = []
    origins = []
    listening = []
    problems = []
    paints = {}

    def event(kind, value):
        if kind == "question":
            # A corrected speculative response replaces the same spoken question.
            prior = next(
                (gen for gen, record in answers.items() if record["key"] == value[4]),
                None,
            )
            if prior is not None:
                answers.pop(prior)
            answers[value[0]] = {"text": value[1], "speech": value[3], "key": value[4]}
        elif kind == "retract":
            answers.pop(value[0], None)
        elif kind == "delta" and value[0] in answers:
            answers[value[0]].setdefault("first_text", time.perf_counter())
        elif kind == "file_origin":
            origins.append(value)
        elif kind == "capture_stats":
            capture.append(value)
        elif kind == "listening":
            listening.append(value)
        elif kind in ("unavailable", "status"):
            problems.append(str(value))

    w.bus.event.connect(event)
    w.overlay.chat.delegate.painted.connect(
        lambda gen, stamp: paints.setdefault(gen, stamp)
    )
    w.chat.delegate.painted.connect(lambda gen, stamp: paints.setdefault(gen, stamp))
    started = time.perf_counter()
    memory = []
    ticks = []
    errors = []
    future = w.engine.request(w.engine.listen(wav))

    def sample():
        elapsed = time.perf_counter() - started
        ticks.append(elapsed)
        memory.append(process.memory_info().rss / 2**20)
        n = len(ticks)
        if n % 20 == 5:
            w.overlay.resize(490 + (n % 3) * 40, 200 + (n % 4) * 25)
        elif n % 20 == 10:
            w.overlay.chat.list.verticalScrollBar().setValue(0)
        elif n % 20 == 15:
            w.overlay.chat.bottom()
        if n % 60 == 0:
            print(
                f"{elapsed:.0f}s: {len(answers)} questions; RSS {memory[-1]:.1f} MiB",
                flush=True,
            )
        if future.done():
            if future.exception():
                errors.append(str(future.exception()))
            app.quit()
        elif elapsed > seconds + 60:
            errors.append("session did not finish")
            app.quit()

    timer = QTimer()
    timer.timeout.connect(sample)
    timer.start(1000)
    app.exec()
    elapsed = time.perf_counter() - started
    origin = origins[0] if origins else started
    missed = []
    matched = set()
    for start, item in slots:
        candidates = [
            (SequenceMatcher(None, norm(a["text"]), norm(item["reference"])).ratio(), k)
            for k, a in answers.items()
            if start - 0.5 <= a["speech"] - origin < start + 16 and k not in matched
        ]
        if candidates and max(candidates)[0] >= 0.65:
            matched.add(max(candidates)[1])
        else:
            missed.append(start)

    def percentiles(values):
        return (
            [round(float(v), 1) for v in np.percentile(values, [50, 95, 99])]
            if values
            else []
        )

    result = {
        "audio_seconds": seconds,
        "elapsed_seconds": round(elapsed, 2),
        "expected": len(slots),
        "submitted": len(answers),
        "matched": len(matched),
        "missed_at_seconds": missed,
        "extra_entries": len(answers) - len(matched),
        "unmatched_or_unanswered": [
            {
                "speech_end_seconds": round(record["speech"] - origin, 2),
                "transcript": record["text"],
                "answered": "first_text" in record,
            }
            for key, record in answers.items()
            if key not in matched or "first_text" not in record
        ],
        "answers": sum("first_text" in a for a in answers.values()),
        "rendered_answers": len(set(answers).intersection(paints)),
        "speech_to_text_ms_p50_p95_p99": percentiles(
            [
                (a["first_text"] - a["speech"]) * 1000
                for a in answers.values()
                if "first_text" in a
            ]
        ),
        "speech_to_paint_ms_p50_p95_p99": percentiles(
            [
                (p - answers[k]["speech"]) * 1000
                for k, p in paints.items()
                if k in answers
            ]
        ),
        "capture_frames_dropped_frames_dropped_segments": capture,
        "rss_mib_first_warm_peak_last": [
            round(v, 1)
            for v in (
                memory[0],
                memory[min(59, len(memory) - 1)],
                max(memory),
                memory[-1],
            )
        ],
        "max_gui_heartbeat_gap_s": round(max(np.diff([0, *ticks])), 3),
        "listening_transitions": listening,
        "device": getattr(w.engine.local, "device", None),
        "qt_platform": app.platformName(),
        "errors": errors,
        "status_messages": sorted(set(problems)),
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(result), flush=True)
    w.close()
    return (
        not errors
        and bool(slots)
        and bool(capture)
        and all(
            frames > 0 and dropped == segments == 0
            for frames, dropped, segments in capture
        )
        and len(answers) == len(matched) == len(slots)
        and all("first_text" in a for a in answers.values())
        and result["rendered_answers"] == len(answers)
        and elapsed >= seconds
        and listening == [True, False]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        ok = run(args.seconds, args.output, Path(folder))
    raise SystemExit(0 if ok else 1)
