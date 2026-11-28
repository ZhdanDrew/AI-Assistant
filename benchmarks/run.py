"""Actual desktop pipeline benchmark. All test materials and history stay in a temporary directory."""

import argparse
import json
import os
import tempfile
import time
import wave
from pathlib import Path
from collections import Counter

import numpy as np

from .fixtures import CASES

ROOT = Path(__file__).resolve().parent


def percentiles(values):
    return (
        [round(float(x), 3) for x in np.percentile(values, [50, 95, 99])]
        if values
        else []
    )


def edits(reference, hypothesis):
    prev = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        cur = [i]
        for j, other in enumerate(hypothesis, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (word != other)))
        prev = cur
    return prev[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="base", choices=["tiny", "base", "small"])
    parser.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--cloud-stt", choices=["gpt-live-transcribe", "gpt-transcribe"]
    )
    parser.add_argument(
        "--cloud-answers",
        action="store_true",
        help="Send benchmark questions to the three paid generation profiles",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    args = parser.parse_args()
    from PySide6.QtWidgets import QApplication
    from app.config import Settings, api_key
    from app.hardware import hardware
    from app.ui import Window
    from app.language import parse, norm

    if args.cloud_stt or args.cloud_answers:
        if not api_key():
            parser.error(
                "Set OPENAI_API_KEY or save a key in the app before running paid benchmarks."
            )
        os.environ["OPENAI_API_KEY"] = api_key()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        os.environ["INSTANT_INTERVIEW_HOME"] = temp
        app = QApplication.instance() or QApplication([])
        s = Settings(
            ui="en",
            local_model=args.size,
            accelerator=args.device,
            retention=0,
            cloud_audio=bool(args.cloud_stt),
        )
        if args.cloud_stt:
            s.stt = args.cloud_stt
        w = Window(s)
        w.show()
        w.overlay.show()

        def pump(seconds):
            end = time.perf_counter() + seconds
            while time.perf_counter() < end:
                app.processEvents()
                time.sleep(0.003)

        def wait(f, timeout):
            end = time.perf_counter() + timeout
            while not f.done() and time.perf_counter() < end:
                pump(0.008)
            if not f.done():
                f.cancel()
                raise TimeoutError("benchmark turn timed out")
            return f.result()

        start = time.perf_counter()
        wait(
            w.engine.request(
                w.engine.local.run(w.engine.local.load, args.size, args.device)
            ),
            60,
        )
        warm = time.perf_counter() - start
        rows = [
            json.loads(l)
            for l in (ROOT / "questions.jsonl").read_text("utf-8").splitlines()
        ]
        timings = []
        correct = detected = translated = hits = 0
        for r in rows:
            start = time.perf_counter()
            intent = parse(r["question"], s)
            answer = w.kb.instant(r["question"], intent)
            timings.append((time.perf_counter() - start) * 1000)
            correct += intent.target == r["target"]
            detected += intent.question
            hits += bool(answer)
            if (
                "translation" in r
                and answer
                and norm(answer[0]) == norm(r["translation"])
            ):
                translated += 1
        marker = (
            "The pilot ladder provides access between the pilot boat and the vessel."
        )
        start = time.perf_counter()
        w.kb.index("Pilot transfer", "test:pilot", "Bridge", [("p. 1", marker)])
        indexing = time.perf_counter() - start
        semantic = []
        for q in (
            "Как лоцман поднимается на борт?",
            "Як лоцман потрапляє з катера на судно?",
            "How does the pilot board?",
        ) * 5:
            start = time.perf_counter()
            found = w.kb.search(q)
            semantic.append((time.perf_counter() - start) * 1000)
            if not found:
                raise ValueError("Missing pilot transfer passage")
        w.kb.change("UPDATE docs SET enabled=0 WHERE origin='test:pilot'")
        clocks = []
        w.bus.event.connect(
            lambda k, v: clocks.append(v) if k == "file_origin" else None
        )
        ends = json.loads((ROOT / "audio" / "speech_ends.json").read_text("utf-8"))
        audio = []
        clips = [
            (
                name,
                voice,
                ref,
                speed,
                noise,
                ROOT / "audio" / (name + ".wav"),
                ends[name],
                "synthetic",
            )
            for name, voice, ref, speed, noise in CASES
        ]
        natural = ROOT / "human" / "questions.json"
        if natural.exists():
            # This test split has the same tag question about Earth's rotation in all three languages.
            for r in json.loads(natural.read_text("utf-8")):
                if r["id"] != "1770":
                    continue
                w.kb.save_qa(
                    r["reference"],
                    "We usually do not feel the Earth rotating because we move with it.",
                )
                path = natural.parent / r["file"]
                with wave.open(str(path)) as f:
                    signal = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(
                        np.float32
                    )
                    rate = f.getframerate()
                block = rate // 50
                rms = np.sqrt(
                    (
                        signal[: len(signal) // block * block].reshape(-1, block) ** 2
                    ).mean(axis=1)
                )
                floor = float(np.percentile(rms, 10))
                last = (
                    np.flatnonzero(rms > max(3.0, 3 * floor, rms.max() * 0.015))[-1] + 1
                ) / 50
                clips.append(
                    (
                        r["file"],
                        r["language"],
                        r["reference"],
                        None,
                        None,
                        path,
                        last,
                        "human",
                    )
                )
        for name, voice, reference, speed, noise, path, end_time, category in clips:
            w.engine.call(w.engine.clear)
            pump(0.05)
            clocks.clear()
            marker = w.current_gen
            f = w.engine.request(w.engine.listen(path))
            wait(f, 90)
            pump(0.2)
            traces = [t for t in w.engine.traces if t["id"] > marker]
            trace = next(
                (
                    t
                    for t in reversed(traces)
                    if t["id"] == getattr(w, "answer_gen", None)
                ),
                {},
            )
            expected = w.kb.instant(reference, parse(reference, s))
            item = {
                "id": name,
                "type": category,
                "reference": reference,
                "transcript": w.question or w.partial,
                "answer": w.answer,
                "correct_answer": bool(expected and expected[0] == w.answer),
                "detected_language": w.detected,
                "voice": voice,
                "speed_wpm": speed,
                "noise_sd": noise,
                "words": len(norm(reference).split()),
            }
            item["word_errors"] = edits(
                norm(reference).split(), norm(item["transcript"]).split()
            )
            if "first_paint" in trace and clocks:
                item["reference_end_to_paint_ms"] = round(
                    1000 * (trace["first_paint"] - clocks[-1] - end_time), 2
                )
            if "first_paint" in trace and "last_speech" in trace:
                item["vad_end_to_paint_ms"] = round(
                    1000 * (trace["first_paint"] - trace["last_speech"]), 2
                )
            audio.append(item)
            print(name, item["transcript"], item["correct_answer"], flush=True)
        results = {
            "hardware": hardware(),
            "qt_platform": app.platformName(),
            "stt": args.cloud_stt or args.size,
            "accelerator": w.engine.local.device,
            "preload_seconds": round(warm, 2),
            "dataset_groups": dict(Counter(r["group"] for r in rows)),
            "text": {
                "n": len(rows),
                "question_detected": detected,
                "target_correct": correct,
                "translation_correct_of_20": translated,
                "local_hits": hits,
                "parse_and_lookup_ms": percentiles(timings),
            },
            "semantic": {
                "index_seconds": round(indexing, 3),
                "query_ms": percentiles(semantic),
                "queries": len(semantic),
            },
            "audio": audio,
            "accurate_answer_paint_ms": percentiles(
                [
                    r["reference_end_to_paint_ms"]
                    for r in audio
                    if r["correct_answer"] and "reference_end_to_paint_ms" in r
                ]
            ),
            "word_error_rate": round(
                sum(r["word_errors"] for r in audio) / sum(r["words"] for r in audio), 3
            ),
        }
        if args.cloud_answers:
            from app.billing import RATES

            model_timings = {}
            for model in RATES:
                s.model = s.fallback = model
                records = []
                for question in [
                    "Define freeboard.",
                    "Что такое оценка риска?",
                    "Що таке лівий борт?",
                ]:
                    marks = {}
                    start = time.perf_counter()
                    wait(
                        w.engine.request(
                            w.engine.cloud.generate(
                                s,
                                api_key(),
                                question,
                                parse(question, s),
                                [],
                                [],
                                lambda _: None,
                                lambda k: marks.setdefault(k, time.perf_counter()),
                            )
                        ),
                        90,
                    )
                    records.append(1000 * (marks["first_token"] - start))
                model_timings[model] = percentiles(records)
            results["model_ttft_ms"] = model_timings
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        w.close()
        app.processEvents()


if __name__ == "__main__":
    main()
