"""Evaluate language ID and word error on six human-read FLEURS test utterances."""

import argparse
import csv
import io
import json
import tarfile
import wave
from pathlib import Path
from urllib.request import Request, urlopen


from app.language import norm
from .run import edits

FOLDER = Path(__file__).parent / "human"


def download(questions=False):
    import av

    FOLDER.mkdir(exist_ok=True)
    items = []
    for subset in ("en_us", "ru_ru", "uk_ua"):
        base = (
            f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{subset}/"
        )
        with urlopen(base + "test.tsv", timeout=45) as response:
            rows = {
                r[1]: r
                for r in csv.reader(
                    io.StringIO(response.read().decode()),
                    delimiter="\t",
                    quoting=csv.QUOTE_NONE,
                )
                if len(r) >= 6
            }
        count = 0
        request = Request(
            base + "audio/test.tar.gz",
            headers={} if questions else {"Range": "bytes=0-16777215"},
        )
        with (
            urlopen(request, timeout=90) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                row = rows.get(Path(member.name).name)
                if not row or not member.isfile() or member.size > 3000000:
                    continue
                if questions and not row[2].rstrip().endswith("?"):
                    continue
                with av.open(io.BytesIO(archive.extractfile(member).read())) as source:
                    resampler = av.AudioResampler(
                        format="s16", layout="mono", rate=16000
                    )
                    raw = b"".join(
                        f.to_ndarray().tobytes()
                        for fr in source.decode(audio=0)
                        for f in resampler.resample(fr)
                    )
                    raw += b"".join(
                        f.to_ndarray().tobytes() for f in resampler.resample(None)
                    )
                if not 3 * 32000 <= len(raw) <= 14 * 32000:
                    continue
                filename = f"{subset}-{'question' if questions else ''}{count + 1}.wav"
                with wave.open(str(FOLDER / filename), "wb") as output:
                    output.setparams((1, 2, 16000, 0, "NONE", ""))
                    output.writeframes(raw)
                items.append(
                    dict(
                        file=filename,
                        language=subset[:2],
                        reference=row[2],
                        original=row[1],
                        id=row[0],
                        split="test",
                        config=subset,
                    )
                )
                count += 1
                if count == (1 if questions else 2):
                    break
        if count != (1 if questions else 2):
            raise RuntimeError("Incomplete audio subset: " + subset)
    (FOLDER / ("questions.json" if questions else "manifest.json")).write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def evaluate(size):
    from time import perf_counter
    from app.speech import LocalSpeech

    stt = LocalSpeech()
    items = json.loads((FOLDER / "manifest.json").read_text("utf-8"))
    for r in items:
        with wave.open(str(FOLDER / r["file"]), "rb") as f:
            raw = f.readframes(f.getnframes())
        start = perf_counter()
        r["transcript"], r["detected"] = stt.decode(raw, size, "cpu", "auto")
        r["decode_ms"] = round(1000 * (perf_counter() - start), 1)
        ref = norm(r["reference"]).split()
        r["errors"] = edits(ref, norm(r["transcript"]).split())
        r["words"] = len(ref)
    stt.executor.shutdown()
    (FOLDER / (size + "-results.json")).write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "utterances",
        len(items),
        "word errors",
        sum(i["errors"] for i in items),
        "words",
        sum(i["words"] for i in items),
        "correct language",
        sum(i["language"] == i["detected"] for i in items),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--questions", action="store_true")
    parser.add_argument("--size", default="base")
    args = parser.parse_args()
    if args.questions:
        download(True)
    elif args.download:
        download()
    if not args.questions:
        evaluate(args.size)
