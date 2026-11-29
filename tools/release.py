"""Assemble and verify a distributable ZIP from the completed Windows build."""

from pathlib import Path
from shutil import copy2
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
APP = DIST / "Instant Interview AI"
SINGLE = (
    "main.py",
    "pyproject.toml",
    "requirements-win312.lock",
    "interview.spec",
    "setup.bat",
    "build.bat",
    "run.bat",
    ".env.example",
    ".gitignore",
    "README.md",
    "THIRD_PARTY.md",
    "PROJECT_STATUS.md",
)


def files(root):
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            yield path


def main():
    if not (APP / "Instant Interview AI.exe").is_file():
        raise RuntimeError("Build the Windows executable first")
    for name in ("README.md", "THIRD_PARTY.md", "PROJECT_STATUS.md"):
        copy2(ROOT / name, APP / name)
    for name in (
        "REPORT.md",
        "results.json",
        "questions.jsonl",
        "continuous-hour.json",
        "continuous-confirmation-retest.json",
    ):
        destination = APP / "benchmarks" / name
        destination.parent.mkdir(exist_ok=True)
        copy2(ROOT / "benchmarks" / name, destination)
    for name in ("base-results.json", "small-results.json"):
        destination = APP / "benchmarks" / "human" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(ROOT / "benchmarks" / "human" / name, destination)
    for name in ("en_fast.wav", "en_noise.wav"):
        dest = APP / "benchmarks" / "audio" / name
        dest.parent.mkdir(exist_ok=True)
        copy2(ROOT / "benchmarks" / "audio" / name, dest)
    archive = DIST / "Instant-Interview-AI-Windows-x64.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as z:
        for path in files(APP):
            z.write(path, path.relative_to(DIST))
        for name in SINGLE:
            z.write(ROOT / name, Path("source") / name)
        for name in ("app", "benchmarks", "tests", "tools"):
            for path in files(ROOT / name):
                z.write(path, Path("source") / path.relative_to(ROOT))
    with ZipFile(temporary) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError("Archive verification failed: " + bad)
        print(len(z.namelist()), "verified entries")
    temporary.replace(archive)
    print(archive.name, archive.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
