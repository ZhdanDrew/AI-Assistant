"""Complete the onedir Windows distribution with installed offline assets and license files."""

import importlib.metadata as metadata
import shutil
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "Instant Interview AI"


def main():
    if not (OUT / "Instant Interview AI.exe").is_file():
        raise FileNotFoundError("Build the executable with PyInstaller first")
    for model in ("base", "tiny", "small", "multilingual-e5-small", "tessdata"):
        origin = ROOT / "models" / model
        if origin.is_dir():
            shutil.copytree(
                origin,
                OUT / "models" / model,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(".cache"),
            )
    cuda = OUT / "accelerators" / "cuda12"
    vendor = Path(sysconfig.get_path("purelib")) / "nvidia"
    for dll in (
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "nvrtc64_120_0.dll",
        "nvrtc-builtins64_129.dll",
    ):
        origin = next(vendor.glob("*/bin/" + dll), None)
        if origin:
            cuda.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, cuda / dll)
    legal = OUT / "licenses"
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name.lower() in (
            "espeakng-loader",
            "ruff",
            "pyinstaller",
            "pyinstaller-hooks-contrib",
        ):
            continue
        for file in dist.files or []:
            if any(
                part == "licenses" for part in file.parts
            ) or file.name.upper().startswith(("COPYING", "LICENSE", "NOTICE")):
                source = Path(dist.locate_file(file))
                if source.is_file() and ".." not in file.parts:
                    dest = legal / name / Path(*file.parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, dest)
    for file in ("README.md", "PROJECT_STATUS.md", "THIRD_PARTY.md"):
        if (ROOT / file).is_file():
            shutil.copy2(ROOT / file, OUT / file)


if __name__ == "__main__":
    main()
