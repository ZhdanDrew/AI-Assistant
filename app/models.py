import os
import sys
from pathlib import Path

from .config import home

EMBEDDINGS = ("multilingual-e5-small", "multilingual-e5-base")


def roots():
    # Portable weights can be kept beside the executable or source tree.
    portable = (
        Path(sys.executable).parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[1]
    )
    return [home() / "models", portable / "models"]


def locate(name):
    for root in roots():
        path = root / name
        marker = "onnx/model_quantized.onnx" if name in EMBEDDINGS else "model.bin"
        if (path / marker).is_file() and (path / "tokenizer.json").is_file():
            return path
    return None


def speech_size(selection="auto", performance="balanced", accelerator="auto"):
    if selection != "auto":
        return selection
    from .hardware import cuda_runtime
    import ctranslate2
    import psutil

    gpu = (
        accelerator != "cpu" and ctranslate2.get_cuda_device_count() and cuda_runtime()
    )
    if performance == "economy" or psutil.virtual_memory().available < 3 * 2**30:
        order = ("tiny", "base", "small")
    elif gpu and performance != "speed":
        order = ("small", "base", "tiny")
    else:
        order = ("base", "tiny", "small")
    return next((k for k in order if locate(k)), order[0])


def prepare(root, size="base", semantic=True):
    from huggingface_hub import snapshot_download

    root = Path(root)
    snapshot_download(
        "Systran/faster-whisper-" + size,
        local_dir=root / size,
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "vocabulary.*",
            "model.bin",
        ],
    )
    if semantic:
        prepare_encoder(root, EMBEDDINGS[0])
    prepare_ocr(root)


def prepare_encoder(root, name):
    from huggingface_hub import snapshot_download

    if name not in EMBEDDINGS:
        raise ValueError("Unknown embedding model")
    return Path(
        snapshot_download(
            "Xenova/" + name,
            local_dir=Path(root) / name,
            allow_patterns=["tokenizer.json", "onnx/model_quantized.onnx"],
        )
    )


def prepare_ocr(root):
    from urllib.request import urlopen
    from .config import atomic

    folder = Path(root) / "tessdata"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("eng.traineddata", "rus.traineddata", "ukr.traineddata", "LICENSE"):
        path = folder / name
        if not path.exists():
            with urlopen(
                "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/"
                + name,
                timeout=60,
            ) as stream:
                atomic(path, stream.read())


class Encoder:
    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(os.cpu_count() or 2, 4)
        self.model = ort.InferenceSession(
            str(path / "onnx/model_quantized.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def vectors(self, texts, query=False):
        import numpy as np

        items = self.tokenizer.encode_batch(
            [("query: " if query else "passage: ") + t for t in texts]
        )
        ids = np.asarray([i.ids for i in items], dtype=np.int64)
        mask = np.asarray([i.attention_mask for i in items], dtype=np.int64)
        inputs = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        }
        values = self.model.run(
            None, {i.name: inputs[i.name] for i in self.model.get_inputs()}
        )[0]
        pooled = (values * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        return (
            pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)
        ).astype("float32")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("models"))
    parser.add_argument("--size", choices=["tiny", "base", "small"], default="base")
    args = parser.parse_args()
    prepare(args.root, args.size)
