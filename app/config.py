from __future__ import annotations

import ctypes
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def home() -> Path:
    path = Path(
        os.getenv("INSTANT_INTERVIEW_HOME")
        or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Instant Interview AI"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic(path: Path, data: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


BINDINGS = dict(
    listen="F2",
    clear="F3",
    submit="F4",
    short="F5",
    detail="F6",
    prev="F7",
    next="F8",
    mode="F9",
    brighter="Ctrl+Up",
    dimmer="Ctrl+Down",
    larger="Ctrl++",
    smaller="Ctrl+-",
    top="Ctrl+T",
)

PROFILE_FIELDS = (
    "performance",
    "accelerator",
    "endpoint",
    "cloud_audio",
    "cloud_text",
    "subject",
    "system_prompt",
    "input_language",
    "answer_language",
    "direction",
    "mode",
    "level",
    "complexity",
    "profile",
    "model",
    "fallback",
    "stt",
    "local_model",
    "effort",
    "tier",
    "tokens",
    "timeout",
    "retention",
    "passage_threshold",
    "qa_threshold",
    "speech_keywords",
)

INPUT_LANGUAGES = ("auto", "en", "ru", "uk", "en+ru", "en+uk", "ru+uk")


@dataclass
class Settings:
    ui: str = "ru"
    input_language: str = "auto"
    answer_language: str = "auto"
    direction: str = "auto"
    mode: str = "standard"
    level: str = "B1–B2"
    subject: str = "Maritime English"
    system_prompt: str = (
        "Help the learner practise Maritime English for an oral examination."
    )
    speech_keywords: str = "COLREGs, SOLAS, MARPOL, watchkeeping, STCW, SMCP"
    passage_threshold: float = 0.755
    qa_threshold: float = 0.94
    complexity: str = "standard"
    profile: str = "balanced"
    performance: str = "balanced"
    cloud_text: bool = False
    cloud_audio: bool = False
    model: str = "gpt-5.4-mini"
    fallback: str = "gpt-5.4"
    stt: str = "gpt-live-transcribe"
    effort: str = "none"
    tier: str = "default"
    tokens: int = 360
    timeout: int = 25
    device: str = ""
    secondary: str = ""
    local_model: str = "auto"
    accelerator: str = "auto"
    endpoint: int = 280
    vad: int = 2
    sensitivity: int = 90
    suppress: bool = True
    opacity: int = 40
    font_size: int = 26
    family: str = "Segoe UI"
    foreground: str = "#ffffff"
    background: str = "#101820"
    alignment: str = "left"
    padding: int = 16
    shadow: bool = True
    on_top: bool = True
    layout: str = "compact"
    show_sources: bool = True
    geometry: list = field(default_factory=list)
    retention: int = 14
    session_limit: float = 1.0
    daily_limit: float = 5.0
    monthly_limit: float = 10.0
    shortcuts: dict = field(default_factory=lambda: BINDINGS.copy())

    @property
    def save_history(self):
        return self.retention > 0

    @classmethod
    def load(cls):
        path = home() / "settings.json"
        if not path.exists():
            return cls()
        try:
            values = json.loads(path.read_text("utf-8"))
            defaults = cls()
            return cls(
                **{
                    f.name: values[f.name]
                    for f in fields(cls)
                    if isinstance(values.get(f.name), type(getattr(defaults, f.name)))
                }
            )
        except (ValueError, OSError, TypeError, AttributeError):
            return cls()

    def save(self, *, global_only=False):
        values = asdict(self)
        if global_only:
            for key in PROFILE_FIELDS:
                values.pop(key)
        atomic(
            home() / "settings.json",
            json.dumps(values, ensure_ascii=False, indent=2).encode(),
        )


class Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("ptr", ctypes.c_void_p)]


def crypt(data: bytes, protect: bool) -> bytes:
    buffer = ctypes.create_string_buffer(data)
    source, result = Blob(len(data), ctypes.addressof(buffer)), Blob()
    api = ctypes.windll.crypt32
    fn = api.CryptProtectData if protect else api.CryptUnprotectData
    if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(result.ptr, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.ptr))


def api_key() -> str:
    path = home() / "credential.bin"
    return (
        crypt(path.read_bytes(), False).decode()
        if path.exists()
        else os.getenv("OPENAI_API_KEY", "").strip()
    )


def save_key(value: str):
    path = home() / "credential.bin"
    if value.strip():
        atomic(path, crypt(value.strip().encode(), True))
    else:
        path.unlink(missing_ok=True)
