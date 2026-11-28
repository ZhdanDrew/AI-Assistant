"""Exam profile catalogue and portable, data-only library snapshots."""

import base64
import gzip
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from .billing import AUDIO, RATES
from .cloud import MODES
from .config import INPUT_LANGUAGES, PROFILE_FIELDS, Settings, atomic
from .knowledge import Library
from .models import EMBEDDINGS


PRESETS = {
    "Maritime English": (
        "Help the learner practise Maritime English for an oral examination.",
        Settings.speech_keywords,
    ),
    "Maritime Resource Management (MRM)": (
        "Coach the learner on bridge teamwork, decision making and maritime resource management.",
        "MRM, BRM, situational awareness",
    ),
    "COLREGs": (
        "Teach collision regulations using the learner's rule references and distinguish the circumstances of each example.",
        "COLREGs, give-way, stand-on",
    ),
    "Navigation": (
        "Explain position fixing, chart work and navigation calculations. State units and assumptions.",
        "fix, bearing, chart datum",
    ),
    "Nautical Astronomy": (
        "Explain celestial observations and the reasoning behind sight reduction.",
        "sextant, declination, hour angle",
    ),
    "Ship Construction": (
        "Explain vessel structures, their functions and the terminology used in the course.",
        "bulkhead, scantlings, double bottom",
    ),
    "Meteorology": (
        "Explain atmospheric processes, observations and weather forecasting in the terms used in this course.",
        "isobar, front, pressure gradient",
    ),
    "General Academic Subject": (
        "Help the learner prepare for an oral examination in the selected subject.",
        "",
    ),
}
GENERIC = "General Academic Subject"
LEGACY = "maritime"
FORMAT = "instant-interview-exam-profile"

# Only these columns cross the profile archive boundary. The destination creates
# its own schema and FTS index. Original local paths never travel in an export.
TABLES = {
    "metadata": "key,value",
    "docs": "id,name,origin,subject,enabled,digest",
    "pages": "id,doc,ref,text",
    "chunks": "id,doc,ref,text,vector",
    "terms": "id,doc,en,ru,uk,definition,aliases,example",
    "qa": "id,doc,q,a,lang,ref",
    "qa_vectors": "id,vector",
    "history": "id,ts,q,a,source,lang,details",
}


def options(settings):
    return {key: getattr(settings, key) for key in PROFILE_FIELDS}


def defaults(subject):
    prompt, keywords = PRESETS.get(subject, PRESETS[GENERIC])
    return options(
        Settings(subject=subject, system_prompt=prompt, speech_keywords=keywords)
    )


def validate(values):
    if isinstance(values, dict) and "general_answers" in values:
        values = dict(values)
        values.pop("general_answers")  # Version 1 archives and installed profiles.
    if not isinstance(values, dict) or set(values) != set(PROFILE_FIELDS):
        raise ValueError("Invalid exam profile settings")
    standard = Settings()
    for key, value in values.items():
        if type(value) is not type(getattr(standard, key)):
            raise ValueError("Invalid profile option: " + key)
    if not values["subject"].strip():
        raise ValueError("Enter a subject name")
    choices = {
        "input_language": INPUT_LANGUAGES,
        "answer_language": ("auto", "en", "ru", "uk", "en+ru", "en+uk"),
        "direction": ("auto", "en>ru", "en>uk", "ru>en", "ru>uk", "uk>en", "uk>ru"),
        "mode": MODES,
        "model": RATES,
        "fallback": RATES,
        "stt": AUDIO,
        "profile": ("speed", "balanced", "accuracy"),
        "complexity": ("basic", "standard", "technical"),
        "effort": ("none", "low", "medium", "high"),
        "tier": ("default", "priority"),
        "local_model": ("auto", "tiny", "base", "small"),
        "performance": ("speed", "balanced", "economy", "offline"),
        "accelerator": ("auto", "cuda", "cpu"),
        "level": ("A1–A2", "B1–B2", "C1–C2"),
    }
    for key, items in choices.items():
        if values[key] not in items:
            raise ValueError("Unsupported profile option: " + key)
    for key, bounds in {
        "tokens": (32, 2400),
        "timeout": (3, 120),
        "retention": (0, 3650),
        "endpoint": (160, 1500),
        "qa_threshold": (0, 1),
        "passage_threshold": (0, 1),
    }.items():
        if not bounds[0] <= values[key] <= bounds[1]:
            raise ValueError("Profile option out of range: " + key)
    return values


def snapshot(library):
    with library.lock, library.db:
        library.db.execute("BEGIN")
        data = {
            table: [
                list(row)
                for row in library.db.execute(f"SELECT {columns} FROM {table}")
            ]
            for table, columns in TABLES.items()
        }
    for doc in data["docs"]:
        if doc[0] > 2:
            doc[2] = "profile-document:" + str(doc[0])
    for table in ("chunks", "qa_vectors"):
        for row in data[table]:
            if row[-1] is not None:
                row[-1] = base64.b64encode(row[-1]).decode("ascii")
    return data


def restore_snapshot(library, data):
    if not isinstance(data, dict) or set(data) != set(TABLES):
        raise ValueError("Incomplete profile archive")
    with library.lock, library.db:
        library.db.execute("DELETE FROM docs")
        for table, columns in TABLES.items():
            fields = columns.split(",")
            if "vector" in fields:
                model = library.db.execute(
                    "SELECT value FROM metadata WHERE key='embedding'"
                ).fetchone()
                dimension = 768 if model and model[0] == "multilingual-e5-base" else 384
            rows = data[table]
            if not isinstance(rows, list):
                raise ValueError("Invalid rows in " + table)
            for row in rows:
                if table == "history" and isinstance(row, list) and len(row) == 6:
                    row.append("{}")
                if not isinstance(row, list) or len(row) != len(fields):
                    raise ValueError("Invalid row in " + table)
                for i, field in enumerate(fields):
                    value = row[i]
                    if table == "history" and field == "details":
                        if not isinstance(value, str):
                            raise ValueError("Invalid conversation details")
                        details = json.loads(value)
                        if (
                            not isinstance(details, dict)
                            or not all(
                                isinstance(details.get(k, ""), str)
                                for k in ("ref", "notice")
                            )
                            or not isinstance(details.get("citations", []), list)
                        ):
                            raise ValueError("Invalid conversation details")
                    if field == "vector":
                        if value is None and table == "chunks":
                            continue
                        if not isinstance(value, str):
                            raise ValueError("Invalid embedding")
                        raw = base64.b64decode(value, validate=True)
                        if (
                            len(raw) != dimension * 4
                            or not np.isfinite(np.frombuffer(raw, np.float32)).all()
                        ):
                            raise ValueError("Invalid embedding")
                        row[i] = raw
                    elif field in ("id", "doc", "enabled"):
                        if (
                            type(value) is not int
                            or (field == "enabled" and value not in (0, 1))
                            or (field != "enabled" and value < 1)
                        ):
                            raise ValueError("Invalid record identifier or state")
                    elif not isinstance(value, str):
                        raise ValueError("Invalid profile text")
                if table == "metadata" and (
                    row[0] != "embedding" or row[1] not in EMBEDDINGS
                ):
                    raise ValueError("Unsupported profile metadata")
                if table == "docs":
                    row[2] = {1: "builtin", 2: "custom"}.get(
                        row[0], "profile-document:" + str(row[0])
                    )
            library.db.executemany(
                f"INSERT INTO {table}({columns}) VALUES({','.join('?' for _ in fields)})",
                rows,
            )
        if not library.db.execute(
            "SELECT 1 FROM docs WHERE id=2 AND origin='custom'"
        ).fetchone():
            raise ValueError("Missing personal library")


class Profiles:
    def __init__(self, root, legacy):
        self.root = Path(root)
        self.folder = self.root / "profiles"
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.catalog() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS profiles(id TEXT PRIMARY KEY, settings TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS selection(singleton INTEGER PRIMARY KEY CHECK(singleton=1), id TEXT REFERENCES profiles)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS retired(id TEXT PRIMARY KEY)")
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM selection").fetchone():
                db.execute(
                    "INSERT INTO profiles VALUES(?,?)",
                    (LEGACY, json.dumps(options(legacy))),
                )
                for subject in PRESETS:
                    if subject == legacy.subject:
                        continue
                    key = uuid.uuid4().hex
                    if subject == "Maritime English":
                        Library(self.path(key), maritime=True).db.close()
                    db.execute(
                        "INSERT INTO profiles VALUES(?,?)",
                        (key, json.dumps(defaults(subject))),
                    )
                db.execute("INSERT INTO selection VALUES(1,?)", (LEGACY,))
        self._cleanup_retired()

    @contextmanager
    def catalog(self):
        with (
            closing(sqlite3.connect(self.folder / "catalog.sqlite", timeout=15)) as db,
            db,
        ):
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def entries(self):
        with self.catalog() as db:
            return [
                (key, json.loads(raw)["subject"])
                for key, raw in db.execute(
                    "SELECT id,settings FROM profiles ORDER BY rowid"
                )
            ]

    def active(self):
        with self.catalog() as db:
            return db.execute("SELECT id FROM selection").fetchone()[0]

    def select(self, key):
        with self.catalog() as db:
            db.execute("UPDATE selection SET id=?", (key,))

    def settings(self, key, global_settings):
        with self.catalog() as db:
            row = db.execute(
                "SELECT settings FROM profiles WHERE id=?", (key,)
            ).fetchone()
        if row is None:
            raise ValueError("Unknown exam profile")
        values = json.loads(row[0])
        values.pop("general_answers", None)
        return replace(global_settings, **values)

    def save(self, key, settings):
        value = validate(options(settings))
        with self.catalog() as db:
            if not db.execute(
                "UPDATE profiles SET settings=? WHERE id=?", (json.dumps(value), key)
            ).rowcount:
                raise ValueError("Unknown exam profile")

    def path(self, key):
        if key == LEGACY:
            return self.root / "study.sqlite"
        if uuid.UUID(hex=key).hex != key:
            raise ValueError("Invalid profile identifier")
        return self.folder / (key + ".sqlite")

    def open(self, key, settings):
        return Library(
            self.path(key),
            maritime=key == LEGACY,
            passage_threshold=settings.passage_threshold,
        )

    def create(self, subject):
        return self._create(defaults(subject.strip()))

    def _create(self, config, populate=None):
        validate(config)
        key = uuid.uuid4().hex
        try:
            if populate:
                library = Library(self.path(key), maritime=False)
                with closing(library.db):
                    populate(library)
            with self.catalog() as db:
                db.execute(
                    "INSERT INTO profiles VALUES(?,?)", (key, json.dumps(config))
                )
        except BaseException:
            self.path(key).unlink(missing_ok=True)
            raise
        return key

    def duplicate(self, settings, library, subject):
        def copy(destination):
            with library.lock:
                library.db.backup(destination.db)

        return self._create(dict(options(settings), subject=subject.strip()), copy)

    def export(self, settings, library, path):
        record = dict(
            format=FORMAT,
            version=2,
            settings=options(settings),
            library=snapshot(library),
        )
        atomic(
            Path(path),
            gzip.compress(
                json.dumps(record, ensure_ascii=False, allow_nan=False).encode(),
                compresslevel=3,
            ),
        )

    def import_file(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            record = json.load(stream)
        if (
            not isinstance(record, dict)
            or record.get("format") != FORMAT
            or record.get("version") not in (1, 2)
        ):
            raise ValueError("Unsupported exam profile archive")
        config = validate(record["settings"])
        config.update(cloud_audio=False, cloud_text=False)
        name = config["subject"]
        occupied = {s.casefold() for _, s in self.entries()}
        label = name
        suffix = 2
        while label.casefold() in occupied:
            label = f"{name} ({suffix})"
            suffix += 1
        config["subject"] = label
        return self._create(
            config, lambda library: restore_snapshot(library, record["library"])
        )

    def delete(self, key):
        with self.catalog() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("DELETE FROM profiles WHERE id=?", (key,)).rowcount:
                raise ValueError("Unknown exam profile")
            db.execute("INSERT INTO retired VALUES(?)", (key,))
        self._cleanup_retired()

    def _cleanup_retired(self):
        # A second Windows process can still have this file open. Retry at
        # startup if the OS defers its removal.
        with self.catalog() as db:
            for (key,) in db.execute("SELECT id FROM retired").fetchall():
                path = self.path(key)
                try:
                    path.unlink(missing_ok=True)
                    for suffix in ("-wal", "-shm", "-journal"):
                        Path(str(path) + suffix).unlink(missing_ok=True)
                except PermissionError:
                    continue
                db.execute("DELETE FROM retired WHERE id=?", (key,))
