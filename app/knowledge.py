import csv
import difflib
import hashlib
import json
import re
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import documents
from .language import LANGS, norm, parse
from .models import EMBEDDINGS, Encoder, locate, prepare_encoder
from .config import home, atomic

SCHEMA = """
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, name TEXT, origin TEXT UNIQUE, subject TEXT, enabled INT, digest TEXT);
CREATE TABLE IF NOT EXISTS pages(id INTEGER PRIMARY KEY, doc INT REFERENCES docs ON DELETE CASCADE, ref TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc INT REFERENCES docs ON DELETE CASCADE, ref TEXT, text TEXT, vector BLOB);
CREATE VIRTUAL TABLE IF NOT EXISTS idx USING fts5(text);
CREATE TRIGGER IF NOT EXISTS chunk_add AFTER INSERT ON chunks BEGIN INSERT INTO idx(rowid,text) VALUES(new.id,new.text); END;
CREATE TRIGGER IF NOT EXISTS chunk_del AFTER DELETE ON chunks BEGIN DELETE FROM idx WHERE rowid=old.id; END;
CREATE TABLE IF NOT EXISTS terms(id INTEGER PRIMARY KEY, doc INT REFERENCES docs ON DELETE CASCADE, en TEXT,ru TEXT,uk TEXT,
 definition TEXT,aliases TEXT,example TEXT);
CREATE TABLE IF NOT EXISTS qa(id INTEGER PRIMARY KEY,doc INT REFERENCES docs ON DELETE CASCADE,q TEXT,a TEXT,lang TEXT,ref TEXT);
CREATE TABLE IF NOT EXISTS qa_vectors(id INTEGER PRIMARY KEY REFERENCES qa ON DELETE CASCADE, vector BLOB NOT NULL);
CREATE TRIGGER IF NOT EXISTS qa_edited AFTER UPDATE OF q ON qa BEGIN DELETE FROM qa_vectors WHERE id=old.id; END;
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,ts TEXT DEFAULT CURRENT_TIMESTAMP,q TEXT,a TEXT,source TEXT,lang TEXT);
CREATE INDEX IF NOT EXISTS chunkdoc ON chunks(doc);
CREATE INDEX IF NOT EXISTS qadoc ON qa(doc);
"""
BASIC = [
    ("What is the past tense of go?", "Went."),
    ("Как будет множественное число от person?", "People."),
    ("What is the plural of person?", "People."),
    (
        "Explain the difference between heading and course.",
        "Heading is where the bow points. Course is the direction the vessel intends to travel.",
    ),
    (
        "What is the difference between heading and course?",
        "Heading is where the bow points. Course is the direction the vessel intends to travel.",
    ),
]


class Library:
    def __init__(self, path, *, maritime=True, passage_threshold=0.755):
        self.lock = threading.RLock()
        self.passage_threshold = passage_threshold
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if "details" not in {
            r[1] for r in self.db.execute("PRAGMA table_info(history)")
        }:
            self.db.execute(
                "ALTER TABLE history ADD COLUMN details TEXT NOT NULL DEFAULT '{}'"
            )
        if self.db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Knowledge database failed SQLite integrity check")
        self.encoder = None
        self.model_lock = threading.RLock()
        setting = self.db.execute(
            "SELECT value FROM metadata WHERE key='embedding'"
        ).fetchone()
        self.embedding_name = setting[0] if setting else EMBEDDINGS[0]
        with self.db:
            if (
                maritime
                and not self.db.execute("SELECT 1 FROM docs WHERE id=1").fetchone()
            ):
                self.db.execute(
                    "INSERT INTO docs VALUES(1,'Maritime English','builtin','Maritime',1,'')"
                )
                seed = Path(__file__).parent / "assets" / "maritime.tsv"
                with seed.open(encoding="utf-8") as stream:
                    for r in csv.DictReader(stream, delimiter="\t"):
                        self.db.execute(
                            "INSERT INTO terms(doc,en,ru,uk,definition,aliases,example) VALUES(1,?,?,?,?,?,?)",
                            tuple(r.values()),
                        )
                self.db.executemany(
                    "INSERT INTO qa(doc,q,a,lang,ref) VALUES(1,?,?,'en','')", BASIC
                )
            self.db.execute(
                "INSERT OR IGNORE INTO docs VALUES(2,'Personal','custom','',1,'')"
            )
        self.refresh()

    def preload(self):
        with self.model_lock:
            path = locate(self.embedding_name)
            if path:
                if self.encoder is None:
                    self.encoder = Encoder(path)
                self.embed_questions()
        return bool(self.encoder)

    def select_embedding(self, name):
        if name not in EMBEDDINGS:
            raise ValueError("Unknown embedding model")
        with self.model_lock:
            encoder = Encoder(locate(name) or prepare_encoder(home() / "models", name))
            chunks = self.rows("SELECT id,text FROM chunks")
            updates = []
            for start in range(0, len(chunks), 16):
                group = chunks[start : start + 16]
                vectors = encoder.vectors([r["text"] for r in group])
                updates.extend(
                    (vec.tobytes(), row["id"]) for row, vec in zip(group, vectors)
                )
            with self.lock, self.db:
                self.db.executemany("UPDATE chunks SET vector=? WHERE id=?", updates)
                self.db.execute("DELETE FROM qa_vectors")
                self.db.execute(
                    "INSERT OR REPLACE INTO metadata VALUES('embedding',?)", (name,)
                )
                self.encoder, self.embedding_name = encoder, name
                self.refresh()
            self.embed_questions()

    def embed_questions(self):
        with self.model_lock:
            self._embed_missing_questions()

    def _embed_missing_questions(self):
        if not self.encoder:
            return
        missing = self.rows(
            "SELECT q.id,q.q FROM qa q LEFT JOIN qa_vectors v ON v.id=q.id WHERE v.id IS NULL"
        )
        for i in range(0, len(missing), 24):
            group = missing[i : i + 24]
            vectors = self.encoder.vectors([r["q"] for r in group], query=True)
            with self.lock, self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO qa_vectors SELECT id,? FROM qa WHERE id=? AND q=?",
                    [(v.tobytes(), r["id"], r["q"]) for v, r in zip(vectors, group)],
                )
        if missing:
            self.refresh()

    def rows(self, sql, params=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, params)]

    def change(self, sql, params=()):
        with self.lock, self.db:
            self.db.execute(sql, params)
            self.refresh()

    def refresh(self):
        with self.lock:
            self.revision = getattr(self, "revision", 0) + 1
            terms, answers = {}, {}
            options = defaultdict(list)
            order = (
                " ORDER BY CASE WHEN d.id=2 THEN 2 WHEN d.id=1 THEN 0 ELSE 1 END,t.id"
            )
            for t in self.rows(
                "SELECT t.*,d.name FROM terms t JOIN docs d ON t.doc=d.id WHERE d.enabled"
                + order
            ):
                for key in [t[k] for k in LANGS] + t["aliases"].split("|"):
                    if key:
                        terms[norm(key)] = t
                        options[norm(key)].append(t)
            for r in self.rows(
                "SELECT t.*,d.name FROM qa t JOIN docs d ON t.doc=d.id WHERE d.enabled"
                + order
            ):
                answers[(norm(r["q"]), r["lang"])] = r
            vectors = self.rows(
                "SELECT c.id,c.vector FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.enabled AND c.vector IS NOT NULL"
            )
            self.vector_ids = [v["id"] for v in vectors]
            self.has_passages = bool(vectors) or bool(
                self.db.execute(
                    "SELECT 1 FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.enabled LIMIT 1"
                ).fetchone()
            )
            self.matrix = (
                np.stack([np.frombuffer(v["vector"], np.float32) for v in vectors])
                if vectors
                else None
            )
            self.terms, self.answers = terms, answers
            self.term_options = options
            self.qa_rows = self.rows(
                "SELECT q.*,d.name,v.vector FROM qa q JOIN docs d ON q.doc=d.id JOIN qa_vectors v ON v.id=q.id WHERE d.enabled"
            )
            self.qa_matrix = (
                np.stack([np.frombuffer(v["vector"], np.float32) for v in self.qa_rows])
                if self.qa_rows
                else None
            )
            self.pattern = (
                re.compile(
                    r"\b(?:"
                    + "|".join(
                        re.escape(k) for k in sorted(terms, key=len, reverse=True)
                    )
                    + r")\b"
                )
                if terms
                else None
            )

    def canonical(self, text):
        t = norm(text)
        return (
            self.pattern.sub(lambda m: norm(self.terms[m[0]]["en"]), t)
            if self.pattern
            else t
        )

    def instant(self, question, intent):
        with self.lock:
            term = self.terms.get(intent.subject)
            if intent.kind == "translation" and term:
                candidates = (
                    self.term_options[norm(term["en"])]
                    + self.term_options[intent.subject]
                )
                for candidate in reversed(candidates):
                    parts = [candidate[k] for k in intent.target.split("+")]
                    if all(parts):
                        result = " / ".join(parts)
                        return (
                            result[:1].upper() + result[1:],
                            "dictionary",
                            candidate["name"],
                        )
            r = self.answers.get((norm(question), intent.target))
            if r:
                return r["a"], "prepared", (r["name"] + " " + r["ref"]).strip()
            if intent.kind == "definition" and intent.target == "en":
                subject = self.canonical(intent.subject)
                for form in ("what is ", "what is a ", "what is an ", "define "):
                    r = self.answers.get((form + subject, "en"))
                    if r:
                        return r["a"], "prepared", (r["name"] + " " + r["ref"]).strip()
                for candidate in reversed(self.term_options.get(subject, [])):
                    if candidate["definition"]:
                        return candidate["definition"], "prepared", candidate["name"]
            expansion = re.fullmatch(
                r"(?:expand|расшифруй|розшифруй|what does) (.+?)(?: stand for)?",
                norm(question),
            )
            if expansion and intent.target == "en":
                term = self.terms.get(expansion[1])
                if term and term["en"].split()[0].isupper() and term["definition"]:
                    return term["definition"], "prepared", term["name"]
        return None

    def related_answer(self, question, intent, settings, vector=None):
        """Accept only strong paraphrases. Retrieved passages can still inform other questions."""
        if intent.kind in ("followup", "translation") or "+" in intent.target:
            return None
        with self.lock:
            encoder, rows, matrix = self.encoder, self.qa_rows, self.qa_matrix
            if not encoder or matrix is None or not rows:
                return None
        if vector is None:
            vector = encoder.vectors([question], query=True)[0]
        scores = matrix @ vector
        candidates = []
        # Numbers, negation, directional words and units must survive paraphrasing.
        protected = r"\b(?:\d+(?:[.,]\d+)?|not|never|no|не|без|left|right|east|west|north|south|port side|starboard|safety|security|metres?|meters?|feet|knots?|increase|decrease|before|after|without)\b"

        def guards(t):
            return set(re.findall(protected, self.canonical(t)))

        signature = guards(question)
        for pos in np.argsort(scores)[::-1][:8]:
            if scores[pos] < settings.qa_threshold:
                break
            r = rows[pos]
            other = parse(r["q"], settings)
            if (
                r["lang"] != intent.target
                or guards(r["q"]) != signature
                or other.kind != intent.kind
            ):
                continue
            if intent.language == other.language:
                ratio = difflib.SequenceMatcher(
                    None, norm(question), norm(r["q"]), autojunk=False
                ).ratio()
                if ratio < 0.7 and scores[pos] < min(
                    1.0, settings.qa_threshold + 0.042
                ):
                    continue
            elif scores[pos] < min(1.0, settings.qa_threshold + 0.022):
                continue
            candidates.append((float(scores[pos]), r))
        if candidates:
            best, r = candidates[0]
            if all(best - s >= 0.022 or r["a"] == v["a"] for s, v in candidates[1:]):
                return r["a"], "prepared", (r["name"] + " " + r["ref"]).strip()
        return None

    def retrieve(self, question, intent, settings, search):
        """Share one query embedding between prepared answers and passages."""
        with self.model_lock:
            vector = None
            if (
                self.encoder
                and self.qa_matrix is not None
                and intent.kind not in ("followup", "translation")
                and "+" not in intent.target
            ):
                vector = self.encoder.vectors([question], query=True)[0]
                hit = self.related_answer(question, intent, settings, vector)
                if hit:
                    return hit, []
            passages = (
                self.search(
                    search, vector=vector if search == question else None, reliable=True
                )
                if self.has_passages
                else []
            )
            return None, passages

    def search(self, question, limit=3, semantic=True, vector=None, reliable=False):
        with self.lock:
            if not self.has_passages:
                return []
            canonical = self.canonical(question)
            stop = set(
                "what is are a an the of in how does do to by with on from at for as and can it this that what which difference between explain describe please не на в по из для про у до від та и как что такое що як таке между між чим чем поясни объясни".split()
            )
            words = set((canonical + " " + norm(question)).split()) - stop
            ids = []
            if words:
                query = " OR ".join('"' + w + '"' for w in sorted(words)[:40])
                lexical = self.rows(
                    """SELECT c.id,c.text FROM idx JOIN chunks c ON idx.rowid=c.id
                    JOIN docs d ON d.id=c.doc WHERE idx MATCH ? AND d.enabled ORDER BY bm25(idx) LIMIT 10""",
                    (query,),
                )
                # A single generic word in a multi-topic question is weak evidence.
                topics = set(canonical.split()) - stop
                required = 1 if len(topics) <= 1 else max(2, (len(topics) + 1) // 2)
                translated = topics - set(norm(question).split())
                for row in lexical:
                    matched = topics.intersection(self.canonical(row["text"]).split())
                    if len(matched) >= required or matched.intersection(translated):
                        ids.append(row["id"])
            encoder, matrix, vector_ids = self.encoder, self.matrix, self.vector_ids
        ranks = defaultdict(float)
        for i, idx in enumerate(ids):
            ranks[idx] += 1 / (8 + i)
        if semantic and encoder and matrix is not None:
            if vector is None:
                vector = encoder.vectors([question], query=True)[0]
            scores = matrix @ vector
            order = np.argsort(scores)[-8:][::-1]
            cutoff = max(self.passage_threshold, float(scores[order[0]]) - 0.032)
            clear_leader = (
                len(order) > 1 and scores[order[0]] - scores[order[1]] >= 0.045
            )
            for i, pos in enumerate(order):
                minimum = cutoff
                if (
                    reliable
                    and vector_ids[pos] not in ids
                    and not (i == 0 and clear_leader)
                ):
                    # E5 can give weakly related topics similar absolute scores.
                    minimum = max(cutoff, min(0.82, self.passage_threshold + 0.06))
                if scores[pos] >= minimum:
                    ranks[vector_ids[pos]] += 1 / (8 + i)
        found = []
        for idx in sorted(ranks, key=ranks.get, reverse=True)[:limit]:
            rows = self.rows(
                """SELECT d.name,c.ref,c.text FROM chunks c JOIN docs d ON d.id=c.doc
                              WHERE c.id=? AND d.enabled""",
                (idx,),
            )
            if rows:
                found.append(rows[0])
        return found

    def index(self, name, origin, subject, pages, digest="", force=False):
        with self.model_lock:
            return self._index(name, origin, subject, pages, digest, force)

    def _index(
        self,
        name,
        origin,
        subject,
        pages,
        digest="",
        force=False,
        archived=None,
        enabled=None,
    ):
        current = self.rows("SELECT id,digest FROM docs WHERE origin=?", (origin,))
        if current and digest and current[0]["digest"] == digest and not force:
            return current[0]["id"]
        entries = [(ref, p) for ref, text in pages for p in documents.chunks(text)]
        if not entries and archived is None:
            raise ValueError("Document contains no readable text")
        qa, terms = archived if archived is not None else documents.derive(pages)
        vecs = []
        if self.preload():
            for start in range(0, len(entries), 16):
                vecs.extend(
                    v.tobytes()
                    for v in self.encoder.vectors(
                        [text for _, text in entries[start : start + 16]]
                    )
                )
        with self.lock, self.db:
            self.db.execute(
                """INSERT INTO docs(name,origin,subject,enabled,digest) VALUES(?,?,?,1,?)
                ON CONFLICT(origin) DO UPDATE SET name=excluded.name,subject=excluded.subject,digest=excluded.digest""",
                (name, origin, subject, digest),
            )
            key = self.db.execute(
                "SELECT id FROM docs WHERE origin=?", (origin,)
            ).fetchone()[0]
            if enabled is not None:
                self.db.execute(
                    "UPDATE docs SET enabled=? WHERE id=?", (int(enabled), key)
                )
            for table in ("pages", "chunks", "qa", "terms"):
                self.db.execute(f"DELETE FROM {table} WHERE doc=?", (key,))
            self.db.executemany(
                "INSERT INTO pages(doc,ref,text) VALUES(?,?,?)",
                [(key, *p) for p in pages],
            )
            self.db.executemany(
                "INSERT INTO chunks(doc,ref,text,vector) VALUES(?,?,?,?)",
                [
                    (key, ref, text, vecs[i] if vecs else None)
                    for i, (ref, text) in enumerate(entries)
                ],
            )
            self.db.executemany(
                "INSERT INTO qa(doc,q,a,lang,ref) VALUES(?,?,?,?,?)",
                [(key, *v) for v in qa],
            )
            self.db.executemany(
                "INSERT INTO terms(doc,en,ru,uk,definition,aliases,example) VALUES(?,?,?,?,?,?,?)",
                [(key, *v) for v in terms],
            )
            self.refresh()
        self.embed_questions()
        return key

    def ingest(self, path, subject="", password="", force=False):
        path = Path(path).resolve()
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        prior = self.rows(
            "SELECT id FROM docs WHERE origin=? AND digest=?", (str(path), digest)
        )
        if prior and not force:
            return prior[0]["id"]
        return self.index(
            path.name,
            str(path),
            subject,
            list(documents.extract(path, password)),
            digest,
            force,
        )

    def save_qa(self, q, a, lang="en", key=None, doc=2, ref=""):
        if not q.strip() or not a.strip() or lang not in LANGS:
            raise ValueError("Invalid question, answer or language")
        if key:
            self.change("UPDATE qa SET q=?,a=?,lang=? WHERE id=?", (q, a, lang, key))
        else:
            self.change(
                "INSERT INTO qa(doc,q,a,lang,ref) VALUES(?,?,?,?,?)",
                (doc, q, a, lang, ref),
            )
        if self.encoder is None:
            self.preload()
        else:
            self.embed_questions()

    def save_term(self, values, key=None, doc=2):
        if (
            len(values) != 6
            or not values[0].strip()
            or not any(s.strip() for s in values[1:3])
        ):
            raise ValueError(
                "Enter an English term and a Russian or Ukrainian translation"
            )
        if key:
            self.change(
                "UPDATE terms SET en=?,ru=?,uk=?,definition=?,aliases=?,example=? WHERE id=?",
                (*values, key),
            )
        else:
            self.change(
                "INSERT INTO terms(doc,en,ru,uk,definition,aliases,example) VALUES(?,?,?,?,?,?,?)",
                (doc, *values),
            )

    def history(self, q, a, source, lang, days):
        with self.lock, self.db:
            if days > 0:
                self.db.execute(
                    "INSERT INTO history(q,a,source,lang) VALUES(?,?,?,?)",
                    (q, a, source, lang),
                )

    def begin_turn(self, key, question, lang, revised=False):
        with self.lock, self.db:
            sql = (
                "INSERT INTO history(id,q,a,source,lang,details) VALUES(?,?,'','',?,?)"
            )
            if revised:
                sql += " ON CONFLICT(id) DO UPDATE SET q=excluded.q,a='',source='',lang=excluded.lang,details=excluded.details"
            self.db.execute(
                sql, (key, question, lang, '{"notice":"stream_interrupted"}')
            )

    def retract_turn(self, key):
        with self.lock, self.db:
            self.db.execute("DELETE FROM history WHERE id=?", (key,))

    def update_turn(self, key, answer, source, details):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE history SET a=?,source=?,details=? WHERE id=?",
                (answer, source, json.dumps(details, ensure_ascii=False), key),
            )

    def clear_history(self):
        with self.lock, self.db:
            self.db.execute("DELETE FROM history")

    def prune(self, days):
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM history WHERE ?=0 OR ts < datetime('now',?)",
                (days, f"-{days} days"),
            )

    def export(self, path):
        with self.lock:
            bundle = [
                {
                    "name": d["name"],
                    "subject": d["subject"],
                    "enabled": bool(d["enabled"]),
                    **{
                        t: self.rows(f"SELECT {cols} FROM {t} WHERE doc=?", (d["id"],))
                        for t, cols in (
                            ("pages", "ref,text"),
                            ("qa", "q,a,lang,ref"),
                            ("terms", "en,ru,uk,definition,aliases,example"),
                        )
                    },
                }
                for d in self.rows("SELECT * FROM docs")
            ]
        atomic(
            Path(path),
            json.dumps({"version": 1, "documents": bundle}, ensure_ascii=False).encode(
                "utf-8"
            ),
        )

    def restore(self, path):
        data = json.loads(Path(path).read_text("utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("documents"), list):
            raise ValueError("Unsupported knowledge export")
        for d in data["documents"]:
            digest = hashlib.sha256(
                json.dumps(d, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            origin = "archive:" + digest
            if self.rows("SELECT id FROM docs WHERE origin=?", (origin,)):
                continue
            pages = [(p["ref"], p["text"]) for p in d["pages"]]
            # Validate the complete record before writing it.
            qa = [(r["q"], r["a"], r["lang"], r["ref"]) for r in d["qa"]]
            terms = [
                tuple(
                    r[k] for k in ("en", "ru", "uk", "definition", "aliases", "example")
                )
                for r in d["terms"]
            ]
            if not all(
                isinstance(value, str) for row in [*pages, *qa, *terms] for value in row
            ):
                raise ValueError("Invalid knowledge archive text")
            with self.model_lock:
                self._index(
                    d["name"],
                    origin,
                    d["subject"],
                    pages,
                    archived=(qa, terms),
                    enabled=d["enabled"],
                )
