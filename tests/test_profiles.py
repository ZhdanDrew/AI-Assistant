import asyncio
import gzip
import json
import os
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from PySide6.QtWidgets import QApplication

from app.config import Settings
from app.cloud import Cloud
from app.knowledge import Library
from app.language import parse
from app.profiles import PRESETS, LEGACY, Profiles
from app.speech import LocalSpeech, session_config, whisper_class
from app.ui import Window


class ProfileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        env = patch.dict(os.environ, {"INSTANT_INTERVIEW_HOME": folder.name})
        env.start()
        self.addCleanup(env.stop)
        self.base = Settings()
        self.store = Profiles(self.root, self.base)

    def open(self, key):
        s = self.store.settings(key, self.base)
        library = self.store.open(key, s)
        self.addCleanup(library.db.close)
        return s, library

    def test_first_upgrade_reuses_existing_library_and_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "study.sqlite"
            old = Library(path)
            old.save_qa("Who taught this course?", "My tutor.")
            old.history("Who?", "My tutor.", "prepared", "en", 30)
            old.db.close()
            original = Settings(answer_language="uk", tokens=256)
            profiles = Profiles(Path(folder), original)
            self.assertEqual([name for _, name in profiles.entries()], list(PRESETS))
            self.assertEqual(profiles.active(), LEGACY)
            settings = profiles.settings(LEGACY, Settings())
            self.assertEqual((settings.tokens, settings.answer_language), (256, "uk"))
            with patch(
                "app.documents.extract",
                side_effect=AssertionError("unexpected extraction"),
            ):
                kb = profiles.open(LEGACY, settings)
                with closing(kb.db):
                    self.assertTrue(kb.rows("SELECT * FROM qa WHERE a='My tutor.'"))
                    self.assertTrue(
                        kb.rows("SELECT * FROM history WHERE a='My tutor.'")
                    )
            self.assertEqual(profiles.path(LEGACY), path)

    def test_retired_course_only_setting_in_catalog_and_archive(self):
        settings, kb = self.open(LEGACY)
        kb.history("What is a lifeboat?", "A survival craft.", "prepared", "en", 30)
        with self.store.catalog() as db:
            db.execute(
                "UPDATE profiles SET settings=json_set(settings,'$.general_answers',json('false')) WHERE id=?",
                (LEGACY,),
            )
        loaded = self.store.settings(LEGACY, self.base)
        self.assertFalse(hasattr(loaded, "general_answers"))
        archive = self.root / "old.examprofile"
        self.store.export(settings, kb, archive)
        record = json.loads(gzip.decompress(archive.read_bytes()))
        self.assertNotIn("general_answers", record["settings"])
        record["version"] = 1
        record["library"]["history"][0].pop()
        record["settings"]["general_answers"] = False
        archive.write_bytes(gzip.compress(json.dumps(record).encode()))
        imported, copied = self.open(self.store.import_file(archive))
        self.assertEqual(
            copied.rows("SELECT a,details FROM history"),
            [{"a": "A survival craft.", "details": "{}"}],
        )
        self.assertFalse(hasattr(imported, "general_answers"))
        self.assertEqual(imported.answer_language, loaded.answer_language)

    def test_subject_isolation_with_identical_sources_and_questions(self):
        q = "What is a cell?"
        first = self.store.create("Biology")
        second = self.store.create("Computing")
        for key, answer, term in [
            (first, "A living unit.", "клітина"),
            (second, "An addressable spreadsheet field.", "комірка"),
        ]:
            s, k = self.open(key)
            with patch("app.knowledge.locate", return_value=None):
                k.index(
                    "Notes",
                    "notes.txt",
                    s.subject,
                    [("p. 1", "Q: " + q + "\nA: " + answer)],
                )
            k.save_term(("cell", "", term, "", "", ""))
            k.history(q, answer, "prepared", "en", 20)
            self.assertEqual(k.instant(q, parse(q, s))[0], answer)
            self.assertEqual(
                k.instant(
                    "Як перекладається cell?", parse("Як перекладається cell?", s)
                )[0].casefold(),
                term,
            )
            self.assertEqual(k.rows("SELECT a FROM history"), [{"a": answer}])
            self.assertIn(answer, k.search("cell")[0]["text"])
            self.assertFalse(k.search("muster station"))
            self.assertNotIn("lifeboat", k.terms)
        self.store.select(second)
        again = Profiles(self.root, self.base)
        self.assertEqual(again.active(), second)
        self.assertEqual(len(again.entries()), 10)

    def test_config_independent_of_question_and_recognition_language(self):
        key = self.store.create("Economics")
        s = self.store.settings(key, self.base)
        s.input_language = "en+uk"
        s.mode = "detailed"
        s.complexity = "technical"
        s.system_prompt = "Discuss the assumptions behind each model."
        s.model = "gpt-5.4"
        s.speech_keywords = "elasticity, inflation"
        s.qa_threshold = 0.97
        for answer_language in ("uk", "ru", "en"):
            s.answer_language = answer_language
            self.store.save(key, s)
            saved = self.store.settings(key, Settings())
            for q in ("What is inflation?", "Что такое инфляция?", "Що таке інфляція?"):
                self.assertEqual(parse(q, saved).target, answer_language)
            self.assertEqual(
                parse("Explain inflation in Ukrainian.", saved).target, "uk"
            )
            config = session_config(saved)["session"]["audio"]["input"]["transcription"]
            self.assertEqual(config["languages"], ["en", "uk"])
            self.assertEqual(config["keywords"], ["elasticity", "inflation"])
            self.assertEqual(
                (saved.model, saved.qa_threshold, saved.mode),
                ("gpt-5.4", 0.97, "detailed"),
            )
        self.assertEqual(self.store.settings(LEGACY, self.base).answer_language, "auto")

    def test_semantic_threshold_and_index_survive_portable_round_trip(self):
        key = self.store.create("Calculus")
        settings, k = self.open(key)
        settings.cloud_text = True
        settings.system_prompt = "Show the reasoning behind each derivative."
        settings.passage_threshold = 0.91
        self.store.save(key, settings)
        private_source = str(self.root / "private-source.txt")
        vectors = np.eye(1, 384, dtype=np.float32)
        with patch("app.knowledge.locate", return_value=None):
            doc = k.index(
                "Lecture",
                private_source,
                settings.subject,
                [("p. 2", "A rate of change.")],
            )
            k.save_qa(
                "What is a derivative?",
                "An instantaneous rate of change.",
                doc=doc,
                ref="p. 2",
            )
        k.save_term(("rate", "скорость", "швидкість", "", "", ""))
        k.history("Earlier?", "Earlier answer", "prepared", "en", 30)
        k.change("UPDATE chunks SET vector=?", (vectors.tobytes(),))
        k.change("INSERT INTO qa_vectors SELECT id,? FROM qa", (vectors.tobytes(),))
        archive = self.root / "lecture.examprofile"
        self.store.export(settings, k, archive)
        self.assertNotIn(private_source, gzip.decompress(archive.read_bytes()).decode())
        imported = self.store.import_file(archive)
        duplicate = self.store.duplicate(settings, k, "Calculus practice")
        for new_key in (imported, duplicate):
            saved, copy = self.open(new_key)
            self.assertEqual(saved.system_prompt, settings.system_prompt)
            self.assertEqual(saved.cloud_text, new_key == duplicate)
            self.assertEqual(saved.passage_threshold, 0.91)
            encoder = Mock()
            encoder.vectors.return_value = vectors * 0.92
            copy.encoder = encoder
            with (
                patch("app.documents.extract", side_effect=AssertionError),
                patch("app.documents.derive", side_effect=AssertionError),
            ):
                copy.preload()
                encoder.vectors.assert_not_called()
                self.assertEqual(copy.search("unrelated-token")[0]["ref"], "p. 2")
                copy.passage_threshold = 0.93
                self.assertFalse(copy.search("unrelated-token"))
            self.assertEqual(
                copy.rows("SELECT a FROM history"), [{"a": "Earlier answer"}]
            )
            self.assertTrue(copy.rows("SELECT * FROM qa_vectors"))
            self.assertIn("rate", copy.terms)
            copy.change("DELETE FROM docs WHERE id=?", (doc,))
            copy.db.close()
        self.assertTrue(k.rows("SELECT * FROM pages"))
        damaged = json.loads(gzip.decompress(archive.read_bytes()))
        damaged["library"]["chunks"][0][-1] = "aGVsbG8="
        archive.write_bytes(gzip.compress(json.dumps(damaged).encode()))
        before = self.store.entries()
        with self.assertRaises(ValueError):
            self.store.import_file(archive)
        self.assertEqual(self.store.entries(), before)
        for new_key in (duplicate, imported):
            self.store.delete(new_key)
            self.assertFalse(self.store.path(new_key).exists())

    def test_prepared_answer_threshold_and_question_language(self):
        key = self.store.create("Physics")
        settings, k = self.open(key)
        settings.answer_language = "uk"
        with patch("app.knowledge.locate", return_value=None):
            k.save_qa(
                "What is momentum?", "Імпульс дорівнює добутку маси на швидкість.", "uk"
            )
        vector = np.eye(1, 384, dtype=np.float32)
        k.change("INSERT INTO qa_vectors SELECT id,? FROM qa", (vector.tobytes(),))
        k.encoder = Mock()
        k.encoder.vectors.return_value = vector * 0.95
        q = "What is the momentum?"
        intent = parse(q, settings)
        settings.qa_threshold = 0.94
        self.assertIn("Імпульс", k.related_answer(q, intent, settings)[0])
        settings.qa_threshold = 0.96
        self.assertIsNone(k.related_answer(q, intent, settings))
        self.assertEqual(self.store.settings(LEGACY, self.base).qa_threshold, 0.94)

    def test_offline_decoder_honors_configured_subset(self):
        from faster_whisper import WhisperModel

        model_class = whisper_class()
        model = object.__new__(model_class)
        model.recognition_languages = ("ru", "uk")
        with patch.object(
            WhisperModel,
            "detect_language",
            return_value=("en", 0.6, [("en", 0.6), ("uk", 0.3), ("ru", 0.1)]),
        ):
            self.assertEqual(model.detect_language()[0], "uk")
        local = LocalSpeech()
        self.addCleanup(local.executor.shutdown)
        local.model = Mock()
        local.model.transcribe.return_value = ([], Mock(language="ru"))
        with patch.object(local, "load"):
            local.decode(bytes(320), "base", "cpu", "en+ru")
            self.assertEqual(local.model.recognition_languages, ("en", "ru"))
            self.assertIsNone(local.model.transcribe.call_args.kwargs["language"])
            local.decode(bytes(320), "base", "cpu", "uk")
            self.assertEqual(local.model.transcribe.call_args.kwargs["language"], "uk")


class ProfileCloudTests(unittest.IsolatedAsyncioTestCase):
    async def test_subject_prompt_and_selected_answer_language_reach_generation(self):
        cloud = Cloud(None)
        self.addAsyncCleanup(cloud.client.aclose)
        s = Settings(
            subject="Music Theory",
            system_prompt="Explain each musical interval.",
            answer_language="ru",
            mode="detailed",
            complexity="technical",
        )
        q = "Що таке октава?"
        with patch.object(cloud, "stream", new_callable=AsyncMock) as stream:
            await cloud.generate(
                s, "test", q, parse(q, s), [], [], lambda _: None, lambda _: None
            )
            settings, key, instructions, payload, *_ = stream.await_args.args
        self.assertIn(s.system_prompt, instructions)
        self.assertNotIn("Maritime", instructions)
        self.assertEqual(payload["language"], "Russian")
        self.assertEqual(
            (payload["subject"], payload["format"], payload["terminology"]),
            ("Music Theory", "60–120 words", "technical"),
        )


class ProfileDesktopTests(unittest.TestCase):
    def test_live_input_reopens_with_new_languages_but_wav_does_not_open_mic(self):
        from app.speech import Listener

        app = QApplication.instance() or QApplication([])
        captures = []

        async def recording(listener, wav=None):
            captures.append((listener.s.input_language, wav))
            await asyncio.sleep(60)

        def until(condition):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                app.processEvents()
                if condition():
                    return
                time.sleep(0.005)
            self.fail("Capture or profile transition timed out")

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"INSTANT_INTERVIEW_HOME": folder}),
            patch.object(Listener, "run", recording),
        ):
            w = Window()
            try:
                key = w.profiles.create("Statistics")
                s = w.profiles.settings(key, w.s)
                s.input_language = "ru+uk"
                w.profiles.save(key, s)
                w.listen()
                until(lambda: len(captures) == 1 and w.listening)
                w.switch_profile(key)
                until(lambda: not w.profile_busy and len(captures) == 2 and w.listening)
                self.assertEqual(captures, [("auto", None), ("ru+uk", None)])
                w.listen()
                until(lambda: not w.listening)
                wav = Path("fixture.wav")
                w.engine.request(w.engine.listen(wav))
                until(lambda: len(captures) == 3 and w.listening)
                w.switch_profile(LEGACY)
                until(lambda: not w.profile_busy)
                self.assertFalse(w.listening)
                self.assertEqual(captures[-1], ("ru+uk", wav))
            finally:
                w.close()
                app.processEvents()

    def test_profile_management_controls_and_automatic_fallback(self):
        from PySide6.QtWidgets import QMessageBox

        app = QApplication.instance() or QApplication([])

        def until(fn):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                app.processEvents()
                if fn():
                    return
                time.sleep(0.005)
            self.fail("Desktop operation timed out")

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"INSTANT_INTERVIEW_HOME": folder}),
        ):
            w = Window()
            w.show()
            try:
                ledger = w.ledger
                w.nav.setCurrentRow(10)
                with patch(
                    "app.profile_ui.QInputDialog.getText",
                    return_value=("Art History", True),
                ):
                    w.create_profile()
                until(lambda: not w.profile_busy)
                art = w.profile_key
                w.changed("subject", "History of Art")
                w.changed("system_prompt", "Discuss the visual evidence.")
                w.changed("cloud_text", True)
                with (
                    patch("app.engine.api_key", return_value="test"),
                    patch.object(
                        w.engine.cloud, "generate", new_callable=AsyncMock
                    ) as generate,
                ):

                    async def general(*args):
                        self.assertEqual(args[5], [])
                        args[6]("Fresco is painting on fresh plaster.")

                    generate.side_effect = general
                    w.engine.call(w.engine.submit, "What is a fresco?")
                    until(lambda: w.answer == "Fresco is painting on fresh plaster.")
                    self.assertEqual(w.source, "general")
                    w.kb.index(
                        "Lecture",
                        "fresco",
                        "Art",
                        [("p. 1", "Fresco painting uses wet plaster.")],
                    )

                    async def unsupported(*args):
                        delta = args[6]
                        delta("[")
                        self.assertTrue(args[5])
                        delta("0] Other fresco techniques")
                        delta(" include painting on dry plaster.")

                    generate.side_effect = unsupported
                    w.engine.call(
                        w.engine.submit, "Which other fresco painting techniques exist?"
                    )
                    until(
                        lambda: (
                            w.answer
                            == "Other fresco techniques include painting on dry plaster."
                        )
                    )
                    self.assertEqual(w.source, "general")
                    self.assertEqual(len(w.kb.rows("SELECT * FROM history")), 2)

                    async def supported(
                        settings,
                        key,
                        q,
                        intent,
                        history,
                        passages,
                        delta,
                        mark,
                        mode,
                        on_web,
                    ):
                        self.assertEqual([p["name"] for p in passages], ["Lecture"])
                        delta("[")
                        delta("1] The artist paints on wet plaster.")

                    generate.side_effect = supported
                    w.engine.call(
                        w.engine.submit, "Explain wet plaster in fresco painting."
                    )
                    until(lambda: w.source == "grounded")
                    self.assertEqual(w.ref, "Lecture p. 1")
                    self.assertEqual(w.answer, "The artist paints on wet plaster.")
                w.kb.save_qa("What is fresco?", "Painting on wet plaster.")
                with patch(
                    "app.profile_ui.QInputDialog.getText",
                    return_value=("Art practice", True),
                ):
                    w.create_profile(True)
                until(lambda: not w.profile_busy)
                copy = w.profile_key
                self.assertNotEqual(copy, art)
                self.assertEqual(w.s.subject, "Art practice")
                archive = str(Path(folder) / "art.examprofile")
                with patch(
                    "app.profile_ui.QFileDialog.getSaveFileName",
                    return_value=(archive, ""),
                ):
                    w.transfer_profile(True)
                until(lambda: not w.profile_busy)
                with patch(
                    "app.profile_ui.QFileDialog.getOpenFileName",
                    return_value=(archive, ""),
                ):
                    w.transfer_profile(False)
                until(lambda: not w.profile_busy)
                new = w.profile_key
                self.assertEqual(w.s.subject, "Art practice (2)")
                self.assertEqual(w.s.system_prompt, "Discuss the visual evidence.")
                self.assertFalse(w.s.cloud_text)
                self.assertIs(w.ledger, ledger)
                self.assertTrue(
                    w.kb.instant("What is fresco?", parse("What is fresco?", w.s))
                )
                with patch(
                    "app.profile_ui.QMessageBox.question", return_value=QMessageBox.Yes
                ):
                    w.delete_profile()
                until(lambda: not w.profile_busy)
                self.assertNotIn(new, dict(w.profiles.entries()))
                self.assertIn(copy, dict(w.profiles.entries()))
            finally:
                w.close()
                app.processEvents()

    def test_live_switch_reuses_indexes_and_cancels_previous_answer(self):
        app = QApplication.instance() or QApplication([])

        def until(condition):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                app.processEvents()
                if condition():
                    return
                time.sleep(0.005)
            self.fail("Timed out waiting for profile or desktop response")

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"INSTANT_INTERVIEW_HOME": folder}),
        ):
            w = Window()
            w.show()
            w.overlay.show()
            try:
                navigation = next(
                    k for k, n in w.profiles.entries() if n == "Navigation"
                )
                w.engine.call(w.engine.submit, "What is a lifeboat?")
                until(lambda: w.source == "prepared" and bool(w.answer))
                old_answer = w.answer
                started = []
                stopped = []

                async def pending(*args):
                    started.append(True)
                    try:
                        await asyncio.sleep(30)
                    finally:
                        stopped.append(True)

                with (
                    patch("app.engine.api_key", return_value="test"),
                    patch.object(w.engine.cloud, "generate", pending),
                ):
                    w.changed("cloud_text", True)
                    w.engine.call(w.engine.submit, "Describe a new training scenario.")
                    until(lambda: bool(started))
                    w.profile_picker.setCurrentIndex(
                        w.profile_picker.findData(navigation)
                    )
                    until(lambda: w.profile_key == navigation and not w.profile_busy)
                self.assertTrue(stopped)
                self.assertEqual(w.transcript.rowCount(), 0)
                self.assertEqual(list(w.engine.recent), [])
                self.assertIs(w.kb, w.engine.kb)
                self.assertNotIn("lifeboat", w.kb.terms)
                w.changed("answer_language", "uk")
                w.kb.save_qa("What is a fix?", "Визначене місце судна.", "uk")
                w.engine.call(w.engine.submit, "What is a fix?")
                until(lambda: w.answer == "Визначене місце судна.")
                with (
                    patch("app.documents.derive", side_effect=AssertionError),
                    patch(
                        "app.knowledge.Encoder.vectors",
                        side_effect=AssertionError("reprocessed indexed content"),
                    ),
                ):
                    w.switch_profile(LEGACY)
                    until(lambda: w.profile_key == LEGACY and not w.profile_busy)
                    self.assertEqual(w.s.answer_language, "auto")
                    self.assertEqual(w.engine.recent[-1][1], old_answer)
                    self.assertFalse(
                        w.kb.rows("SELECT * FROM qa WHERE q='What is a fix?'")
                    )
                    w.switch_profile(navigation)
                    until(lambda: w.profile_key == navigation and not w.profile_busy)
                    self.assertEqual(w.engine.recent[-1][2], "uk")
                    self.assertEqual(w.s.answer_language, "uk")
                w.profiles.delete(LEGACY)
                self.assertFalse(w.profiles.path(LEGACY).exists())
                self.assertFalse(any(key == LEGACY for key, _ in w.profiles.entries()))
            finally:
                w.close()
                app.processEvents()
