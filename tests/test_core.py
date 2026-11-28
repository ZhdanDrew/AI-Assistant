import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from app.billing import Ledger, Limit, price
from app.config import Settings, api_key, save_key
from app.knowledge import Library
from app.language import norm, parse


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.s = Settings()
        self.k = Library(":memory:")
        self.addCleanup(self.k.db.close)

    def test_complete_labeled_dataset(self):
        rows = [
            json.loads(l)
            for l in Path("benchmarks/questions.jsonl").read_text("utf-8").splitlines()
        ]
        self.assertEqual(len({r["question"] for r in rows}), 150)
        for r in rows:
            with self.subTest(id=r["id"]):
                intent = parse(r["question"], self.s)
                self.assertTrue(intent.question)
                self.assertEqual(intent.target, r["target"])
                if "translation" in r:
                    self.assertEqual(
                        norm(self.k.instant(r["question"], intent)[0]),
                        norm(r["translation"]),
                    )

    def test_declarative_speech(self):
        for q in (
            "The ship arrived in port.",
            "Судно пришло в порт.",
            "Судно прибуло в порт.",
        ):
            self.assertFalse(parse(q, self.s).question)

    def test_no_wrong_local_answers(self):
        for q in (
            "What is not a lifeboat?",
            "Why is the bow different from the stern?",
            "What is a 15 metre lifeboat?",
            "What is the difference between port and security?",
        ):
            self.assertIsNone(self.k.instant(q, parse(q, self.s)))

    def test_explicit_and_followup_priority(self):
        self.s.answer_language = "ru"
        self.assertEqual(
            parse("Translate watchkeeping into Ukrainian.", self.s).target, "uk"
        )
        self.s.answer_language = "auto"
        self.assertEqual(parse("Why?", self.s, "uk").target, "uk")
        self.assertEqual(
            parse("Расскажи, что такое risk assessment.", self.s).target, "en"
        )

    def test_grammar_abbreviations_and_subject(self):
        for q, a in [
            ("Расшифруй SOLAS.", "International Convention"),
            ("Что такое risk assessment?", "A risk assessment"),
            ("Как будет множественное число от person?", "People."),
            ("Як англійською буде рятувальний жилет?", "Lifejacket"),
        ]:
            self.assertTrue(self.k.instant(q, parse(q, self.s))[0].startswith(a))
        self.s.answer_language = "uk"
        self.assertIsNone(
            self.k.instant("What is a lifeboat?", parse("What is a lifeboat?", self.s))
        )

    def test_dictionary_edit_precedence(self):
        self.k.save_term(
            ("watchkeeping", "учебная вахта", "навчальна вахта", "", "", "")
        )
        t = "Як перекладається watchkeeping?"
        self.assertEqual(self.k.instant(t, parse(t, self.s))[0], "Навчальна вахта")
        self.k.change("UPDATE docs SET enabled=0 WHERE id=2")
        self.assertEqual(self.k.instant(t, parse(t, self.s))[0], "Несення вахти")

    def test_history_retention(self):
        self.k.history("q", "a", "prepared", "en", 4)
        self.assertEqual(len(self.k.rows("SELECT * FROM history")), 1)
        self.k.prune(0)
        self.assertFalse(self.k.rows("SELECT * FROM history"))


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger(":memory:")
        self.addCleanup(self.ledger.db.close)

    def test_prices_with_cache_and_fast(self):
        self.assertAlmostEqual(
            price("gpt-5.4-mini", 1000000, 500000, 1000000), 0.375 + 0.0375 + 4.5
        )
        self.assertAlmostEqual(price("gpt-5.4", 0, 0, 1000000, "priority"), 30)

    def test_concurrent_reservations(self):
        s = Settings(session_limit=0.1)

        def attempt(_):
            try:
                return self.ledger.reserve(s, "generation", s.model, 0.025)
            except Limit:
                return None

        with ThreadPoolExecutor(8) as ex:
            ids = [i for i in ex.map(attempt, range(8)) if i is not None]
        self.assertEqual(len(ids), 4)
        self.ledger.settle(ids[0], 0)
        self.assertAlmostEqual(self.ledger.totals()[0], 0.075)
        self.assertIsNotNone(attempt(0))

    def test_new_session_retains_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Ledger(Path(tmp) / "ledger")
            a.reserve(Settings(), "generation", "gpt-5.4", 0.8)
            a.db.close()
            b = Ledger(Path(tmp) / "ledger")
            self.assertEqual(b.totals(), (0, 0.8, 0.8))
            b.db.close()


class SettingsTests(unittest.TestCase):
    def test_settings_and_encrypted_secret(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "INSTANT_INTERVIEW_HOME": tmp,
                    "OPENAI_API_KEY": "environment-fixture",
                },
            ),
        ):
            s = Settings(ui="uk", opacity=17)
            s.save()
            self.assertEqual(Settings.load(), s)
            save_key("fictional-credential-for-unit-test")
            self.assertEqual(api_key(), "fictional-credential-for-unit-test")
            self.assertNotIn(b"fictional", (Path(tmp) / "credential.bin").read_bytes())
            self.assertNotIn(
                "fictional", (Path(tmp) / "settings.json").read_text("utf-8")
            )
            save_key("")
            self.assertEqual(api_key(), "environment-fixture")
