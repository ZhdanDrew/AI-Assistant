import json
import unittest
from unittest.mock import Mock, patch

import httpx

from app.billing import WEB_SEARCH_USD, Ledger, price
from app.cloud import Cloud
from app.config import Settings
from app.engine import Engine
from app.knowledge import Library
from app.models import locate


def frame(event):
    return ("data: " + json.dumps(event) + "\n\n").encode()


def token(text):
    return {"type": "response.output_text.delta", "delta": text}


def completed(output=()):
    return {
        "type": "response.completed",
        "response": {
            "usage": {"input_tokens": 50, "output_tokens": 12},
            "output": list(output),
        },
    }


def stream(*events):
    return httpx.Response(200, content=b"".join(map(frame, events)))


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(cloud_text=True, subject="Course")
        self.kb = Library(":memory:", maritime=False)
        self.ledger = Ledger(":memory:")
        self.addCleanup(self.kb.db.close)
        self.addCleanup(self.ledger.db.close)
        self.requests = []
        self.events = []
        self.response = lambda: stream(token("An answer."), completed())

        def handle(request):
            self.requests.append(json.loads(request.content))
            return self.response()

        cloud = Cloud(self.ledger, httpx.MockTransport(handle))
        with patch("app.engine.Cloud", return_value=cloud):
            self.engine = Engine(
                self.settings,
                self.kb,
                self.ledger,
                lambda k, v: self.events.append((k, v)),
            )
        self.addCleanup(self.engine.close)
        self.key = self.enterContext(patch("app.engine.api_key", return_value="test"))

    def ask(self, text):
        async def run():
            self.engine.submit(text)
            await self.engine.answer_task

        self.events.clear()
        self.engine.request(run()).result(timeout=10)
        return "".join(v[1] for kind, v in self.events if kind == "delta")

    def index(self, text):
        with patch("app.knowledge.locate", return_value=None):
            self.kb.index("Lecture", "lesson", "Course", [("p. 2", text)])

    def test_empty_profile_streams_without_retrieval_or_verification_roundtrip(self):
        events = self.events

        class Live(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield frame(token("Safety prevents accidents. "))
                assert any(kind == "delta" for kind, _ in events)
                yield frame(token("Security protects against deliberate threats."))
                yield frame(completed())

        self.response = lambda: httpx.Response(200, stream=Live())
        with (
            patch.object(self.kb, "retrieve", side_effect=AssertionError),
            patch.object(self.kb, "search", side_effect=AssertionError),
        ):
            self.engine.request(self.engine.preview("What is safety?")).result(5)
            answer = self.ask(
                "What is the difference between safety and security on board a ship?"
            )
        self.assertIn("Security protects", answer)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(
            json.loads(self.requests[0]["input"])["reference_passages"], []
        )
        self.assertEqual(
            self.kb.rows("SELECT source FROM history"), [{"source": "general"}]
        )
        self.assertFalse(any(kind == "web" for kind, _ in self.events))

    def test_irrelevant_materials_and_language_of_translation(self):
        self.index("The ship kitchen serves bread and fruit.")
        for question, language, answer in [
            ("What is the past tense of swim?", "English", "Swam."),
            ("Translate good evening into Ukrainian.", "Ukrainian", "Добрий вечір."),
            ("Переклади good evening на русский.", "Russian", "Добрый вечер."),
            (
                "What is the difference between safety and security on board a ship?",
                "English",
                "Safety concerns accidents. Security concerns intentional harm.",
            ),
        ]:
            with self.subTest(question=question):
                self.response = lambda answer=answer: stream(token(answer), completed())
                before = len(self.requests)
                self.assertEqual(self.ask(question), answer)
                self.assertEqual(len(self.requests), before + 1)
                body = json.loads(self.requests[-1]["input"])
                self.assertEqual(
                    (body["language"], body["reference_passages"]), (language, [])
                )
                self.assertEqual(self.events[-1][0], "answer_done")

    @unittest.skipUnless(locate("multilingual-e5-small"), "install multilingual E5")
    def test_irrelevant_semantic_neighbor_and_shared_embedding(self):
        self.kb.index(
            "Galley",
            "galley",
            "",
            [
                (
                    "p. 1",
                    "The ship kitchen serves bread and fruit. The cooks prepare fresh meals each morning.",
                )
            ],
        )
        self.kb.save_qa("Where does the cook work?", "In the galley.")
        with patch.object(
            self.kb.encoder, "vectors", wraps=self.kb.encoder.vectors
        ) as vectors:
            self.ask(
                "What is the difference between safety and security on board a ship?"
            )
            vectors.assert_called_once()
        self.assertEqual(
            json.loads(self.requests[0]["input"])["reference_passages"], []
        )

    def test_local_sources_take_priority(self):
        self.index("A galley is a kitchen on a ship.")
        self.kb.save_qa("What is a galley?", "The ship’s kitchen.")
        self.kb.save_term(("galley", "камбуз", "камбуз", "", "", ""))
        self.assertEqual(self.ask("What is a galley?"), "The ship’s kitchen.")
        self.assertEqual(self.ask("Translate galley into Ukrainian."), "Камбуз")
        self.assertEqual(self.requests, [])
        self.key.assert_not_called()
        self.response = lambda: stream(
            token("["), token("1] The kitchen."), completed()
        )
        self.assertEqual(self.ask("Describe the galley kitchen."), "The kitchen.")
        self.assertEqual(
            next(v[2:] for k, v in self.events if k == "delta"),
            ("grounded", "Lecture p. 2"),
        )

    def test_external_verification_single_request_and_metered_citation(self):
        item = {
            "type": "web_search_call",
            "id": "ws_fixture",
            "status": "completed",
            "action": {"type": "search"},
        }
        citation = {
            "type": "url_citation",
            "title": "Port notice",
            "url": "https://example.org/port",
            "end_index": 10,
        }
        message = {"type": "message", "content": [{"annotations": [citation]}]}
        self.response = lambda: stream(
            {"type": "response.output_item.done", "item": item},
            token("The notice is in force."),
            {"type": "response.output_text.annotation.added", "annotation": citation},
            completed([item, message]),
        )
        self.assertEqual(
            self.ask("Which port notice is in force today?"), "The notice is in force."
        )
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["max_tool_calls"], 1)
        self.assertEqual([v[1] for k, v in self.events if k == "web"][-1], [citation])
        self.assertEqual(self.kb.rows("SELECT source FROM history")[0]["source"], "web")
        self.assertAlmostEqual(
            self.ledger.totals()[0],
            WEB_SEARCH_USD + price(self.settings.model, 50, 0, 12),
        )

    def test_failed_web_verification_keeps_supported_partial_answer(self):
        failed = {"type": "web_search_call", "id": "ws_fixture", "status": "failed"}
        self.response = lambda: stream(
            {"type": "response.output_item.done", "item": failed},
            token(
                "The harbour master issues the notice. I could not verify today's restriction."
            ),
            completed([failed]),
        )
        self.assertIn(
            "could not verify", self.ask("What harbour restriction applies today?")
        )
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(any(kind == "web" for kind, _ in self.events))
        self.assertEqual(
            self.kb.rows("SELECT source FROM history")[0]["source"], "general"
        )
        self.assertAlmostEqual(
            self.ledger.totals()[0], price(self.settings.model, 50, 0, 12)
        )

    def test_budget_allows_direct_answer_when_search_does_not_fit(self):
        self.settings.session_limit = 0.009
        self.assertEqual(self.ask("What is a verb?"), "An answer.")
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn("tools", self.requests[0])
        self.assertIn("verification is unavailable", self.requests[0]["instructions"])

    def test_unavailable_search_recovers_without_repeating_tool_request(self):
        self.response = Mock(
            side_effect=[
                httpx.Response(
                    400,
                    json={
                        "error": {"param": "tools", "message": "web_search unsupported"}
                    },
                ),
                stream(
                    token("I can explain the rule. Today's update is unverified."),
                    completed(),
                ),
                stream(token("A noun names a person, place or thing."), completed()),
            ]
        )
        self.assertIn("unverified", self.ask("What changed in today's rules?"))
        self.ask("What is a noun?")
        self.assertEqual(["tools" in b for b in self.requests], [True, False, False])
        self.assertFalse(any(k == "web" for k, _ in self.events))

    def test_internet_failure_uses_relevant_excerpt_and_releases_unused_reservation(
        self,
    ):
        self.index("A galley is a kitchen on a ship.")
        self.response = Mock(side_effect=httpx.ConnectError("offline"))
        self.ask("Describe the galley kitchen.")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.ledger.totals()[0], 0)
        self.assertTrue(
            any(k == "excerpt" and "galley" in v[1]["text"] for k, v in self.events)
        )
        self.assertTrue(
            any(
                k == "unavailable" and v[1] == "connection_failed"
                for k, v in self.events
            )
        )
        self.ask("Explain lunar eclipses.")
        self.assertFalse(any(k == "excerpt" for k, _ in self.events))

    def test_api_denial_and_interruption_do_not_restart_an_answer(self):
        self.response = lambda: httpx.Response(401)
        self.assertEqual(self.ask("What is a solar eclipse?"), "")
        self.assertEqual(len(self.requests), 1)
        self.assertIn(
            ("unavailable", (self.engine.generation, "OpenAI HTTP 401")), self.events
        )
        self.response = lambda: stream(token("The Moon passes between"))
        self.assertEqual(
            self.ask("What is a solar eclipse?"), "The Moon passes between"
        )
        self.assertEqual(len(self.requests), 2)
        self.assertIn(
            ("unavailable", (self.engine.generation, "stream_interrupted")), self.events
        )

    def test_offline_and_missing_key_do_not_transmit(self):
        self.key.return_value = ""
        self.ask("What is a noun?")
        self.assertIn(("unavailable", (self.engine.generation, "no_key")), self.events)
        self.settings.performance = "offline"
        self.ask("What is a noun?")
        self.assertIn(
            ("unavailable", (self.engine.generation, "offline_answer")), self.events
        )
        self.assertFalse(self.requests)
