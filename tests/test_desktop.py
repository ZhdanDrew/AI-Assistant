import asyncio
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from app.config import Settings
from app.conversation import Message
from app.ui import PAGES, Window


class DesktopTests(unittest.TestCase):
    def test_audio_activity_holds_the_previous_question_answer_pair(self):
        from app.audio import Speech

        w = self.w
        w.engine.call(w.engine.submit, "What is a lifeboat?")
        self.until(lambda: "survival craft" in w.answer)
        previous = w.current_gen
        w.engine.call(w.engine.speech_event, "speech", Speech(1, 1.0, 1.0))
        self.until(lambda: w.current_gen > previous)
        self.assertEqual(w.question, "What is a lifeboat?")
        self.assertIn("survival craft", w.answer)

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.env = patch.dict(os.environ, {"INSTANT_INTERVIEW_HOME": cls.folder.name})
        cls.env.start()
        cls.w = Window(Settings(accelerator="cpu"))
        cls.w.show()
        cls.w.overlay.show()

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        cls.app.processEvents()
        cls.env.stop()
        cls.folder.cleanup()

    def until(self, condition, timeout=8):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("Timed out waiting for desktop event")

    def test_pages_in_all_interface_languages(self):
        for lang in ("ru", "uk", "en"):
            self.w.changed("ui", lang)
            for index in range(len(PAGES)):
                self.w.nav.setCurrentRow(index)
                self.app.processEvents()
                self.assertIsNotNone(self.w.panel)
        self.w.nav.setCurrentRow(0)

    def test_translucent_background_opaque_text(self):
        overlay = self.w.overlay
        overlay.s.layout = "minimal"
        overlay.s.opacity = 40
        overlay.config()
        model = self.w.transcript
        m = Message(
            9000, 2**62, "Subject", "en", answer="Maritime English", painted=True
        )
        model.add(m)
        self.assertIn(
            "Subject",
            overlay.chat.delegate.document(model.index(model.row(m.key))).toPlainText(),
        )
        overlay.chat.bottom()
        self.app.processEvents()
        image = overlay.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
        import numpy as np

        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(
            image.height(), image.width(), 4
        )
        self.assertTrue(np.any((pixels[:, :, 3] >= 99) & (pixels[:, :, 3] <= 105)))
        self.assertTrue(
            np.any((pixels[:, :, 3] == 255) & (pixels[:, :, :3].min(axis=2) > 240))
        )
        self.assertTrue(overlay.testAttribute(Qt.WA_TranslucentBackground))
        self.assertEqual(
            overlay.chat.delegate.document(model.index(model.row(m.key)))
            .defaultFont()
            .pixelSize(),
            26,
        )
        model.retract(m.key)
        self.assertGreater(
            overlay.geometry()
            .intersected(self.app.primaryScreen().availableGeometry())
            .width(),
            200,
        )

    def test_manual_submission_through_widgets(self):
        self.w.nav.setCurrentRow(0)
        self.w.manual.setText("Як перекладається muster station?")
        self.w.manual.returnPressed.emit()
        self.until(
            lambda: (
                self.w.answer == "Місце збору за тривогою"
                and self.w.last_latency is not None
            )
        )
        self.assertEqual(self.w.source, "dictionary")
        self.assertEqual(self.w.transcript.entries[-1].answer, self.w.answer)
        self.assertFalse(self.w.ledger.rows())
        self.w.engine.call(
            self.w.engine.submit, "What are five obscure parts of the engine?"
        )
        self.until(lambda: "obscure" in self.w.question)
        self.assertFalse(self.w.answer)

    def test_new_question_during_stream_keeps_both_answers(self):
        w = self.w
        started = []
        stopped = []
        released = asyncio.Event()

        async def slow(s, key, q, intent, history, passages, delta, mark, mode, on_web):
            started.append(q)
            delta("Old fragment")
            try:
                await released.wait()
                delta(" completed.")
            finally:
                stopped.append(True)

        with (
            patch("app.engine.api_key", return_value="fixture"),
            patch.object(w.engine.cloud, "generate", slow),
        ):
            w.s.cloud_text = True
            w.engine.call(w.engine.submit, "Explain an unseen topic about time.")
            self.until(lambda: bool(started))
            w.engine.call(w.engine.submit, "What is a lifeboat?")
            self.until(lambda: w.source == "prepared" and "survival craft" in w.answer)
            self.assertNotIn("Old", w.answer)
            self.assertFalse(stopped)
            w.engine.call(released.set)
            self.until(
                lambda: w.transcript.entries[-2].answer == "Old fragment completed."
            )
            self.assertIn("survival craft", w.transcript.entries[-1].answer)
            w.s.cloud_text = False

    def test_web_source_toggle_keeps_clickable_citations_and_drops_stale_events(self):
        w = self.w
        w.nav.setCurrentRow(0)
        gen = w.current_gen
        w.event_in("reset", gen)
        w.event_in("question", (gen, "Which notice?", "en", time.perf_counter(), 293))
        w.event_in("delta", (gen, "One & two.", "general", ""))
        citation = {
            "end_index": 10,
            "url": "https://example.org/notice",
            "title": "Port <notice>",
        }
        w.event_in("web", (gen, [citation], 0))
        self.assertEqual(w.source, "web")
        doc = w.overlay.chat.delegate.document(w.transcript.index(0))
        self.assertIn("Port &lt;notice&gt;", doc.toHtml())
        w.changed("show_sources", False)
        self.assertNotIn(w.t("Web Search"), w.source_text())
        self.assertIn(
            'href="https://example.org/notice"',
            w.chat.delegate.document(w.transcript.index(0)).toHtml(),
        )
        self.assertEqual(w.answer, "One & two.")
        w.event_in("reset", gen + 1)
        w.event_in("web", (gen, [citation], 0))
        self.assertFalse(w.citations)
        self.assertEqual(w.transcript.rowCount(), 0)
        w.changed("show_sources", True)
