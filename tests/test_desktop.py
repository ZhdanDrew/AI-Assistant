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
        overlay.answer.setText("Maritime English")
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
        self.assertEqual(overlay.answer.font().pixelSize(), 26)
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
        self.assertEqual(self.w.overlay.answer.text(), self.w.answer)
        self.assertFalse(self.w.ledger.rows())
        self.w.engine.call(
            self.w.engine.submit, "What are five obscure parts of the engine?"
        )
        self.until(lambda: "obscure" in self.w.question)
        self.assertFalse(self.w.answer)

    def test_superseded_answer_is_cancelled(self):
        w = self.w
        started = []
        stopped = []

        async def slow(s, key, q, intent, history, passages, delta, mark, mode):
            started.append(q)
            delta("Old fragment")
            try:
                await asyncio.sleep(10)
            finally:
                stopped.append(True)

        with (
            patch("app.engine.api_key", return_value="fixture"),
            patch.object(w.engine.cloud, "generate", slow),
        ):
            w.s.cloud_text = True
            w.s.general_answers = True
            w.engine.call(w.engine.submit, "Explain an unseen topic about time.")
            self.until(lambda: bool(started))
            w.engine.call(w.engine.submit, "What is a lifeboat?")
            self.until(
                lambda: (
                    bool(stopped)
                    and w.source == "prepared"
                    and "survival craft" in w.answer
                )
            )
            self.assertNotIn("Old", w.answer)
            w.s.cloud_text = False
            w.s.general_answers = False
