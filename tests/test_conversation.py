import asyncio
import json
import os
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent, QWindow
from PySide6.QtWidgets import QApplication, QMessageBox

from app.audio import Capture, Speech
from app.billing import Ledger
from app.cloud import Cloud
from app.config import Settings
from app.language import parse
from app.overlay import Overlay
from app.speech import Listener, Realtime
from app.ui import Window


class ConversationDesktopTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        folder = self.enterContext(
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        )
        self.enterContext(patch.dict(os.environ, {"INSTANT_INTERVIEW_HOME": folder}))
        self.w = Window(Settings(accelerator="cpu"))
        self.w.show()
        self.w.overlay.show()
        self.addCleanup(self.close_window)
        self.app.processEvents()

    def close_window(self):
        self.w.close()
        self.app.processEvents()

    def until(self, fn, timeout=8):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            self.app.processEvents()
            if fn():
                return
            time.sleep(0.005)
        self.fail("Desktop condition timed out")

    def test_drag_every_edge_and_corner_and_restore_appearance(self):
        w = self.w
        overlay = w.overlay
        self.assertEqual(len(overlay.handles), 8)

        def drag(handle, offset):
            point = handle.rect().center()
            global_point = handle.mapToGlobal(point)
            for kind, shift in [
                (QEvent.MouseButtonPress, QPoint()),
                (QEvent.MouseMove, offset),
                (QEvent.MouseButtonRelease, offset),
            ]:
                event = QMouseEvent(
                    kind,
                    QPointF(point + shift),
                    QPointF(global_point + shift),
                    Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton,
                    Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton,
                    Qt.NoModifier,
                )
                QApplication.sendEvent(handle, event)
            self.app.processEvents()

        with (
            patch.object(QWindow, "startSystemResize", return_value=False),
            patch.object(QWindow, "startSystemMove", return_value=False),
        ):
            for edge, handle in overlay.handles.items():
                before = overlay.geometry()
                drag(handle, QPoint(9, 7))
                current = overlay.geometry()
                self.assertEqual(
                    current.left() - before.left(), 9 if edge & Qt.LeftEdge else 0
                )
                self.assertEqual(
                    current.right() - before.right(), 9 if edge & Qt.RightEdge else 0
                )
                self.assertEqual(
                    current.top() - before.top(), 7 if edge & Qt.TopEdge else 0
                )
                self.assertEqual(
                    current.bottom() - before.bottom(), 7 if edge & Qt.BottomEdge else 0
                )
            before = overlay.geometry()
            drag(overlay.title_drag, QPoint(11, 12))
            self.assertEqual(overlay.geometry(), before.translated(11, 12))
        for opacity in (100, 0):
            w.changed("opacity", opacity)
            self.assertEqual(overlay.s.opacity, opacity)
        w.changed("font_size", 32)
        g = overlay.geometry()
        self.until(
            lambda: Settings.load().geometry == [g.x(), g.y(), g.width(), g.height()]
        )
        self.assertEqual((Settings.load().font_size, Settings.load().opacity), (32, 0))
        w.close()
        self.w = Window()
        self.assertEqual(self.w.overlay.geometry(), g)

    def test_review_position_stays_put_and_latest_button_resumes_following(self):
        w = self.w

        def add(i):
            w.event_in("question", (i, f"Question {i}?", "en", 0, i))
            w.event_in(
                "delta", (i, ("Wrapped line of answer. " * 15) + str(i), "general", "")
            )

        for i in range(1, 51):
            add(i)
        view = w.overlay.chat
        bar = view.list.verticalScrollBar()
        self.until(lambda: bar.maximum() > 400 and bar.value() == bar.maximum())
        bar.setValue(bar.maximum() // 3)
        value = bar.value()
        self.assertTrue(view.latest.isVisible())
        add(51)
        w.event_in("delta", (51, " Additional text.", "general", ""))
        self.app.processEvents()
        self.assertEqual(value, bar.value())
        view.latest.click()
        add(52)
        self.until(lambda: bar.value() == bar.maximum() and not view.latest.isVisible())
        self.assertEqual(w.transcript.entries[0].question, "Question 1?")
        self.assertEqual(w.transcript.entries[-1].question, "Question 52?")
        narrow = view.delegate.document(w.transcript.index(0)).size().height()
        w.overlay.resize(350, 200)
        self.until(
            lambda: (
                view.delegate.document(w.transcript.index(0)).size().height() > narrow
            )
        )

    def test_restore_on_secondary_screen_and_recover_after_unplug(self):
        primary, left = Mock(), Mock()
        primary.availableGeometry.return_value = QRect(0, 0, 1280, 720)
        left.availableGeometry.return_value = QRect(-1600, -120, 1600, 900)
        saved = QRect(-500, 60, 340, 170)
        settings = Settings(geometry=list(saved.getRect()))
        with patch.object(QApplication, "primaryScreen", return_value=primary):
            for connected, expected in (
                ([primary, left], saved.topLeft()),
                ([primary], QPoint(0, 0)),
            ):
                with patch.object(QApplication, "screens", return_value=connected):
                    overlay = Overlay(settings, self.w.transcript)
                    self.assertEqual(overlay.geometry().topLeft(), expected)
                    self.assertEqual(overlay.size(), saved.size())
                    overlay.close()

    def test_session_only_history_survives_switch_until_exit(self):
        w = self.w
        first = w.profile_key
        second = w.profiles.create("Another subject")
        w.changed("save_history", False)
        w.engine.call(w.engine.submit, "What is a lifeboat?")
        self.until(lambda: "survival craft" in w.answer)
        w.switch_profile(second)
        self.until(lambda: w.profile_key == second and not w.profile_busy)
        self.assertFalse(w.transcript.entries)
        w.switch_profile(first)
        self.until(lambda: w.profile_key == first and not w.profile_busy)
        self.assertIn("survival craft", w.answer)
        self.assertEqual(len(w.transcript.entries), 1)
        self.assertFalse(w.kb.rows("SELECT id FROM history"))
        w.close()
        self.w = Window()
        self.assertFalse(self.w.transcript.entries)

    def test_listening_and_resize_during_two_overlapping_answers(self):
        w = self.w
        started, second, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        sessions = []
        slow_question = "Explain a new training exercise."

        async def slow(s, key, q, intent, history, passages, delta, *rest):
            delta("First")
            started.set()
            await release.wait()
            delta(" answer.")

        async def record(listener, wav=None):
            sessions.append(listener)
            for n, q in enumerate([slow_question, "What is a lifeboat?"], 1):
                stamp = time.perf_counter()
                t = Speech(n, stamp - 1, stamp, stamp)
                listener.events("speech", t)
                listener.transcript(t, q, True, "en")
                if n == 1:
                    await started.wait()
                else:
                    second.set()
            await asyncio.Event().wait()

        self.enterContext(patch.object(Listener, "run", record))
        self.enterContext(patch.object(w.engine.cloud, "generate", slow))
        self.enterContext(patch("app.engine.api_key", return_value="fixture"))
        w.changed("cloud_text", True)
        w.listen()
        self.until(lambda: second.is_set() and "survival craft" in w.answer)
        w.overlay.resize(400, 170)
        w.overlay.chat.list.scrollToTop()
        w.changed("font_size", 34)
        self.assertTrue(w.listening)
        self.assertEqual(len(sessions), 1)
        self.assertEqual(w.transcript.entries[-2].answer, "First")
        w.engine.call(release.set)
        self.until(lambda: w.transcript.entries[-2].answer == "First answer.")
        w.listen()
        self.until(lambda: not w.listening)
        self.assertEqual(len(w.transcript.entries), 2)
        self.assertEqual(
            [r["q"] for r in w.kb.rows("SELECT q FROM history ORDER BY id")],
            [slow_question, "What is a lifeboat?"],
        )

    def test_corrected_partial_and_repeated_final_create_one_entry(self):
        w = self.w
        t = Speech(1, 1, 2, 0)

        def spoken():
            w.engine.speech_event("speech", t)
            w.engine.speech_event("partial", (t, "What is a lifeboat?", "en"))
            t.endpoint = 2.28
            w.engine.speech_event("endpoint", t)

        w.engine.call(spoken)
        self.until(lambda: "survival craft" in w.answer)
        before = w.transcript.entries[0]
        final = (t, "What is the plural of person?", "en")
        w.engine.call(w.engine.speech_event, "final", final)
        w.engine.call(w.engine.speech_event, "final", final)
        self.until(lambda: w.answer == "People.")
        self.assertEqual(len(w.transcript.entries), 1)
        self.assertEqual(w.transcript.entries[0].key, before.key)
        self.assertNotEqual(w.transcript.entries[0].response, before.response)
        w.event_in("delta", (before.response, "stale fragment", "general", ""))
        self.assertEqual(w.answer, "People.")
        self.until(
            lambda: (
                w.kb.rows("SELECT q,a FROM history")
                == [{"q": final[1], "a": "People."}]
            )
        )

    def test_out_of_order_finals_stay_in_speech_order_and_restore_on_restart(self):
        w = self.w

        def spoken():
            a, b = Speech(1, 1, 2, 2.3), Speech(2, 3, 4, 4.3)
            for t in (a, b):
                w.engine.speech_event("speech", t)
            for t, q in [
                (b, "What is the plural of person?"),
                (a, "What is a lifeboat?"),
            ]:
                w.engine.speech_event("final", (t, q, "en"))

        w.engine.call(spoken)
        self.until(
            lambda: (
                len(w.transcript.entries) == 2
                and all(m.answer for m in w.transcript.entries)
            )
        )
        order = [m.question for m in w.transcript.entries]
        self.assertEqual(
            order, ["What is a lifeboat?", "What is the plural of person?"]
        )
        w.close()
        self.w = Window()
        self.assertEqual([m.question for m in self.w.transcript.entries], order)
        self.assertEqual((self.w.question, self.w.answer), (order[-1], "People."))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.w.clear_conversation()
        self.until(
            lambda: (
                not self.w.transcript.entries
                and not self.w.kb.rows("SELECT id FROM history")
            )
        )

    def test_short_confirmation_after_vad_split_keeps_the_subject(self):
        engine = self.w.engine
        pairs = (
            ("The Earth moves with us.", "Doesn't it?"),
            ("Судно следует на восток.", "Не так ли?"),
            ("Ми рухаємося разом із Землею.", "Чи не так?"),
        )
        for n, (statement, tag) in enumerate(pairs):
            with self.subTest(tag=tag):
                first = Speech(2 * n + 1, n * 5, n * 5 + 1, n * 5 + 1.4)
                last = Speech(2 * n + 2, n * 5 + 1.36, n * 5 + 2, n * 5 + 2.3)
                q = statement + " " + tag
                self.w.kb.save_qa(q, "Confirmed.")
                for turn, words in ((first, statement), (last, tag)):
                    engine.call(engine.speech_event, "speech", turn)
                    engine.call(engine.speech_event, "final", (turn, words, ""))
                self.until(
                    lambda: self.w.question == q and self.w.answer == "Confirmed."
                )
        self.assertEqual(len(self.w.transcript.entries), len(pairs))
        first = Speech(7, 17, 18, 18.3)
        second = Speech(8, 18.4, 19.4, 19.8)
        for turn, words in (
            (first, "Here is the next subject."),
            (second, "What is a lifeboat?"),
        ):
            engine.call(engine.speech_event, "speech", turn)
            engine.call(engine.speech_event, "final", (turn, words, "en"))
        self.until(
            lambda: (
                self.w.question == "What is a lifeboat?"
                and "survival craft" in self.w.answer
            )
        )

    def test_overload_drains_without_losing_questions(self):
        w = self.w
        gate = asyncio.Event()
        count = peak = 0

        async def reply(s, key, q, intent, history, passages, delta, *rest):
            nonlocal count, peak
            count += 1
            peak = max(count, peak)
            await gate.wait()
            delta(q)
            count -= 1

        self.enterContext(patch.object(w.engine.cloud, "generate", reply))
        self.enterContext(patch("app.engine.api_key", return_value="fixture"))
        w.changed("cloud_text", True)

        def burst():
            for n in range(45):
                w.engine.submit(f"Give a study example numbered {n}.")

        w.engine.call(burst)
        self.until(lambda: len(w.transcript.entries) == 45 and peak == 4)
        self.assertLessEqual(len(w.engine.jobs), 36)
        w.engine.call(gate.set)
        self.until(
            lambda: all(m.answer == m.question for m in w.transcript.entries), 15
        )
        self.assertEqual(peak, 4)
        self.assertEqual(len({m.response for m in w.transcript.entries}), 45)


class ContinuousRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_buffer_after_websocket_failure_without_local_model(self):
        events, connections, commits = [], [], []
        settings = Settings(cloud_audio=True, input_language="en")

        async def open_link(link):
            connections.append(link)

        async def append(link, turn, raw, ended):
            if link is connections[0]:
                raise ConnectionError("test disconnect")
            if ended:
                commits.append((turn.serial, len(raw)))
                link.transcript(turn, "What is a lifeboat?", True, "en")

        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "three.wav"
            with (
                wave.open("benchmarks/audio/en_clear.wav", "rb") as src,
                wave.open(str(wav), "wb") as out,
            ):
                out.setparams(src.getparams())
                clip = src.readframes(src.getnframes())
                for _ in range(3):
                    out.writeframes(clip)
                    out.writeframes(bytes(src.getframerate() * 2))
            with (
                patch("app.speech.locate", return_value=None),
                patch.object(Realtime, "open", open_link),
                patch.object(Realtime, "append", append),
            ):
                listener = Listener(
                    settings, "fixture", None, None, lambda k, v: events.append((k, v))
                )
                await listener.run(wav)
        self.assertEqual(len(connections), 2)
        self.assertEqual([v[0].serial for k, v in events if k == "final"], [1, 2, 3])
        self.assertEqual(len(commits), 3)
        self.assertGreater(commits[0][1], 10000)
        self.assertEqual([v[1:] for k, v in events if k == "capture_stats"], [(0, 0)])

    async def test_timeout_and_rate_limit_before_first_token_recover(self):
        ledger = Ledger(":memory:")
        self.addCleanup(ledger.db.close)
        s = Settings(fallback=Settings.model)
        for fail in (
            httpx.ReadTimeout("test timeout"),
            httpx.Response(429, headers={"Retry-After": "0"}),
        ):
            ok = httpx.Response(
                200,
                text='data: {"type":"response.output_text.delta","delta":"Recovered"}\n\ndata: {"type":"response.completed","response":{"usage":{"input_tokens":2,"output_tokens":1}}}\n\n',
            )
            handler = Mock(side_effect=[fail, ok])
            cloud = Cloud(ledger, httpx.MockTransport(handler))
            self.addAsyncCleanup(cloud.client.aclose)
            parts = []
            await cloud.stream(
                s, "fixture", "practice", {}, parts.append, lambda _: None
            )
            self.assertEqual(parts, ["Recovered"])
            self.assertEqual(handler.call_count, 2)

    async def test_audio_device_recovers_and_commands_are_detected(self):
        messages = []
        cap = Capture(Settings(), messages.append)
        attempts = []

        def device():
            attempts.append(True)
            if len(attempts) == 1:
                raise OSError("device unplugged")
            cap.status("capture_ready")
            cap.stop.set()

        with patch.object(cap, "device", device):
            await asyncio.to_thread(cap.run)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(messages[-1], "capture_ready")
        for text in (
            "Now calculate the distance",
            "Так, вычисли среднее значение",
            "Обчисли середню швидкість",
        ):
            self.assertTrue(parse(text, Settings()).question, text)
