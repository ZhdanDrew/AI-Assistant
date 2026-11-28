import asyncio
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from .audio import input_devices
from .billing import Ledger
from .cloud import MODES
from .config import PROFILE_FIELDS, Settings, home
from .engine import Engine
from .hardware import hardware
from .i18n import SOURCES, tr
from .profiles import Profiles
from .profile_ui import ProfilePages
from .library_ui import LibraryView
from .overlay import Overlay
from .settings_ui import SettingsPages

PAGES = [
    "Practice",
    "Library",
    "Prepared answers",
    "Dictionary",
    "History",
    "Audio and language",
    "Models and API",
    "Overlay",
    "Performance and costs",
    "Shortcuts",
    "Exam profiles",
]
STYLE = """
QMainWindow,QDialog,QWidget#body {background:#10191f;color:#edf2f1}
QWidget {font-family:'Segoe UI';font-size:14px;color:#e7efec}
QFrame#rail {background:#142329;border-right:1px solid #2a3b41}
QLabel#brand {font-size:19px;font-weight:700;color:#f4fffc}
QLabel#heading {font-size:29px;font-weight:600}
QLabel#muted {color:#a1b7b8}
QLabel#reply {background:#192b30;border:1px solid #30484a;border-radius:9px;padding:18px;font-size:21px}
QListWidget {background:transparent;border:0;outline:0}
QListWidget::item {padding:9px 8px;color:#b7c8c8;border-radius:5px;margin:1px 0}
QListWidget::item:selected {background:#27423f;color:#8de3c8}
QPushButton {background:#24353c;border:1px solid #384c52;border-radius:5px;padding:7px 12px}
QPushButton:hover {background:#31474c}
QPushButton#primary {background:#85dec1;color:#0c2520;border-color:#85dec1;font-weight:600}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QKeySequenceEdit,QPlainTextEdit,QTableWidget {
background:#17252c;color:#e7efec;border:1px solid #364b52;border-radius:4px;padding:5px;
selection-background-color:#32625b;alternate-background-color:#1b2b31}
QComboBox QAbstractItemView,QMenu {background:#20333a}
QHeaderView::section {background:#24353b;color:#c7d7d4;padding:6px;border:0}
QScrollArea {background:transparent;border:0} QScrollArea>QWidget>QWidget {background:transparent}
QProgressBar {background:#263a3e;border:0;border-radius:3px;max-height:6px} QProgressBar::chunk {background:#79cfb3}
QStatusBar {background:#142329;color:#b8ccca}
"""


class Bus(QObject):
    event = Signal(str, object)


class Window(ProfilePages, SettingsPages, QMainWindow):
    def __init__(self, s=None):
        super().__init__()
        base = s or Settings.load()
        self.profiles = Profiles(home(), base)
        self.profile_key = self.profiles.active()
        self.profile_busy = False
        self.s = self.profiles.settings(self.profile_key, base)
        self.kb = self.profiles.open(self.profile_key, self.s)
        self.kb.prune(self.s.retention)
        self.ledger = Ledger(home() / "usage.sqlite")
        self.bus = Bus()
        self.bus.event.connect(self.event_in, Qt.QueuedConnection)
        self.engine = Engine(self.s, self.kb, self.ledger, self.bus.event.emit)
        self.overlay = Overlay(self.s)
        self.overlay.answer.painted.connect(self.did_paint)
        self.setWindowTitle("Instant Interview AI")
        self.resize(1050, 720)
        self.setMinimumSize(800, 550)
        self.setStyleSheet(STYLE)
        self.current_gen = 0
        self.listening = False
        self.question = self.answer = self.partial = self.source = self.detected = (
            self.ref
        ) = ""
        self.level = 0
        self.history_index = -1
        self.since = 0.0
        self.last_latency = None
        self.page = ""
        self.devices = []
        self.hardware = "…"
        self.shortcuts = []
        self.panel = None
        self.latest_metrics = {}
        self.usage_rows = []
        self.totals = (0, 0, 0)
        body = QWidget()
        body.setObjectName("body")
        self.setCentralWidget(body)
        outer = QHBoxLayout(body)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(211)
        sidebar = QVBoxLayout(rail)
        sidebar.setContentsMargins(14, 24, 14, 16)
        brand = QLabel("Instant Interview\nAI")
        brand.setObjectName("brand")
        sidebar.addWidget(brand)
        self.profile_picker = QComboBox()
        self.profile_picker.setAccessibleName(self.t("Exam profiles"))
        self.profile_picker.setToolTip(self.t("Exam profiles"))
        self.refresh_profiles()
        self.profile_picker.currentIndexChanged.connect(
            lambda i: self.switch_profile(self.profile_picker.itemData(i))
        )
        sidebar.addSpacing(10)
        sidebar.addWidget(self.profile_picker)
        sidebar.addSpacing(20)
        self.nav = QListWidget()
        self.nav.currentRowChanged.connect(self.render)
        sidebar.addWidget(self.nav)
        self.state = QLabel()
        self.state.setObjectName("muted")
        sidebar.addWidget(self.state)
        outer.addWidget(rail)
        self.mainbox = QVBoxLayout()
        outer.addLayout(self.mainbox, 1)
        self.mainbox.setContentsMargins(26, 20, 26, 18)
        self.rebuild_nav(0)
        self.bind()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(1500)
        self.engine.request(self.probe())

    def t(self, key):
        return tr(self.s, key)

    def status(self, key):
        self.statusBar().showMessage(self.t(key), 15000)

    def rebuild_nav(self, index):
        self.nav.blockSignals(True)
        self.nav.clear()
        self.nav.addItems([self.t(p) for p in PAGES])
        self.nav.setCurrentRow(index)
        self.nav.blockSignals(False)
        self.render(index)

    def button(self, text, fn, primary=False):
        b = QPushButton(self.t(text))
        if primary:
            b.setObjectName("primary")
        b.clicked.connect(lambda checked=False: fn())
        return b

    def label(self, text, muted=False):
        l = QLabel(self.t(text))
        l.setTextFormat(Qt.PlainText)
        l.setWordWrap(True)
        if muted:
            l.setObjectName("muted")
        return l

    def render(self, index):
        if index < 0:
            return
        if self.panel:
            self.mainbox.removeWidget(self.panel)
            self.panel.hide()
            self.panel.deleteLater()
        self.library_view = None
        self.page = PAGES[index]
        self.panel = QWidget()
        self.mainbox.addWidget(self.panel, 1)
        root = QVBoxLayout(self.panel)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        heading = self.label("Oral practice" if index == 0 else self.page)
        heading.setObjectName("heading")
        root.addWidget(heading)
        if index < 5:
            box = root
        else:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            content = QWidget()
            box = QVBoxLayout(content)
            box.setContentsMargins(0, 0, 10, 5)
            box.setSpacing(12)
            scroll.setWidget(content)
            root.addWidget(scroll)
        if index == 0:
            self.dashboard(box)
        elif index < 5:
            self.library_view = LibraryView(self, box, self.page)
        else:
            {
                5: self.audio_page,
                6: self.api_page,
                7: self.overlay_page,
                8: self.metrics_page,
                9: self.keys_page,
                10: self.profiles_page,
            }[index](box)
            box.addStretch()
        self.state.setText("●  " + self.t("Listening" if self.listening else "Ready"))

    def dashboard(self, box):
        row = QHBoxLayout()
        self.listen_button = self.button(
            "Stop listening" if self.listening else "Start listening", self.listen, True
        )
        row.addWidget(self.listen_button)
        row.addWidget(
            self.button(
                "Hide overlay" if self.overlay.isVisible() else "Show overlay",
                self.toggle_overlay,
            )
        )
        row.addWidget(self.button("Play a test WAV", self.wav))
        row.addStretch()
        box.addLayout(row)
        box.addWidget(
            self.label(
                "Start capture only with permission from everyone involved.", True
            )
        )
        self.meter = QProgressBar()
        self.meter.setTextVisible(False)
        self.meter.setValue(self.level)
        self.meter.setToolTip(self.t("Audio level"))
        box.addWidget(self.meter)
        box.addSpacing(5)
        box.addWidget(self.label("Current question", True))
        self.q_display = self.label(self.question or self.partial or "—")
        box.addWidget(self.q_display)
        self.a_display = self.label(self.answer or "…")
        self.a_display.setObjectName("reply")
        self.a_display.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.a_display.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.a_display)
        box.addWidget(sc, 1)
        self.source_display = self.label(self.source_text(), True)
        box.addWidget(self.source_display)
        self.setting(box, "Answer mode", "mode", list(MODES))
        row = QHBoxLayout()
        self.manual = QLineEdit()
        self.manual.setMaxLength(4000)
        self.manual.setPlaceholderText(self.t("Ask a practice question…"))
        self.manual.returnPressed.connect(self.manual_submit)
        row.addWidget(self.manual, 1)
        row.addWidget(self.button("Ask", self.manual_submit, True))
        box.addLayout(row)

    def changed(self, attr, value):
        if value == getattr(self.s, attr):
            return
        setattr(self.s, attr, value)
        if attr == "profile":
            self.s.model, self.s.effort, self.s.tokens = {
                "speed": ("gpt-5.6-luna", "none", 160),
                "balanced": ("gpt-5.4-mini", "none", 360),
                "accuracy": ("gpt-5.4", "low", 900),
            }[value]
        if attr == "performance":
            self.s.endpoint = {
                "speed": 220,
                "balanced": 280,
                "economy": 340,
                "offline": 280,
            }[value]
        if attr == "retention":
            self.kb.prune(value)
        if attr in {"cloud_text", "performance", "general_answers"}:
            self.engine.call(self.engine.clear)
        if self.listening and attr in {
            "device",
            "secondary",
            "vad",
            "suppress",
            "stt",
            "cloud_audio",
            "performance",
            "input_language",
            "speech_keywords",
            "accelerator",
            "local_model",
        }:
            self.engine.request(self.restart_audio())
        if attr in PROFILE_FIELDS:
            self.profiles.save(self.profile_key, self.s)
            if attr == "subject":
                self.refresh_profiles()
            if attr == "passage_threshold":
                self.kb.passage_threshold = value
        else:
            self.s.save(global_only=True)
        if attr == "ui":
            self.profile_picker.setAccessibleName(self.t("Exam profiles"))
            self.profile_picker.setToolTip(self.t("Exam profiles"))
            self.rebuild_nav(self.nav.currentRow())
        elif attr in {"profile", "performance"}:
            QTimer.singleShot(0, lambda: self.render(self.nav.currentRow()))
        self.overlay.config()
        self.overlay.activity(self.listening, self.level)

    async def restart_audio(self):
        if self.engine.listener:
            resume = self.engine.live_input
            await self.engine.listen()
            await asyncio.sleep(0)
            if resume and not self.engine.switching:
                await self.engine.listen()

    def shortcut(self, act):
        if self.profile_busy:
            return
        if act == "listen":
            self.listen()
        elif act == "clear":
            self.engine.call(self.engine.clear)
        elif act == "submit":
            self.manual_submit()
        elif act in ("short", "detail") and self.question:
            self.engine.call(
                self.engine.submit,
                self.question,
                "ultra" if act == "short" else "detailed",
            )
        elif act in ("prev", "next"):
            rows = self.kb.rows("SELECT * FROM history ORDER BY id DESC LIMIT 500")
            if rows:
                self.history_index = max(
                    0,
                    min(
                        len(rows) - 1, self.history_index + (1 if act == "prev" else -1)
                    ),
                )
                self.recall(rows[self.history_index])
        elif act == "mode":
            modes = list(MODES)
            self.changed("mode", modes[(modes.index(self.s.mode) + 1) % len(modes)])
        elif act == "top":
            self.changed("on_top", not self.s.on_top)
        elif act in ("brighter", "dimmer"):
            self.changed(
                "opacity",
                min(100, max(0, self.s.opacity + (5 if act == "brighter" else -5))),
            )
        elif act in ("larger", "smaller"):
            self.changed(
                "font_size",
                min(84, max(10, self.s.font_size + (2 if act == "larger" else -2))),
            )
        if act in ("mode", "top", "brighter", "dimmer", "larger", "smaller"):
            self.render(self.nav.currentRow())

    def manual_submit(self):
        text = self.manual.text().strip() if self.page == "Practice" else ""
        if self.page == "Practice":
            self.manual.clear()
        text = text or self.partial or self.question
        if text:
            self.engine.call(self.engine.submit, text)

    def recall(self, row):
        def show():
            gen = self.engine.invalidate()
            self.bus.event.emit("question", (gen, row["q"], row["lang"]))
            self.bus.event.emit("delta", (gen, row["a"], row["source"], ""))

        self.engine.call(show)

    def toggle_overlay(self):
        self.overlay.setVisible(not self.overlay.isVisible())
        self.render(self.nav.currentRow())

    def listen(self):
        if not self.listening:
            self.overlay.show()
        self.engine.request(self.engine.listen())

    def wav(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("Play a test WAV"), "", "PCM WAV (*.wav)"
        )
        if path and not self.listening:
            self.overlay.show()
            self.engine.request(self.engine.listen(path))

    def source_text(self):
        return "  ·  ".join(
            s
            for s in [
                self.detected.upper(),
                self.t(SOURCES.get(self.source, self.source)),
                self.ref,
                f"{self.last_latency:.0f} ms" if self.last_latency is not None else "",
            ]
            if s
        )

    def did_paint(self, gen, at):
        self.engine.call(self.engine.painted, gen, at)
        if gen == self.current_gen and self.since:
            self.last_latency = (at - self.since) * 1000
            self.overlay.footer.setText(self.source_text())

    def work(self, fn, *args):
        async def run():
            await asyncio.to_thread(fn, *args)
            self.bus.event.emit("library", None)
            self.bus.event.emit("status", "Done")

        self.status("Working…")
        self.engine.request(self.engine.library_work(run()))

    async def probe(self):
        hw, devices = await asyncio.gather(
            asyncio.to_thread(hardware), asyncio.to_thread(input_devices)
        )
        self.bus.event.emit("probe", (hw, devices))

    def poll(self):
        def read():
            self.bus.event.emit(
                "metrics",
                (self.engine.metrics(), self.ledger.totals(), self.ledger.rows()),
            )

        self.engine.call(read)

    def event_in(self, kind, v):
        if kind == "profile_active":
            self.profile_key, self.s, self.kb = v
            self.overlay.s = self.s
            self.history_index = -1
            self.latest_metrics = {}
            self.overlay.config()
            self.refresh_profiles()
            self.render(self.nav.currentRow())
            return
        if kind == "profiles_done":
            self.profile_busy = False
            self.centralWidget().setEnabled(True)
            self.refresh_profiles()
            self.status(v or "Done")
            if getattr(self, "close_when_ready", False):
                QTimer.singleShot(0, self.close)
            return
        if kind == "listening_turn":
            self.current_gen = v
            self.partial = ""
            self.overlay.partial.clear()
            return
        if kind == "reset":
            self.current_gen = v
            self.answer_gen = None
            self.question = self.partial = self.answer = self.source = self.detected = (
                self.ref
            ) = ""
            self.last_latency = None
            self.since = 0.0
            self.overlay.reset()
        elif kind in ("question", "delta", "transcript", "answer_done", "excerpt"):
            if v[0] != self.current_gen:
                return
            if kind == "question":
                self.question, self.detected = v[1:3]
                self.overlay.question.setText(self.question)
                self.since = v[3] if len(v) > 3 else perf_counter()
            elif kind == "transcript":
                self.partial = v[1]
                self.overlay.partial.setText(v[1])
            elif kind == "delta":
                first = not self.answer
                self.answer_gen = v[0]
                self.answer += v[1]
                self.source, self.ref = v[2:]
                self.overlay.display(v[0], self.answer, first)
                self.overlay.footer.setText(self.source_text())
            elif kind == "excerpt":
                p = v[1]
                self.source, self.ref = "excerpt", p["name"] + " " + p["ref"]
                self.answer = self.t("Source excerpt") + "\n" + p["text"]
                self.overlay.display(v[0], self.answer, False)
                self.overlay.footer.setText(self.source_text())
        elif kind == "status":
            self.status(v)
            return
        elif kind == "unavailable":
            if v[0] == self.current_gen:
                self.status(v[1])
                self.overlay.notice.setText(self.t(v[1]))
                self.overlay.notice.show()
            return
        elif kind == "listening":
            self.listening = v
            self.state.setText("●  " + self.t("Listening" if v else "Ready"))
            self.overlay.activity(v, 0)
            if self.page == "Practice":
                self.listen_button.setText(
                    self.t("Stop listening" if v else "Start listening")
                )
            if not v:
                self.level = 0
        elif kind == "meter":
            self.level, dropped = v
            self.overlay.activity(self.listening, self.level)
            if self.page == "Practice":
                self.meter.setValue(self.level)
                self.meter.setToolTip(f"{self.level}% · dropped {dropped}")
            return
        elif kind == "library":
            if self.library_view and not self.profile_busy:
                self.library_view.refresh()
            return
        elif kind == "probe":
            self.hardware, self.devices = v
            if self.page == "Audio and language":
                self.render(5)
            return
        elif kind == "password":
            library, subject, path, force = v
            if library is not self.kb or self.profile_busy:
                return
            pw, ok = QInputDialog.getText(
                self, Path(path).name, self.t("Password"), QLineEdit.Password
            )
            if ok:
                if library is self.kb:
                    self.work(library.ingest, path, subject, pw, force)
            return
        elif kind == "metrics":
            self.latest_metrics, self.totals, self.usage_rows = v
            limits = (self.s.session_limit, self.s.daily_limit, self.s.monthly_limit)
            near = any(
                lim and val >= 0.8 * lim for val, lim in zip(self.totals, limits)
            )
            if near and not getattr(self, "warned", False):
                self.status("Near the configured spending limit.")
            self.warned = near
            self.refresh_metrics()
            return
        if self.page == "Practice":
            self.q_display.setText(self.question or self.partial or "—")
            self.a_display.setText(self.answer or "…")
            self.source_display.setText(self.source_text())

    def closeEvent(self, event):
        if self.profile_busy:
            self.close_when_ready = True
            event.ignore()
            return
        self.timer.stop()
        g = self.overlay.geometry()
        self.s.geometry = [g.x(), g.y(), g.width(), g.height()]
        self.s.save(global_only=True)
        self.overlay.close()
        self.engine.close()
        self.kb.db.close()
        self.ledger.db.close()
        super().closeEvent(event)
