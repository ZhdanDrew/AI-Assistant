from time import perf_counter

import psutil
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QLineEdit,
    QSpinBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QMessageBox,
    QColorDialog,
    QKeySequenceEdit,
)

from .audio import device_key
from .billing import AUDIO, RATES
from .config import api_key, save_key, home, BINDINGS, INPUT_LANGUAGES
from .models import EMBEDDINGS, prepare, speech_size
from .i18n import SOURCES


class SettingsPages:
    def setting(self, box, label, attr, options):
        value = getattr(self.s, attr)
        if options is bool:
            widget = QCheckBox(self.t(label))
            widget.setChecked(value)
            widget.toggled.connect(lambda v: self.changed(attr, v))
            box.addWidget(widget)
            return widget
        row = QFormLayout()
        row.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        if isinstance(options, list):
            widget = QComboBox()
            for item in options:
                v, name = item if isinstance(item, tuple) else (item, self.t(item))
                widget.addItem(name, v)
            widget.setCurrentIndex(max(0, widget.findData(value)))
            widget.currentIndexChanged.connect(
                lambda i: self.changed(attr, widget.itemData(i))
            )
        elif isinstance(options, tuple):
            widget = QDoubleSpinBox() if isinstance(value, float) else QSpinBox()
            if attr in ("passage_threshold", "qa_threshold"):
                widget.setDecimals(3)
                widget.setSingleStep(0.01)
            widget.setRange(*options)
            widget.setValue(value)
            widget.valueChanged.connect(lambda v: self.changed(attr, v))
        else:
            widget = QLineEdit(value)
            widget.editingFinished.connect(
                lambda: self.changed(
                    attr,
                    widget.text().strip()
                    if attr == "speech_keywords"
                    else (widget.text().strip() or value),
                )
            )
        row.addRow(self.t(label), widget)
        box.addLayout(row)
        return widget

    def audio_page(self, box):
        def options(first):
            return [("", self.t(first))] + [
                (
                    device_key(d),
                    ("Loopback · " if d.get("isLoopbackDevice") else "")
                    + device_key(d),
                )
                for d in self.devices
            ]

        self.setting(box, "Primary input", "device", options("Default microphone"))
        self.setting(box, "Additional input", "secondary", options("None"))
        box.addWidget(
            self.button("Refresh devices", lambda: self.engine.request(self.probe()))
        )
        for label, attr, opt in [
            (
                "Interface language",
                "ui",
                [("ru", "Русский"), ("uk", "Українська"), ("en", "English")],
            ),
            ("Speech recognition", "input_language", list(INPUT_LANGUAGES)),
            (
                "Answer language",
                "answer_language",
                ["auto", "en", "ru", "uk", "en+ru", "en+uk"],
            ),
            (
                "Translation direction",
                "direction",
                ["auto"]
                + [
                    (a + ">" + b, a.upper() + " → " + b.upper())
                    for a in ("en", "ru", "uk")
                    for b in ("en", "ru", "uk")
                    if a != b
                ],
            ),
            ("Proficiency", "level", ["A1–A2", "B1–B2", "C1–C2"]),
            ("Subject", "subject", None),
            ("Terminology", "complexity", ["basic", "standard", "technical"]),
            ("Silence before endpoint (ms)", "endpoint", (160, 1500)),
            ("Minimum voice level (PCM)", "sensitivity", (10, 2500)),
            ("VAD aggressiveness", "vad", (0, 3)),
            ("Reduce background noise", "suppress", bool),
            ("Local speech model", "local_model", ["auto", "tiny", "base", "small"]),
            ("Acceleration", "accelerator", ["auto", "cpu", "cuda"]),
        ]:
            self.setting(box, label, attr, opt)
        box.addWidget(
            self.button(
                "Download offline models",
                lambda: self.work(
                    prepare,
                    home() / "models",
                    speech_size(
                        self.s.local_model, self.s.performance, self.s.accelerator
                    ),
                ),
            )
        )

    def api_page(self, box):
        self.setting(box, "Allow sending speech to OpenAI", "cloud_audio", bool)
        self.setting(
            box,
            "Allow sending questions and relevant excerpts to OpenAI",
            "cloud_text",
            bool,
        )
        row = QHBoxLayout()
        self.secret = QLineEdit()
        self.secret.setEchoMode(QLineEdit.Password)
        self.secret.setPlaceholderText(self.t("API key"))
        row.addWidget(self.secret, 1)
        row.addWidget(self.button("Save key", self.store_key))
        row.addWidget(self.button("Remove saved key", lambda: self.store_key(True)))
        box.addLayout(row)
        box.addWidget(
            self.button(
                "Check model access", lambda: self.engine.request(self.check_key())
            )
        )
        for label, attr, opt in [
            ("Generation profile", "profile", ["speed", "balanced", "accuracy"]),
            (
                "Performance profile",
                "performance",
                ["speed", "balanced", "economy", "offline"],
            ),
            ("Generation model", "model", list(RATES)),
            ("Fallback model", "fallback", list(RATES)),
            ("Transcription model", "stt", list(AUDIO)),
            ("Reasoning effort", "effort", ["none", "low", "medium", "high"]),
            ("Service tier", "tier", ["default", "priority"]),
            ("Output token limit", "tokens", (32, 2400)),
            ("Timeout (s)", "timeout", (3, 120)),
        ]:
            self.setting(box, label, attr, opt)
        row = QHBoxLayout()
        row.addWidget(self.label("Embedding model"))
        chosen = QComboBox()
        chosen.addItems(EMBEDDINGS)
        chosen.setCurrentText(self.kb.embedding_name)
        row.addWidget(chosen, 1)
        row.addWidget(
            self.button(
                "Load and reindex",
                lambda: self.work(self.kb.select_embedding, chosen.currentText()),
            )
        )
        box.addLayout(row)
        box.addWidget(self.label("Local limits in USD (0 disables a limit)"))
        for label, field in [
            ("Session", "session_limit"),
            ("Day", "daily_limit"),
            ("Month", "monthly_limit"),
        ]:
            self.setting(box, label, field, (0.0, 1000.0))

    def store_key(self, remove=False):
        if (
            remove
            and QMessageBox.question(
                self, self.t("API key"), self.t("Delete selected data?")
            )
            != QMessageBox.Yes
        ):
            return
        value = self.secret.text().strip()
        if not remove and not value:
            self.status("no_key")
            return
        try:
            save_key("" if remove else value)
            self.secret.clear()
            self.status("Done")
        except OSError as exc:
            self.status(type(exc).__name__)

    async def check_key(self):
        key = api_key()
        if not key:
            raise RuntimeError("no_key")
        start = perf_counter()
        await self.engine.cloud.verify(
            key, [self.s.stt, self.s.model, self.s.fallback], self.s.timeout
        )
        self.bus.event.emit(
            "status", f"OpenAI ✓ · {round(1000 * (perf_counter() - start))} ms"
        )

    def overlay_page(self, box):
        box.addWidget(
            self.button(
                "Hide overlay" if self.overlay.isVisible() else "Show overlay",
                self.toggle_overlay,
            )
        )
        for label, attr, opt in [
            ("Layout", "layout", ["minimal", "compact", "full"]),
            ("Show answer source", "show_sources", bool),
            ("Background opacity (%)", "opacity", (0, 100)),
            ("Answer font (px)", "font_size", (10, 84)),
            ("Font family", "family", None),
            ("Padding (px)", "padding", (0, 60)),
            ("Alignment", "alignment", ["left", "center", "right"]),
            ("Text shadow", "shadow", bool),
            ("Always on top", "on_top", bool),
        ]:
            self.setting(box, label, attr, opt)
        for label, attr in [
            ("Text color", "foreground"),
            ("Background color", "background"),
        ]:
            box.addWidget(self.button(label, lambda a=attr: self.color(a)))

    def color(self, attr):
        col = QColorDialog.getColor(QColor(getattr(self.s, attr)), self)
        if col.isValid():
            self.changed(attr, col.name())

    def metrics_page(self, box):
        box.addWidget(self.label("Hardware"))
        self.hw_label = self.label(self.hardware, True)
        box.addWidget(self.hw_label)
        self.load_label = self.label("")
        box.addWidget(self.load_label)
        box.addWidget(self.label("Latency in ms · P50 / P95 / P99"))
        self.metric_text = self.label("")
        box.addWidget(self.metric_text)
        box.addWidget(self.label("Local cost estimates (USD)"))
        self.cost_text = self.label("")
        box.addWidget(self.cost_text)
        self.refresh_metrics()

    def refresh_metrics(self):
        if self.page != "Performance and costs":
            return
        self.hw_label.setText(self.hardware)
        self.load_label.setText(
            f"CPU {psutil.cpu_percent():.0f}% · RAM {psutil.Process().memory_info().rss / 2**20:.0f} MiB"
        )
        lines = []
        for source, r in self.latest_metrics.items():
            lines.append(self.t(SOURCES.get(source, source)) + f"  (n={r['n']})")
            lines.extend(
                f"  {k}    " + " / ".join(map(str, v)) for k, v in r.items() if k != "n"
            )
        self.metric_text.setText("\n".join(lines) or self.t("No measurements yet"))
        amounts = [
            f"{self.t(k)}  USD {v:.5f}"
            for k, v in zip(("Session", "Day", "Month"), self.totals)
        ]
        details = [
            f"{r['kind']} · {r['model']} · {r['requests']} req · {r['seconds']} s · in {r['input']} / cached {r['cached']} / out {r['output']} · USD {r['USD']}"
            for r in self.usage_rows
        ]
        self.cost_text.setText("     ".join(amounts) + "\n" + "\n".join(details))

    def keys_page(self, box):
        box.addWidget(
            self.label(
                "Use shortcuts while either window is active. Clear a binding to disable it.",
                True,
            )
        )
        names = [
            "Start listening",
            "Clear history",
            "Ask",
            "Shorter",
            "More detail",
            "Previous",
            "Next",
            "Answer mode",
            "Opacity +",
            "Opacity −",
            "Font +",
            "Font −",
            "Always on top",
        ]
        form = QFormLayout()
        box.addLayout(form)
        for (act, default), name in zip(BINDINGS.items(), names):
            field = QKeySequenceEdit(QKeySequence(self.s.shortcuts.get(act, default)))
            field.setClearButtonEnabled(True)
            field.setMaximumSequenceLength(1)
            field.editingFinished.connect(lambda a=act, w=field: self.key_changed(a, w))
            form.addRow(self.t(name), field)

    def key_changed(self, act, field):
        sequence = field.keySequence().toString()
        if sequence and any(
            v == sequence and k != act for k, v in self.s.shortcuts.items()
        ):
            field.setKeySequence(QKeySequence(self.s.shortcuts.get(act, "")))
            self.status("Shortcut already assigned")
            return
        self.s.shortcuts[act] = sequence
        self.s.save(global_only=True)
        self.bind()

    def bind(self):
        for sh in self.shortcuts:
            sh.setEnabled(False)
            sh.deleteLater()
        self.shortcuts = []
        for key, default in BINDINGS.items():
            seq = self.s.shortcuts.get(key, default)
            if seq:
                sh = QShortcut(QKeySequence(seq), self)
                sh.setContext(Qt.ApplicationShortcut)
                sh.activated.connect(lambda a=key: self.shortcut(a))
                self.shortcuts.append(sh)
