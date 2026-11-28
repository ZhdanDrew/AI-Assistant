import asyncio
from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMessageBox,
    QPlainTextEdit,
)

from .cloud import MODES
from .config import INPUT_LANGUAGES
from .engine import safe_error
from .profiles import GENERIC


class ProfilePages:
    def refresh_profiles(self):
        self.profile_picker.blockSignals(True)
        self.profile_picker.clear()
        for key, name in self.profiles.entries():
            self.profile_picker.addItem(name, key)
        self.profile_picker.setCurrentIndex(
            self.profile_picker.findData(self.profile_key)
        )
        self.profile_picker.blockSignals(False)

    def profile_operation(self, operation):
        if self.profile_busy:
            operation.close()
            return
        self.profile_busy = True
        self.centralWidget().setEnabled(False)
        self.status("Working…")

        async def run():
            error = None
            try:
                await operation
            except Exception as exc:
                error = safe_error(exc)
            finally:
                self.bus.event.emit("profiles_done", error)

        return self.engine.request(run())

    def switch_profile(self, key):
        if key and key != self.profile_key:
            self.refresh_profiles()
            return self.profile_operation(self.engine.activate(self.profiles, key))

    def create_profile(self, duplicate=False):
        name, ok = QInputDialog.getText(
            self,
            self.t("Duplicate profile" if duplicate else "Create profile"),
            self.t("Subject"),
            text=(self.s.subject + " (2)") if duplicate else "",
        )
        if not ok or not name.strip():
            return

        async def run():
            if duplicate:
                key = await asyncio.to_thread(
                    self.profiles.duplicate, self.s, self.kb, name
                )
            else:
                key = self.profiles.create(name)
            await self.engine.activate(self.profiles, key)

        self.profile_operation(run())

    def delete_profile(self):
        if (
            QMessageBox.question(
                self,
                self.t("Delete profile"),
                self.s.subject
                + "\n"
                + self.t("Delete this profile, its materials and history?"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        old = self.profile_key

        async def run():
            remaining = [key for key, name in self.profiles.entries() if key != old]
            target = remaining[0] if remaining else self.profiles.create(GENERIC)
            await self.engine.activate(self.profiles, target)
            await asyncio.to_thread(self.profiles.delete, old)

        self.profile_operation(run())

    def transfer_profile(self, export):
        title = self.t("Export profile" if export else "Import profile")
        choose = QFileDialog.getSaveFileName if export else QFileDialog.getOpenFileName
        path, _ = choose(
            self,
            title,
            "exam.examprofile" if export else "",
            "Exam profile (*.examprofile)",
        )
        if not path:
            return
        if export and not Path(path).suffix:
            path += ".examprofile"

        async def run():
            if export:
                await asyncio.to_thread(self.profiles.export, self.s, self.kb, path)
            else:
                key = await asyncio.to_thread(self.profiles.import_file, path)
                await self.engine.activate(self.profiles, key)

        self.profile_operation(run())

    def profiles_page(self, box):
        row = QHBoxLayout()
        for name, fn in (
            ("Create profile", self.create_profile),
            ("Duplicate profile", lambda: self.create_profile(True)),
            ("Delete profile", self.delete_profile),
        ):
            row.addWidget(self.button(name, fn))
        row.addStretch()
        box.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(
            self.button("Import profile", lambda: self.transfer_profile(False))
        )
        row.addWidget(
            self.button("Export profile", lambda: self.transfer_profile(True))
        )
        row.addStretch()
        box.addLayout(row)
        self.setting(box, "Subject", "subject", None)
        box.addWidget(self.label("System prompt"))
        prompt = QPlainTextEdit()
        prompt.setPlainText(self.s.system_prompt)
        prompt.setMinimumHeight(82)
        box.addWidget(prompt)
        box.addWidget(
            self.button(
                "Save prompt",
                lambda: self.changed("system_prompt", prompt.toPlainText()),
            )
        )
        for label, attr, choices in [
            ("Speech recognition", "input_language", list(INPUT_LANGUAGES)),
            ("Recognition keywords", "speech_keywords", None),
            (
                "Answer language",
                "answer_language",
                ["auto", "en", "ru", "uk", "en+ru", "en+uk"],
            ),
            ("Answer mode", "mode", list(MODES)),
            ("Terminology", "complexity", ["basic", "standard", "technical"]),
            ("Passage similarity threshold", "passage_threshold", (0.0, 1.0)),
            ("Prepared answer similarity threshold", "qa_threshold", (0.0, 1.0)),
            (
                "Allow general AI answers when materials are insufficient",
                "general_answers",
                bool,
            ),
        ]:
            self.setting(box, label, attr, choices)
        box.addWidget(self.button("Models and API", lambda: self.nav.setCurrentRow(6)))
