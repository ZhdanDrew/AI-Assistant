import asyncio
import json
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
)
from .documents import PasswordRequired, TYPES


class LibraryView:
    def __init__(self, ui, box, kind):
        self.ui, self.kind, self.kb, self.box = ui, kind, ui.kb, box
        self.search = QLineEdit()
        self.search.setPlaceholderText(ui.t("Search"))
        box.addWidget(self.search)
        actions = QHBoxLayout()
        box.addLayout(actions)
        if kind == "Library":
            buttons = [
                ("Files", lambda: self.import_files(False)),
                ("Folder", lambda: self.import_files(True)),
                ("Edit text", self.edit),
                ("Reindex", self.reindex),
                ("Prepare with AI", self.generate),
            ]
            more = [
                ("Enable / disable", self.toggle),
                ("Export", self.export),
                ("Import", self.restore),
                ("Delete", self.delete),
            ]
        elif kind == "History":
            buttons = [("Export", self.export), ("Clear history", self.delete)]
            more = []
            ui.setting(
                box, "Retention in days (0 disables history)", "retention", (0, 3650)
            )
        else:
            buttons = [
                ("Add", lambda: self.edit(True)),
                ("Edit", self.edit),
                ("Delete", self.delete),
            ]
            more = []
        for label, fn in buttons:
            actions.addWidget(ui.button(label, fn))
        actions.addStretch()
        if more:
            row = QHBoxLayout()
            box.addLayout(row)
            for label, fn in more:
                row.addWidget(ui.button(label, fn))
            row.addStretch()
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        box.addWidget(self.table, 1)
        self.search.textChanged.connect(self.refresh)
        self.table.cellDoubleClicked.connect(
            lambda *_: self.edit() if kind != "History" else self.show_history()
        )
        self.refresh()

    def refresh(self):
        defs = {
            "Library": (
                "SELECT * FROM docs ORDER BY id DESC",
                ["name", "subject", "enabled"],
                ["Source", "Subject", "Enabled"],
            ),
            "Prepared answers": (
                "SELECT t.*,d.name FROM qa t JOIN docs d ON d.id=t.doc ORDER BY t.id DESC",
                ["q", "a", "lang", "name"],
                ["Question", "Answer", "Language", "Source"],
            ),
            "Dictionary": (
                "SELECT t.*,d.name FROM terms t JOIN docs d ON d.id=t.doc ORDER BY t.en",
                ["en", "ru", "uk", "definition", "name"],
                ["EN", "RU", "UK", "Definition", "Source"],
            ),
            "History": (
                "SELECT * FROM history ORDER BY id DESC",
                ["ts", "q", "a", "source"],
                ["Time (UTC)", "Question", "Answer", "Source"],
            ),
        }
        sql, cols, labels = defs[self.kind]
        query = self.search.text().casefold().strip()
        self.data = [
            r
            for r in self.kb.rows(sql)
            if not query or any(query in str(r[k]).casefold() for k in cols)
        ]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels([self.ui.t(k) for k in labels])
        self.table.setRowCount(len(self.data))
        for i, r in enumerate(self.data):
            for j, k in enumerate(cols):
                text = ("✓" if r[k] else "—") if k == "enabled" else str(r[k])
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(i, j, item)
        if len(cols) > 1:
            self.table.setColumnWidth(0, 240)

    def selected(self, material=False):
        index = self.table.currentRow()
        if index < 0 or index >= len(self.data):
            self.ui.status("Please select a row.")
            return
        row = self.data[index]
        if material and row["id"] <= 2:
            self.ui.status("Use an imported document for this operation.")
            return
        return row

    def form(self, title, labels, values):
        dialog = QDialog(self.ui)
        dialog.setWindowTitle(self.ui.t(title))
        dialog.resize(540, 420)
        layout = QFormLayout(dialog)
        widgets = []
        for k, v in zip(labels, values):
            long = k in ("Answer", "Text", "Definition", "Example")
            field = QPlainTextEdit(v) if long else QLineEdit(v)
            if long:
                field.setMinimumHeight(60)
            widgets.append(field)
            layout.addRow(self.ui.t(k), field)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText(self.ui.t("Save"))
        buttons.button(QDialogButtonBox.Cancel).setText(self.ui.t("Cancel"))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec():
            return [
                w.toPlainText() if isinstance(w, QPlainTextEdit) else w.text()
                for w in widgets
            ]

    def edit(self, new=False):
        row = {} if new else self.selected(self.kind == "Library")
        if row is None:
            return
        if self.kind == "Library":
            pages = self.kb.rows(
                "SELECT ref,text FROM pages WHERE doc=? ORDER BY id", (row["id"],)
            )
            if not pages:
                return
            index = 0
            if len(pages) > 1:
                index, ok = QInputDialog.getInt(
                    self.ui, self.ui.t("Page"), self.ui.t("Page"), 1, 1, len(pages)
                )
                if not ok:
                    return
                index -= 1
            p = pages[index]
            values = self.form(
                "Edit text", ["Subject", "Text"], [row["subject"], p["text"]]
            )
            if values:
                p["text"] = values[1]
                self.ui.work(
                    self.kb.index,
                    row["name"],
                    row["origin"],
                    values[0],
                    [(x["ref"], x["text"]) for x in pages],
                )
            return
        if self.kind == "Dictionary":
            keys = ("en", "ru", "uk", "definition", "aliases", "example")
            vals = self.form(
                "Dictionary",
                ["EN", "RU", "UK", "Definition", "Aliases", "Example"],
                [row.get(k, "") for k in keys],
            )
            if vals:
                self.ui.work(self.kb.save_term, vals, row.get("id"))
        elif self.kind == "Prepared answers":
            vals = self.form(
                "Prepared answers",
                ["Question", "Answer", "Language"],
                [
                    row.get("q", ""),
                    row.get("a", ""),
                    row.get(
                        "lang",
                        self.ui.s.answer_language
                        if self.ui.s.answer_language in ("en", "ru", "uk")
                        else "en",
                    ),
                ],
            )
            if vals:
                self.ui.work(self.kb.save_qa, *vals, row.get("id"))

    def toggle(self):
        if row := self.selected():
            self.ui.work(
                self.kb.change,
                "UPDATE docs SET enabled=1-enabled WHERE id=?",
                (row["id"],),
            )

    def delete(self):
        history = self.kind == "History"
        row = None if history else self.selected(self.kind == "Library")
        if not history and not row:
            return
        if (
            QMessageBox.question(
                self.ui, self.ui.t("Delete"), self.ui.t("Delete selected data?")
            )
            != QMessageBox.Yes
        ):
            return
        if history:
            self.ui.engine.call(self.ui.engine.recent.clear)
            self.ui.work(self.kb.change, "DELETE FROM history")
        else:
            table = {
                "Library": "docs",
                "Dictionary": "terms",
                "Prepared answers": "qa",
            }[self.kind]
            self.ui.work(
                self.kb.change, f"DELETE FROM {table} WHERE id=?", (row["id"],)
            )

    def show_history(self):
        if row := self.selected():
            self.ui.recall(row)

    def import_files(self, folder):
        if folder:
            base = QFileDialog.getExistingDirectory(self.ui, self.ui.t("Folder"))
            if not base:
                return
            paths = [
                p
                for p in Path(base).rglob("*")
                if p.is_file() and p.suffix.lower() in TYPES
            ]
        else:
            paths, _ = QFileDialog.getOpenFileNames(
                self.ui,
                self.ui.t("Files"),
                "",
                "Study materials ("
                + " ".join("*" + ext for ext in sorted(TYPES))
                + ")",
            )
        self.ingest(paths)

    def ingest(self, paths, force=False):
        ui = self.ui
        subject = ui.s.subject

        async def run():
            for path in paths:
                try:
                    await asyncio.to_thread(self.kb.ingest, path, subject, "", force)
                except PasswordRequired:
                    ui.bus.event.emit("password", (self.kb, subject, str(path), force))
                except Exception as exc:
                    ui.bus.event.emit(
                        "status", Path(path).name + " • " + str(exc)[:180]
                    )
            ui.bus.event.emit("library", None)

        if paths:
            ui.status("Working…")
            ui.engine.request(ui.engine.library_work(run()))

    def reindex(self):
        if row := self.selected(True):
            if Path(row["origin"]).is_file():
                self.ingest([row["origin"]], True)
            else:
                pages = self.kb.rows(
                    "SELECT ref,text FROM pages WHERE doc=?", (row["id"],)
                )
                self.ui.work(
                    self.kb.index,
                    row["name"],
                    row["origin"],
                    row["subject"],
                    [(p["ref"], p["text"]) for p in pages],
                )

    def generate(self):
        if row := self.selected(True):
            self.ui.status("Working…")
            self.ui.engine.request(self.ui.engine.prepare_questions(row["id"]))

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self.ui,
            self.ui.t("Export"),
            "interview-" + self.kind.lower() + ".json",
            "JSON (*.json)",
        )
        if path:
            if self.kind == "History":
                self.ui.work(
                    Path(path).write_text,
                    json.dumps(self.data, indent=2, ensure_ascii=False),
                    "utf-8",
                )
            else:
                self.ui.work(self.kb.export, path)

    def restore(self):
        path, _ = QFileDialog.getOpenFileName(
            self.ui, self.ui.t("Import"), "", "JSON (*.json)"
        )
        if path:
            self.ui.work(self.kb.restore, path)
