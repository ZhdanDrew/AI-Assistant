"""Shared, question-ordered transcript for the dashboard and transparent overlay."""

import json
from bisect import bisect_left
from dataclasses import dataclass, field
from html import escape
from time import perf_counter
from urllib.parse import urlsplit

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QPointF,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QDesktopServices, QFont, QTextDocument, QTextOption
from PySide6.QtWidgets import (
    QApplication,
    QListView,
    QMenu,
    QPushButton,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .i18n import SOURCES, tr


@dataclass
class Message:
    response: int
    key: int
    question: str
    language: str
    since: float = 0
    answer: str = ""
    source: str = ""
    ref: str = ""
    notice: str = ""
    citations: set = field(default_factory=set)
    painted: bool = False

    def cite(self, items, offset=0):
        for item in items:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not isinstance(url, str):
                continue
            try:
                parts = urlsplit(url)
                if parts.scheme not in ("http", "https") or not parts.hostname:
                    continue
            except (ValueError, TypeError):
                continue
            end = item.get("end_index")
            self.citations.add(
                (
                    max(0, end - offset) if isinstance(end, int) else len(self.answer),
                    url,
                    str(item.get("title") or parts.hostname),
                )
            )


class Transcript(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self.entries = []
        self.by_response = {}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.entries)

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role in (Qt.DisplayRole, Qt.AccessibleTextRole):
            m = self.entries[index.row()]
            return m.question + "\n" + m.answer

    def load(self, rows):
        self.beginResetModel()
        self.entries.clear()
        self.by_response.clear()
        for row in rows:
            detail = json.loads(row["details"])
            m = Message(
                -row["id"],
                row["id"],
                row["q"],
                row["lang"],
                answer=row["a"],
                source=row["source"],
                ref=detail.get("ref", ""),
                notice=detail.get("notice", ""),
                painted=True,
            )
            m.cite(detail.get("citations", []))
            self.entries.append(m)
            self.by_response[m.response] = m
        self.endResetModel()

    def row(self, key):
        return bisect_left(self.entries, key, key=lambda m: m.key)

    def add(self, message):
        if message.response in self.by_response:
            return
        pos = self.row(message.key)
        if pos < len(self.entries) and self.entries[pos].key == message.key:
            self.by_response.pop(self.entries[pos].response, None)
            self.entries[pos] = message
            self.by_response[message.response] = message
            self.updated(message)
            return
        self.beginInsertRows(QModelIndex(), pos, pos)
        self.entries.insert(pos, message)
        self.by_response[message.response] = message
        self.endInsertRows()

    def retract(self, key):
        pos = self.row(key)
        if pos < len(self.entries) and self.entries[pos].key == key:
            self.beginRemoveRows(QModelIndex(), pos, pos)
            self.by_response.pop(self.entries.pop(pos).response, None)
            self.endRemoveRows()

    def updated(self, message):
        index = self.index(self.row(message.key))
        self.dataChanged.emit(index, index)


def rich_answer(m):
    start = 0
    pieces = []
    for end, url, title in sorted(m.citations):
        stop = min(len(m.answer), max(start, end))
        pieces.extend(
            [
                escape(m.answer[start:stop]),
                f' <a href="{escape(url, quote=True)}">[{escape(title)}]</a>',
            ]
        )
        start = stop
    pieces.append(escape(m.answer[start:]))
    return "".join(pieces).replace("\n", "<br>")


class Messages(QStyledItemDelegate):
    painted = Signal(int, float)

    def __init__(self, view, settings, overlay):
        super().__init__(view)
        self.view, self.s, self.overlay = view, settings, overlay
        self.cache = {}
        self.heights = {}

    def document(self, index):
        width = max(50, self.view.viewport().width() - 10)
        m = self.view.model().entries[index.row()]
        cached = self.cache.get(m.response)
        if cached and cached[0] == width:
            return cached[1]
        doc = QTextDocument()
        font = QFont(self.s.family)
        size = self.s.font_size if self.overlay else 18
        font.setPixelSize(size)
        doc.setDefaultFont(font)
        opt = doc.defaultTextOption()
        opt.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        opt.setAlignment(
            {
                "left": Qt.AlignLeft,
                "center": Qt.AlignHCenter,
                "right": Qt.AlignRight,
            }.get(self.s.alignment, Qt.AlignLeft)
            if self.overlay
            else Qt.AlignLeft
        )
        doc.setDefaultTextOption(opt)
        source = (
            tr(self.s, SOURCES.get(m.source, m.source)) if self.s.show_sources else ""
        )
        footer = " · ".join(
            filter(
                None,
                (
                    m.language.upper()
                    if self.overlay and self.s.layout == "full"
                    else "",
                    source,
                    m.ref if source else "",
                    tr(self.s, m.notice) if m.notice else "",
                ),
            )
        )
        color = self.s.foreground if self.overlay else "#e5f0ee"
        doc.setDefaultStyleSheet(
            f"body {{color:{color};}} p {{margin:0 0 3px;}} a {{color:#78bbf3;}}"
        )
        small = self.overlay and self.s.layout == "minimal"
        label = escape(m.question)
        if not small:
            label = f"<b>{label}</b>"
        question = (
            f'<p style="font-size:{max(12, size - (9 if small else 5))}px">{label}</p>'
        )
        doc.setHtml(
            f"<body>{question}<p>{rich_answer(m) or '…'}</p>"
            + (f'<p style="font-size:12px">{escape(footer)}</p>' if footer else "")
            + "</body>"
        )
        doc.setTextWidth(width)
        if len(self.cache) >= 192:
            self.cache.pop(next(iter(self.cache)))
        self.cache[m.response] = (width, doc)
        return doc

    def sizeHint(self, option, index):
        key = self.view.model().entries[index.row()].response
        width = max(50, self.view.viewport().width() - 10)
        cached = self.heights.get(key)
        if cached and cached.width() == width:
            return cached
        doc = self.document(index)
        result = QSize(int(doc.textWidth()), int(doc.size().height()) + 8)
        self.heights[key] = result
        return result

    def paint(self, painter, option, index):
        doc = self.document(index)
        painter.save()
        painter.translate(option.rect.topLeft())
        doc.drawContents(painter)
        painter.restore()
        m = self.view.model().entries[index.row()]
        if m.answer and not m.painted:
            m.painted = True
            self.painted.emit(m.response, perf_counter())

    def editorEvent(self, event, model, option, index):
        if (
            event.type() == QEvent.MouseButtonRelease
            and event.button() == Qt.LeftButton
        ):
            point = event.position() - QPointF(option.rect.topLeft())
            link = self.document(index).documentLayout().anchorAt(point)
            if link:
                return QDesktopServices.openUrl(QUrl(link))
        return False


class ConversationView(QWidget):
    def __init__(self, model, settings, overlay=False):
        super().__init__()
        self.list = QListView()
        self.list.setStyleSheet("QListView {background: transparent; border:0;}")
        self.list.viewport().setAutoFillBackground(False)
        self.list.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setResizeMode(QListView.Adjust)
        self.list.setLayoutMode(QListView.Batched)
        self.list.setBatchSize(100)
        self.list.setSelectionMode(QListView.NoSelection)
        self.delegate = Messages(self.list, settings, overlay)
        self.list.setItemDelegate(self.delegate)
        self.list.setModel(model)
        self.latest = QPushButton(tr(settings, "Return to latest"))
        self.latest.setVisible(False)
        self.latest.clicked.connect(self.bottom)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.list, 1)
        box.addWidget(self.latest, 0, Qt.AlignRight)
        self.follow = True
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.follow_if_needed)
        bar = self.list.verticalScrollBar()
        bar.valueChanged.connect(self.scrolled)
        bar.rangeChanged.connect(self.schedule_follow)
        model.rowsInserted.connect(self.schedule_follow)
        model.dataChanged.connect(self.changed)
        model.modelReset.connect(self.reset)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.copy_menu)
        self.schedule_follow()

    def copy_menu(self, point):
        index = self.list.indexAt(point)
        if index.isValid():
            menu = QMenu(self)
            action = menu.addAction(tr(self.delegate.s, "Copy"))
            if menu.exec(self.list.viewport().mapToGlobal(point)) == action:
                QApplication.clipboard().setText(index.data())

    def scrolled(self, value):
        self.follow = value >= self.list.verticalScrollBar().maximum() - 2
        self.latest.setVisible(not self.follow)

    def bottom(self):
        self.follow = True
        self.list.scrollToBottom()
        self.latest.hide()

    def schedule_follow(self, *args):
        if self.follow and not self.timer.isActive():
            self.timer.start(0)

    def follow_if_needed(self):
        if self.follow:
            self.bottom()

    def changed(self, first, last, *args):
        for row in range(first.row(), last.row() + 1):
            key = self.list.model().entries[row].response
            self.delegate.cache.pop(key, None)
            self.delegate.heights.pop(key, None)
        self.delegate.sizeHintChanged.emit(first)
        self.schedule_follow()

    def reset(self):
        self.follow = True
        self.latest.hide()
        self.restyle(self.delegate.s)

    def restyle(self, s):
        self.delegate.s = s
        self.delegate.cache.clear()
        self.delegate.heights.clear()
        self.latest.setText(tr(s, "Return to latest"))
        self.list.doItemsLayout()
        self.list.viewport().update()
        self.schedule_follow()
