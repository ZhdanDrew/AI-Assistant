from PySide6.QtCore import QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .conversation import ConversationView
from .i18n import tr


class DragHandle(QWidget):
    """Qt uses screen-local logical pixels for native move/resize, including mixed DPI."""

    def __init__(self, overlay, edges, cursor):
        super().__init__(overlay)
        self.overlay, self.edges = overlay, edges
        self.setCursor(cursor)
        self.start = None

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        handle = self.overlay.windowHandle()
        if handle and (
            handle.startSystemResize(self.edges)
            if self.edges
            else handle.startSystemMove()
        ):
            return
        self.start = (event.globalPosition().toPoint(), self.overlay.geometry())
        self.grabMouse()

    def mouseMoveEvent(self, event):
        if self.start:
            origin, rect = self.start
            self.overlay.setGeometry(
                self.drag_rect(rect, event.globalPosition().toPoint() - origin)
            )

    def drag_rect(self, original, offset):
        rect = QRect(original)
        if not self.edges:
            return rect.translated(offset)
        w, h = self.overlay.minimumWidth(), self.overlay.minimumHeight()
        if self.edges & Qt.LeftEdge:
            rect.setLeft(min(rect.right() - w + 1, rect.left() + offset.x()))
        if self.edges & Qt.RightEdge:
            rect.setRight(max(rect.left() + w - 1, rect.right() + offset.x()))
        if self.edges & Qt.TopEdge:
            rect.setTop(min(rect.bottom() - h + 1, rect.top() + offset.y()))
        if self.edges & Qt.BottomEdge:
            rect.setBottom(max(rect.top() + h - 1, rect.bottom() + offset.y()))
        return rect

    def mouseReleaseEvent(self, event):
        if self.start:
            self.start = None
            self.releaseMouse()

    def paintEvent(self, event):
        if self.overlay.s.opacity == 0:
            # Windows passes clicks through alpha-zero pixels on layered windows.
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor(0, 0, 0, 1))


class Overlay(QWidget):
    def __init__(self, s, transcript):
        super().__init__()
        self.s = s
        self.setWindowTitle("Instant Interview AI · Overlay")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.box = QVBoxLayout(self)
        self.topline = QLabel()
        self.partial = QLabel()
        self.connection_note = ""
        self.active = False
        self.level = 0
        for label in (self.topline, self.partial):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
        self.chat = ConversationView(transcript, s, True)
        self.box.addWidget(self.topline)
        self.box.addWidget(self.partial)
        self.box.addWidget(self.chat, 1)
        self.setMinimumSize(180, 96)
        self.geometry_timer = QTimer(self)
        self.geometry_timer.setSingleShot(True)
        self.geometry_timer.timeout.connect(self.save_geometry)
        self.title_drag = DragHandle(self, Qt.Edge(0), Qt.SizeAllCursor)
        self.handles = {}
        for v in (Qt.Edge(0), Qt.TopEdge, Qt.BottomEdge):
            for h in (Qt.Edge(0), Qt.LeftEdge, Qt.RightEdge):
                if not (h or v):
                    continue
                cursor = (
                    Qt.SizeHorCursor
                    if not v
                    else Qt.SizeVerCursor
                    if not h
                    else Qt.SizeFDiagCursor
                    if (v == Qt.TopEdge) == (h == Qt.LeftEdge)
                    else Qt.SizeBDiagCursor
                )
                self.handles[h | v] = DragHandle(self, h | v, cursor)
        screen = QApplication.primaryScreen().availableGeometry()
        self.setGeometry(
            screen.x() + 40, screen.y() + 60, min(750, screen.width()), 260
        )
        if len(s.geometry) == 4 and all(isinstance(i, int) for i in s.geometry):
            self.setGeometry(*s.geometry)
            if not any(
                sc.availableGeometry().intersects(
                    QRect(self.x(), self.y(), min(self.width(), 100), 24)
                )
                for sc in QApplication.screens()
            ):
                self.move(screen.topLeft())
        self.config()
        self.activity(False, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place_handles()
        if self.isVisible():
            self.geometry_timer.start(400)

    def moveEvent(self, event):
        super().moveEvent(event)
        if self.isVisible():
            self.geometry_timer.start(400)

    def save_geometry(self):
        rect = self.geometry()
        self.s.geometry = [rect.x(), rect.y(), rect.width(), rect.height()]
        self.s.save(global_only=True)

    def place_handles(self):
        edge = 6
        w, h = self.width(), self.height()
        self.title_drag.setGeometry(self.topline.geometry())
        self.title_drag.raise_()
        for edges, handle in self.handles.items():
            left, right = edges & Qt.LeftEdge, edges & Qt.RightEdge
            top, bottom = edges & Qt.TopEdge, edges & Qt.BottomEdge
            x = 0 if left else w - edge if right else edge
            y = 0 if top else h - edge if bottom else edge
            handle.setGeometry(
                x,
                y,
                edge if left or right else w - 2 * edge,
                edge if top or bottom else h - 2 * edge,
            )
            handle.raise_()

    def config(self):
        s = self.s
        visible = self.isVisible()
        flags = Qt.Tool | Qt.FramelessWindowHint
        if s.on_top:
            flags |= Qt.WindowStaysOnTopHint
        if (
            not self.windowFlags() & Qt.FramelessWindowHint
            or bool(self.windowFlags() & Qt.WindowStaysOnTopHint) != s.on_top
        ):
            self.setWindowFlags(flags)
            if visible:
                self.show()
        self.box.setContentsMargins(*([max(6, s.padding)] * 4))
        self.box.setSpacing(2)
        self.partial.setVisible(s.layout == "full")
        self.setStyleSheet(
            f"QWidget {{background:transparent;color:{s.foreground};}} QLabel {{border:0;}} QPushButton {{border:1px solid palette(mid);padding:2px;}}"
        )
        self.chat.restyle(s)
        if s.shadow and not self.chat.list.graphicsEffect():
            fx = QGraphicsDropShadowEffect()
            fx.setBlurRadius(3)
            fx.setOffset(0, 1)
            fx.setColor(QColor("#101820"))
            self.chat.list.setGraphicsEffect(fx)
        elif not s.shadow:
            self.chat.list.setGraphicsEffect(None)
        self.box.activate()
        self.place_handles()
        self.update()

    def activity(self, active, level):
        self.active, self.level = active, level
        if not active:
            self.connection_note = ""
        self.topline.setText(
            ("● " if active else "○ ")
            + tr(self.s, "Listening" if active else "Ready")
            + (f"   {level}%" if active else "")
            + ("  ·  " + self.connection_note if self.connection_note else "")
        )

    def connection(self, status):
        if status in ("capture_ready", "cloud_ready"):
            self.connection_note = ""
        elif status.startswith(("Audio •", "Offline •")) or status in (
            "offline_recovery",
            "capture_recovery",
            "missing_model",
            "speech_buffer_full",
            "no_key",
            "budget_limit",
        ):
            self.connection_note = tr(self.s, status)
        else:
            return
        self.activity(self.active, self.level)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(self.s.background)
        color.setAlpha(round(255 * self.s.opacity / 100))
        painter.setBrush(color)
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(QRectF(self.rect()), 12, 12)
