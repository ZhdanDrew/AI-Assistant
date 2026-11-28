from time import perf_counter
from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QVBoxLayout,
    QScrollArea,
    QSizeGrip,
    QHBoxLayout,
    QGraphicsDropShadowEffect,
)
from .i18n import tr


class AnswerLabel(QLabel):
    painted = Signal(int, float)

    def paintEvent(self, e):
        super().paintEvent(e)
        if getattr(self, "pending", None) is not None and self.text().strip():
            gen, self.pending = self.pending, None
            self.painted.emit(gen, perf_counter())


class Overlay(QWidget):
    def __init__(self, s):
        super().__init__()
        self.s = s
        self.setObjectName("liveOverlay")
        self.setWindowTitle("Instant Interview AI · Overlay")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.box = QVBoxLayout(self)
        self.topline = QLabel()
        self.question = QLabel()
        self.partial = QLabel()
        self.answer = AnswerLabel()
        self.footer = QLabel()
        self.notice = QLabel()
        self.notice.hide()
        for label in (
            self.topline,
            self.question,
            self.partial,
            self.answer,
            self.footer,
            self.notice,
        ):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QScrollArea.NoFrame)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.area.setWidget(self.answer)
        self.area.viewport().setAutoFillBackground(False)
        self.answer.setAutoFillBackground(False)
        self.box.addWidget(self.topline)
        self.box.addWidget(self.partial)
        self.box.addWidget(self.question)
        self.box.addWidget(self.area, 1)
        self.box.addWidget(self.notice)
        row = QHBoxLayout()
        row.addWidget(self.footer, 1)
        row.addWidget(QSizeGrip(self), 0, Qt.AlignBottom | Qt.AlignRight)
        self.box.addLayout(row)
        self.setMinimumSize(300, 110)
        geom = s.geometry
        screen = QApplication.primaryScreen().availableGeometry()
        self.setGeometry(
            screen.x() + 40, screen.y() + 60, min(750, screen.width()), 220
        )
        if len(geom) == 4 and all(isinstance(v, int) for v in geom):
            self.setGeometry(*geom)
            if not any(
                sc.availableGeometry().intersects(self.geometry())
                for sc in QApplication.screens()
            ):
                self.move(screen.topLeft())
        self.config()
        self.activity(False, 0)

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
        self.box.setContentsMargins(*([s.padding] * 4))
        self.box.setSpacing(4)
        self.partial.setVisible(s.layout == "full")
        self.question.setVisible(s.layout != "minimal")
        self.footer.setVisible(s.layout == "full")
        self.setStyleSheet(
            f"QWidget {{background: transparent; color: {s.foreground};}} QLabel {{border: 0;}} QScrollBar:vertical {{width: 5px;}}"
        )
        self.answer.setAlignment(
            Qt.AlignTop
            | {
                "left": Qt.AlignLeft,
                "right": Qt.AlignRight,
                "center": Qt.AlignHCenter,
            }.get(s.alignment, Qt.AlignLeft)
        )
        for widget, size in (
            (self.answer, s.font_size),
            (self.question, 15),
            (self.partial, 13),
            (self.topline, 12),
            (self.footer, 12),
        ):
            font = widget.font()
            font.setFamily(s.family)
            font.setPixelSize(size)
            widget.setFont(font)
        if s.shadow and not self.answer.graphicsEffect():
            fx = QGraphicsDropShadowEffect()
            fx.setBlurRadius(3)
            fx.setOffset(0, 1)
            fx.setColor(QColor("#101820"))
            self.answer.setGraphicsEffect(fx)
        elif not s.shadow:
            self.answer.setGraphicsEffect(None)
        self.update()

    def activity(self, active, level):
        self.topline.setText(
            ("● " if active else "○ ")
            + tr(self.s, "Listening" if active else "Ready")
            + (f"   {level}%" if active else "")
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(self.s.background)
        color.setAlpha(round(255 * self.s.opacity / 100))
        painter.setBrush(color)
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(QRectF(self.rect()), 12, 12)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.windowHandle():
            self.windowHandle().startSystemMove()

    def display(self, gen, text, first):
        if first:
            self.answer.pending = gen
        self.answer.setText(text)
        bar = self.area.verticalScrollBar()
        bar.setValue(bar.maximum())

    def reset(self):
        self.notice.hide()
        self.answer.pending = None
        for w in (self.question, self.partial, self.answer, self.footer):
            w.clear()
