"""The window's shared parts: a job's output as lines, a path field, the navigation's rows, an empty page's card."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QProcess, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QStyle, QStyledItemDelegate,
    QVBoxLayout, QWidget,
)

from .i18n import put, tr
from .sources import PathSpec
from .theme import C


class Lines:
    """A process's output as whole lines: a read can end inside a line (or a UTF-8 character), and that part
    waits for the rest instead of being parsed as a line of its own."""

    def __init__(self):
        self.pending = b""

    def feed(self, data: bytes) -> list[str]:
        self.pending += bytes(data)
        *complete, self.pending = self.pending.split(b"\n")
        return [line.rstrip(b"\r").decode("utf-8", "replace") for line in complete]

    def rest(self) -> list[str]:
        """What is left when the process has ended (a last line without a newline)."""
        left, self.pending = self.pending, b""
        return [left.rstrip(b"\r").decode("utf-8", "replace")] if left.strip() else []


def failed_start(process: QProcess) -> bool:
    return process.error() == QProcess.ProcessError.FailedToStart


def kill_tree(process: QProcess) -> None:
    """*process* and everything it started, stopped: a job's workers, reader or Blender would outlive it.  What they
    shared is unlocked by the system (``sources.shared_writes``)."""
    import psutil
    pid = process.processId()
    try:
        children = psutil.Process(pid).children(recursive=True) if pid > 0 else []
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    process.kill()                          # the job first: it would start another worker for one that is gone
    for child in children:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def text_label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


class Elided(QLabel):
    """A line that gives way to what is beside it: cut in its middle to the width it has, whole in its tooltip."""

    def __init__(self, name: str = ""):
        super().__init__()
        self.setObjectName(name)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.contentsRect(), Qt.AlignVCenter | Qt.AlignLeft,
                         self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, self.contentsRect().width()))


class PathRow(QWidget):
    """A path's name, whether it is there, and its field with a browse button."""

    def __init__(self, spec: PathSpec, value: str, on_change):
        super().__init__()
        self.spec = spec
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(text_label(spec.label, "fieldLabel", wrap=True), 1)
        self.mark = QLabel()
        top.addWidget(self.mark)
        layout.addLayout(top)
        line = QHBoxLayout()
        self.edit = QLineEdit(value)
        self.edit.setPlaceholderText(spec.hint)
        self.edit.setToolTip(spec.hint)
        self.edit.textChanged.connect(lambda _text: (self._check(), on_change()))
        line.addWidget(self.edit, 1)
        browse = QPushButton("瀏覽…")
        browse.clicked.connect(self._browse)
        line.addWidget(browse)
        layout.addLayout(line)
        self._check()

    def _browse(self) -> None:
        if self.spec.kind == "dir":
            chosen = QFileDialog.getExistingDirectory(self, tr(self.spec.label), self.edit.text())
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, tr(self.spec.label), self.edit.text())
        if chosen:
            self.edit.setText(chosen)

    def _check(self) -> None:
        text = self.value()
        path = Path(text) if text else None
        ok = path is not None and (path.is_dir() if self.spec.kind == "dir" else path.is_file())
        put(self.mark, "✓ 找到了" if ok else "✗ 路徑不存在" if text else "未設定")
        self.mark.setStyleSheet(f"color: {C['ok' if ok else 'bad' if text else 'faint']}")

    def value(self) -> str:
        return self.edit.text().strip()


class EmptyState(QFrame):
    """What a page shows before it has anything to list: what to do, and the button that does it."""

    def __init__(self, title: str, body: str, action: str, on_action):
        super().__init__()
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(10)
        layout.addStretch(2)
        self.title = text_label(title, "emptyTitle", wrap=True)
        self.body = text_label(body, "muted", wrap=True)
        for label in (self.title, self.body):
            label.setAlignment(Qt.AlignCenter)
            layout.addWidget(label)
        self.action = QPushButton(action)
        self.action.setObjectName("primary")
        self.action.clicked.connect(lambda _on: on_action())
        layout.addSpacing(6)
        layout.addWidget(self.action, 0, Qt.AlignHCenter)
        layout.addStretch(3)


class NavDelegate(QStyledItemDelegate):
    """A navigation row: its name, a count or a "working" dot at its end, and the group's name over a group's first."""

    CAPTION, BADGE, BUSY = Qt.UserRole + 1, Qt.UserRole + 2, Qt.UserRole + 3
    ROW, HEAD = 38, 30

    def sizeHint(self, option, index) -> QSize:
        return QSize(0, self.ROW + (self.HEAD if index.data(self.CAPTION) else 0))

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        area = QRect(option.rect)
        caption = index.data(self.CAPTION)
        if caption:
            small = QFont(option.font)
            small.setPointSizeF(8.5)
            painter.setFont(small)
            painter.setPen(QColor(C["faint"]))
            painter.drawText(area.adjusted(16, 0, -8, -(area.height() - self.HEAD) - 4),
                             Qt.AlignLeft | Qt.AlignBottom, tr(caption))
            area.setTop(area.top() + self.HEAD)
        box = area.adjusted(8, 2, -8, -2)
        selected = bool(option.state & QStyle.State_Selected)
        if selected or option.state & QStyle.State_MouseOver:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(C["accent_soft"] if selected else C["surface"]))
            painter.drawRoundedRect(box, 7, 7)
        if selected:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(C["accent"]))
            painter.drawRoundedRect(QRect(box.left(), box.top() + 9, 3, box.height() - 18), 1.5, 1.5)
        right = box.right() - 10
        painter.setFont(option.font)
        if index.data(self.BUSY):
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(C["accent_hover"]))
            painter.drawEllipse(right - 8, box.center().y() - 3, 8, 8)
            right -= 16
        elif index.data(self.BADGE):
            badge = str(index.data(self.BADGE))
            width = option.fontMetrics.horizontalAdvance(badge)
            painter.setPen(QColor(C["muted"]))
            painter.drawText(QRect(right - width, box.top(), width + 2, box.height()), Qt.AlignVCenter, badge)
            right -= width + 8
        painter.setPen(QColor("#ffffff" if selected else C["text"]))
        name = QRect(box.left() + 14, box.top(), right - box.left() - 14, box.height())
        painter.drawText(name, Qt.AlignVCenter | Qt.AlignLeft,
                         option.fontMetrics.elidedText(index.data(Qt.DisplayRole) or "", Qt.ElideRight, name.width()))
        painter.restore()
