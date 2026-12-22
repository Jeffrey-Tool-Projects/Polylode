"""The introduction video: the window used the way a person uses it, recorded without showing it.

    python tools/intro_video.py [--language en] [--source endfield] [--pick pelica] [--out film.mp4 --poster film.jpg --loop film.webp]

Every step is the program's own: Steam is searched, the install is scanned, a model is previewed and exported by the
real jobs, and the exported file is opened in the viewer.  Waiting is shortened, and marked as such on the picture.
As in ``screenshots.py`` the window is never on the desktop, and the 3D view (another process's window, which
``grab()`` leaves blank) is drawn off-screen in its place.  The pointer and the captions are drawn on top.

It works from a scratch settings file and output folder; the scan and the previews use the caches of the data folder
(``ISLANDLIFE_DERIVED_ROOT``).  The film is encoded by Qt Multimedia (H.264).  ``--loop`` also writes a short, silent
animated picture (WebP) of the 3D part, for pages that do not play videos.  Without ``--out`` all three go where the
documents link them: ``Description/Videos/intro_<language>.mp4`` and ``Description/Images/intro_<language>.{jpg,webp}``.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FPS = 30
WIDTH, HEIGHT = 1920, 1080
SCALE = 1.45                                    # the window is drawn this much larger than its logical size
CLOSER = 0.84                                   # the film's camera, a turn of the wheel nearer than the view's own
LEFT, TOP, BAR = 30, 90, 90                     # where the window stands on the picture; the caption's height

TEXT = {
    "en": {
        "tagline": "Character models from your installed games", "formats": "glTF  ·  FBX  ·  Blender",
        "setup": ("Find your games", "Steam games are filled in for you"),
        "scan": ("Scan the install", "Every playable character is listed"),
        "preview": ("Preview a model", "Search, select a row, press Preview"),
        "turn": ("Look around", "Drag to turn, wheel to zoom"),
        "pose": ("Poses and expressions", "The character's own animations"),
        "shade": ("Shading", "Studio light or close to the game's look"),
        "export": ("Export", "Tick the models and export them together"),
        "viewer": ("Open the result", "Double-click a finished model"),
        "wire": ("Check the file", "Wireframe and file contents"),
        "faster": "sped up", "end": "Free and open source",
    },
    "zh-TW": {
        "tagline": "把已安裝遊戲的角色模型匯出來", "formats": "glTF  ·  FBX  ·  Blender",
        "setup": ("找到遊戲", "Steam 遊戲會自動填入"),
        "scan": ("掃描安裝", "列出所有可玩角色"),
        "preview": ("預覽模型", "搜尋、選一列、按「預覽」"),
        "turn": ("轉動查看", "拖曳旋轉，滾輪縮放"),
        "pose": ("姿勢與表情", "角色自己的動作"),
        "shade": ("著色", "攝影棚燈光，或接近遊戲的畫面"),
        "export": ("匯出", "勾選模型，一起匯出"),
        "viewer": ("開啟結果", "雙擊完成的模型"),
        "wire": ("檢查檔案", "線框與檔案內容"),
        "faster": "快轉", "end": "免費開放原始碼",
    },
}
ADDRESS = "github.com/Jeffrey-Tool-Projects/Polylode"
ORDER = ("setup", "scan", "preview", "turn", "pose", "shade", "export", "viewer", "wire")


def place_of(widget, window):
    """Where *widget* is on the window's picture."""
    from PySide6.QtCore import QPoint, QRect
    at = widget.mapTo(window, QPoint(0, 0))
    return QRect(*(round(v * SCALE) for v in (at.x(), at.y(), widget.width(), widget.height())))


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Model3D:
    """The model a panel shows, drawn off-screen at the panel's place with the panel's own view settings."""

    def __init__(self, panel, window):
        from polylode.extractor.preview import Offscreen, shown_copy
        from polylode.extractor.view_host import Poses
        self.panel, self.window = panel, window
        self.place = place_of(panel.container, window)
        self.view = Offscreen(self.place.width(), self.place.height())
        state = self.view.failure or self.view.load(shown_copy(panel.current), 120)
        if state != "ready":
            raise SystemExit(f"{panel.current} did not load: {state}")
        self.poses = Poses()
        self.names = self.poses.read(self.view.root)
        self.yaw, self.pitch, self.near, self.clock = 0.0, 0.0, 1.0, 0.0
        self.sent: dict = {}

    def pose(self, index: int, face: int = -1) -> None:
        self.poses.play(index)
        self.poses.express(face)
        self.clock = 0.0

    def draw(self, step: float):
        """The view *step* seconds later, as a picture."""
        for name, value in self.panel.root.values.items():
            if name in ("wireframe", "backdrop", "light", "characterStyle") and self.sent.get(name) != value:
                self.view.root.setProperty(name, value)
                self.sent[name] = value
        self.clock += step
        for k in (self.poses.pose, self.poses.face):
            if k >= 0:                          # played by the film's clock, not by the one on the wall
                _name, timeline, animation = self.poses.found[k]
                animation.stop()
                first, last = float(timeline.property("startFrame")), float(timeline.property("endFrame"))
                length = max(float(animation.property("duration") or 0), 1.0)
                timeline.setProperty("currentFrame", first + (self.clock * 1000 % length) / length * (last - first))
        root = self.view.root
        root.look(self.yaw, self.pitch)
        from PySide6.QtQml import QQmlExpression, qmlContext
        lift = min(0.6 * (1 - self.near), 0.4)                  # towards the face, the closer the more
        QQmlExpression(qmlContext(root), root, f"""camera.position = camera.position.times({self.near * CLOSER});
            origin.position = root.centre.plus(Qt.vector3d(0, (high.y - low.y) * {lift}, 0))""").evaluate()
        self.view.frame()
        self.view.frame()
        self.view.context.makeCurrent(self.view.surface)
        return self.view.target.toImage()

    def close(self) -> None:
        self.poses.clear()
        self.poses = self.view = None
        gc.collect()                            # a second off-screen view beside a living one ends the process


class Film:
    def __init__(self, qt, window, frames: Path, text: dict):
        self.qt, self.window, self.frames, self.text = qt, window, frames, text
        self.count, self.caption, self.model, self.tag = 0, None, None, ""
        #: (a picture of the 3D view, its widget): shown while the exports have the computer to themselves
        self.still = None
        self.pointer, self.pressed = (640.0, 330.0), 0.0
        self.marks: dict[str, int] = {}

    # -- time ----------------------------------------------------------------------------------------------
    def pump(self, seconds: float, until=lambda: False) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.qt.processEvents()
            if until():
                return True
            time.sleep(0.01)
        return until()

    def hold(self, seconds: float, each=None) -> None:
        """*seconds* of film; *each* is given how far along it is (0 to 1) before every frame."""
        total = max(round(seconds * FPS), 1)
        for n in range(total):
            if each is not None:
                each((n + 1) / total)
            self.qt.processEvents()
            self.shoot()

    def wait(self, until, show: float, limit: float) -> None:
        """What the window shows until *until* holds, squeezed into *show* seconds."""
        from PySide6.QtCore import QBuffer, QByteArray
        kept, every, started, last = [], 0.1, time.monotonic(), 0.0
        while not until():
            self.qt.processEvents()
            now = time.monotonic()
            if now - started > limit:
                raise SystemExit(f"waited {limit:.0f} s in vain")
            if now - last >= every:
                held = QByteArray()
                buffer = QBuffer(held)
                buffer.open(QBuffer.WriteOnly)
                self.window.grab().save(buffer, "PNG")
                kept.append(held)
                last = now
                if len(kept) > 300:
                    kept, every = kept[::2], every * 2
            time.sleep(0.01)
        took = time.monotonic() - started
        self.pump(0.2)
        if kept:
            from PySide6.QtGui import QImage
            total = round(min(show, max(took, 0.5)) * FPS)
            self.tag = self.text["faster"] if took > show * 1.2 else ""
            for n in range(total):
                self.shoot(QImage.fromData(kept[n * len(kept) // total]))
            self.tag = ""
        print(f"  waited {took:.1f} s", flush=True)

    # -- the pointer ----------------------------------------------------------------------------------------
    def at(self, widget, x: float = 0.5, y: float = 0.5) -> tuple[float, float]:
        from PySide6.QtCore import QPoint
        point = widget.mapTo(self.window, QPoint(round(widget.width() * x), round(widget.height() * y)))
        return float(point.x()), float(point.y())

    def move(self, to: tuple[float, float], seconds: float = 0.7, each=None) -> None:
        a = self.pointer

        def step(t):
            k = ease(t)
            self.pointer = (a[0] + (to[0] - a[0]) * k, a[1] + (to[1] - a[1]) * k)
            if each is not None:
                each(t)
        self.hold(seconds, step)

    def click(self, widget=None, act=None, to=None) -> None:
        """The pointer to *widget* (or the point *to*), a press, and *act* (the widget's own click without it)."""
        self.move(to or self.at(widget))
        self.hold(0.12, lambda t: setattr(self, "pressed", t))
        (act or widget.click)()
        self.hold(0.18, lambda t: setattr(self, "pressed", 1 - t))
        self.pressed = 0.0

    def type(self, edit, text: str) -> None:
        for n in range(len(text)):
            edit.setText(text[:n + 1])
            self.hold(0.09)

    # -- the picture ----------------------------------------------------------------------------------------
    def say(self, key: str) -> None:
        self.caption = key
        self.marks[key] = self.count
        print(f"{self.count / FPS:6.1f} s  {key}", flush=True)

    def shoot(self, held=None) -> None:
        from PySide6.QtCore import QPointF, QRectF, Qt
        from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
        image = QImage(WIDTH, HEIGHT, QImage.Format_RGB32)
        image.fill(QColor("#0b0d11"))
        painter = QPainter(image)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
        grabbed = held if held is not None else self.window.grab().toImage()
        grabbed.setDevicePixelRatio(1)
        painter.drawImage(LEFT, TOP, grabbed)
        if self.model is not None and held is None:
            painter.drawImage(self.model.place.translated(LEFT, TOP), self.model.draw(1 / FPS))
        elif self.still is not None:            # as the view fits a panel of another height: scaled by it
            picture, place = self.still[0], place_of(self.still[1], self.window).translated(LEFT, TOP)
            painter.save()
            painter.setClipRect(place)
            painter.fillRect(place, picture.pixelColor(2, 2))
            wide = picture.width() * place.height() / picture.height()
            painter.drawImage(QRectF(place.center().x() - wide / 2, place.y(), wide, place.height()), picture)
            painter.restore()
        painter.setPen(QPen(QColor("#2c313c"), 2))
        painter.drawRect(QRectF(LEFT - 1, TOP - 1, grabbed.width() + 2, grabbed.height() + 2))
        if self.caption:
            title, more = self.text[self.caption]
            number = str(ORDER.index(self.caption) + 1)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#2f6feb"))
            painter.drawEllipse(QPointF(LEFT + 26, BAR / 2), 24, 24)
            self._write(painter, number, QRectF(LEFT, 0, 52, BAR), 26, "#ffffff", bold=True, middle=True)
            used = self._write(painter, title, QRectF(LEFT + 68, 0, 1000, BAR), 34, "#ffffff", bold=True)
            self._write(painter, more, QRectF(LEFT + 68 + used + 26, 2, 1100, BAR), 26, "#98a1b0")
        if self.tag:
            self._write(painter, f"▶▶ {self.tag}", QRectF(WIDTH - LEFT - 400, 2, 400, BAR), 26, "#d29922", right=True)
        if held is None:
            x, y = LEFT + self.pointer[0] * SCALE, TOP + self.pointer[1] * SCALE
            if self.pressed:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(79, 140, 255, 110))
                painter.drawEllipse(QPointF(x, y), 34 * self.pressed, 34 * self.pressed)
            arrow = QPainterPath(QPointF(x, y))
            for dx, dy in ((0, 34), (8, 27), (14, 40), (20, 37), (14, 25), (25, 25)):
                arrow.lineTo(x + dx, y + dy)
            arrow.closeSubpath()
            painter.setPen(QPen(QColor("#101216"), 2.5))
            painter.setBrush(QColor("#ffffff"))
            painter.drawPath(arrow)
        painter.end()
        self._keep(image)

    def card(self, seconds: float, lines: list[tuple[str, int, str]]) -> None:
        """A title card: the program's mark over *lines* ``(text, size, colour)``, faded in and out."""
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QIcon, QImage, QPainter
        mark = QIcon(str(ROOT / "polylode" / "extractor" / "icon.ico")).pixmap(256, 256)
        mark.setDevicePixelRatio(1)
        total = round(seconds * FPS)
        for n in range(total):
            image = QImage(WIDTH, HEIGHT, QImage.Format_RGB32)
            image.fill(QColor("#0b0d11"))
            painter = QPainter(image)
            painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
            painter.setOpacity(ease(min(n / (0.4 * FPS), (total - 1 - n) / (0.3 * FPS))))
            painter.drawPixmap(QRectF(WIDTH / 2 - 100, 230, 200, 200).toRect(), mark)
            y = 470
            for text, size, colour in lines:
                self._write(painter, text, QRectF(0, y, WIDTH, size * 1.7), size, colour, bold=size > 40, middle=True)
                y += size * 1.9
            painter.end()
            self._keep(image)

    @staticmethod
    def _write(painter, text, box, size, colour, bold=False, middle=False, right=False) -> float:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QFont, QFontMetricsF
        font = QFont(["Segoe UI", "Microsoft JhengHei UI"])
        font.setPixelSize(size)
        font.setBold(bold)
        painter.setFont(font)
        painter.setPen(QColor(colour))
        side = Qt.AlignHCenter if middle else Qt.AlignRight if right else Qt.AlignLeft
        painter.drawText(box, side | Qt.AlignVCenter, text)
        return QFontMetricsF(font).horizontalAdvance(text)

    def _keep(self, image) -> None:
        image.save(str(self.frames / f"{self.count:05}.jpg"), "JPG", 96)
        self.count += 1


def encode(qt, frames: Path, target: Path, rate: int) -> None:
    """The numbered pictures of *frames* as an H.264 MP4."""
    from PySide6.QtCore import QSize, QUrl
    from PySide6.QtGui import QImage
    from PySide6.QtMultimedia import (QMediaCaptureSession, QMediaFormat, QMediaRecorder, QVideoFrame,
                                      QVideoFrameInput)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    session, recorder, feed = QMediaCaptureSession(), QMediaRecorder(), QVideoFrameInput()
    session.setRecorder(recorder)
    session.setVideoFrameInput(feed)
    kind = QMediaFormat(QMediaFormat.MPEG4)
    kind.setVideoCodec(QMediaFormat.VideoCodec.H264)
    recorder.setMediaFormat(kind)
    recorder.setVideoResolution(QSize(WIDTH, HEIGHT))
    recorder.setVideoFrameRate(FPS)
    recorder.setEncodingMode(QMediaRecorder.AverageBitRateEncoding)
    recorder.setVideoBitRate(rate)
    recorder.setOutputLocation(QUrl.fromLocalFile(str(target.resolve())))
    recorder.setAutoStop(True)
    recorder.record()
    pictures = sorted(frames.glob("*.jpg"))
    for n, path in enumerate([*pictures, None]):
        frame = QVideoFrame(QImage(str(path)).convertToFormat(QImage.Format_RGBA8888)) if path else QVideoFrame()
        if path:
            frame.setStartTime(n * 1_000_000 // FPS)
            frame.setEndTime((n + 1) * 1_000_000 // FPS)
        since = time.monotonic()
        while not feed.sendVideoFrame(frame):
            qt.processEvents()
            if recorder.error() != QMediaRecorder.NoError or time.monotonic() - since > 30:
                raise SystemExit(f"the film could not be encoded: {recorder.errorString() or 'no answer'}")
        qt.processEvents()
    since = time.monotonic()
    while recorder.recorderState() != QMediaRecorder.StoppedState and time.monotonic() - since < 60:
        qt.processEvents()
        time.sleep(0.01)
    if recorder.error() != QMediaRecorder.NoError or not target.is_file():
        raise SystemExit(f"the film could not be encoded: {recorder.errorString()}")
    print(f"wrote {target}: {len(pictures) / FPS:.0f} s, {target.stat().st_size / 1e6:.1f} MB")


def loop(frames: Path, first: int, last: int, target: Path, width: int = 960, rate: int = 12) -> None:
    """Frames *first* to *last* as an animated WebP, *width* wide."""
    from PIL import Image
    step = FPS // rate
    pictures = [Image.open(frames / f"{n:05}.jpg").convert("RGB").resize((width, width * HEIGHT // WIDTH),
                                                                         Image.LANCZOS)
                for n in range(first, last, step)]
    pictures[0].save(target, save_all=True, append_images=pictures[1:], duration=1000 * step // FPS, loop=0,
                     quality=72, method=6)
    print(f"wrote {target}: {len(pictures)} pictures, {target.stat().st_size / 1e6:.1f} MB")


def play(film: Film, window, source: str, pick: str, more: int, faces: list[str]) -> None:
    """The film's scenes."""
    from PySide6.QtCore import QItemSelectionModel, Qt
    from PySide6.QtWidgets import QSplitter
    text, settings = film.text, window.settings_page
    film.card(2.8, [("Polylode", 96, "#ffffff"), (text["tagline"], 38, "#c9d1dc"), (text["formats"], 32, "#6f9dff")])

    # the settings: the games found in Steam
    window.go(settings)
    film.pump(0.5)
    film.say("setup")
    film.hold(0.8)
    bar = settings.scroll.verticalScrollBar()
    end = min(bar.maximum(), max(settings.find_button.mapTo(settings.scroll.widget(), settings.find_button.rect()
                                                            .topLeft()).y() - 60, 0))
    film.move((760, 330), 0.9, lambda t: bar.setValue(round(end * ease(t))))
    film.click(settings.find_button)
    film.wait(settings.find_button.isEnabled, 1.0, 60)
    film.hold(1.6)

    # the scan
    page = next(window.pages.widget(i) for i in range(window.pages.count())
                if getattr(getattr(window.pages.widget(i), "source", None), "id", "") == source)
    row = window.nav.visualItemRect(window.nav.item(window.pages.indexOf(page))).center()
    spot = window.nav.viewport().mapTo(window, row)
    film.say("scan")
    film.click(act=lambda: window.go(page), to=(spot.x(), spot.y()))
    film.hold(0.6)
    film.click(page.scan_button, act=page.scan)
    if page.process is None:
        raise SystemExit(f"the scan did not start: {page.status.text()}")
    film.wait(lambda: page.process is None, 3.5, 3600)
    print(page.status.text())
    film.hold(1.6)

    # one model: found, converted, turned, with more room for it than the list has
    split = next(s for s in page.findChildren(QSplitter) if s.isAncestorOf(page.preview_panel))
    split.setSizes([split.width() // 2, split.width() // 2])
    film.say("preview")
    film.click(page.search, act=page.search.setFocus)
    film.type(page.search, pick)
    film.pump(0.3)
    if page.proxy.rowCount() == 0:
        raise SystemExit(f"no row has {pick!r}")
    index = page.proxy.index(0, 1)
    cell = page.table.viewport().mapTo(window, page.table.visualRect(index).center())
    film.click(to=(cell.x(), cell.y()), act=lambda: page.table.selectionModel().setCurrentIndex(
        page.proxy.index(0, 0), QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows))
    panel = page.preview_panel
    if not panel.loaded:
        film.click(page.preview_button, act=page.preview)
        film.wait(lambda: page.preview_process is None and panel.loaded, 3.0, 1200)
    else:
        film.pump(30, lambda: panel.loaded)
    if not panel.loaded:
        raise SystemExit(f"the preview did not load: {panel.caption.text()}")
    model = film.model = Model3D(panel, window)
    film.hold(0.8)
    film.say("turn")
    middle = film.at(panel.container, 0.62, 0.45)
    film.move(middle, 0.5)

    def turn(start, by, tilt=0.0):
        def step(t):
            model.yaw = start + by * ease(t)
            model.pitch = tilt * math.sin(math.pi * t)
            film.pressed = 0.5 if t < 1 else 0.0
        return step
    film.move((middle[0] - 150, middle[1] + 20), 2.6, turn(0, 360, -12))
    model.yaw = 0.0
    film.hold(0.9, lambda t: setattr(model, "near", 1 - 0.6 * ease(t)))
    film.hold(1.4, lambda t: setattr(model, "yaw", 18 * math.sin(2 * math.pi * t)))
    film.hold(0.8, lambda t: setattr(model, "near", 0.4 + 0.6 * ease(t)))
    model.near = 1.0

    # its poses, an expression, the shading
    if model.names:
        film.say("pose")
        calm = [n for n, name in enumerate(model.names) if n and ("loop" in name.lower() or "idle" in name.lower())] \
            or list(range(1, len(model.names)))
        for number in dict.fromkeys(calm[k] for k in (len(calm) // 4, 3 * len(calm) // 4, 0) if calm):
            film.click(panel.pose_list, act=lambda n=number: (panel.pose_list.setCurrentIndex(n), model.pose(n)))
            film.hold(1.7, lambda t: setattr(model, "yaw", 24 * math.sin(math.pi * t)))
        shown = [n for part in faces for n, name in enumerate(model.poses.expressions) if part in name]
        if shown:
            film.hold(0.7, lambda t: setattr(model, "near", 1 - 0.74 * ease(t)))
            for number in shown:
                film.click(panel.expression_list, act=lambda n=number: (
                    panel.expression_list.setCurrentIndex(n + 1), model.poses.express(n)))
                film.hold(1.3)
            model.poses.express(-1)
            panel.expression_list.setCurrentIndex(0)
            film.hold(0.7, lambda t: setattr(model, "near", 0.26 + 0.74 * ease(t)))
            model.near = 1.0
    film.say("shade")
    current = panel.style_list.currentIndex()
    styles = [i for i in range(panel.style_list.count()) if source in str(panel.style_list.itemData(i))]
    if styles:
        film.click(panel.style_list, act=lambda: panel.style_list.setCurrentIndex(styles[0]))
        film.hold(1.8, lambda t: setattr(model, "yaw", -30 * math.sin(math.pi * t)))
        film.click(panel.style_list, act=lambda: panel.style_list.setCurrentIndex(current))
        film.hold(0.5)

    # several exported together
    film.say("export")
    page.search.setText("")
    film.hold(0.4)
    chosen = [page.table.currentIndex().row()]
    page.table.scrollTo(page.table.currentIndex())
    top = max(page.table.rowAt(4), 0)
    chosen = (chosen + [r for r in range(top, page.proxy.rowCount()) if r not in chosen])[:1 + more]
    for number in chosen:
        box = page.proxy.index(number, 0)
        spot = page.table.viewport().mapTo(window, page.table.visualRect(box).topLeft())
        item = page.table_model.itemFromIndex(page.proxy.mapToSource(box))
        film.click(to=(spot.x() + 14, spot.y() + 14), act=lambda i=item: i.setCheckState(Qt.Checked))
    film.move(film.at(page.export_button))
    film.still = (model.draw(0), panel.container)
    model.close()
    film.model = None
    film.click(page.export_button, act=page.export)
    film.wait(lambda: not window.running and not window.pending, 5.0, 3600)
    film.hold(1.6)

    # the result, opened
    from polylode.extractor import app as A
    done = [window.queue_list.item(i) for i in range(window.queue_list.count())
            if window.queue_list.item(i).data(A.STATE) == "done"]
    if not done:
        raise SystemExit("nothing was exported:\n" + window.log_view.toPlainText()[-2000:])
    film.say("viewer")
    spot = window.queue_list.viewport().mapTo(window, window.queue_list.visualItemRect(done[0]).center())
    film.move((spot.x(), spot.y()))
    film.still = None
    film.click(to=(spot.x(), spot.y()), act=lambda: window.queue_list.itemDoubleClicked.emit(done[0]))
    viewer = window.viewer_page
    if window.activity.isVisible():
        window.activity_button.click()
    film.pump(180, lambda: viewer.panel.loaded)
    film.pump(1.0)
    model = film.model = Model3D(viewer.panel, window)
    film.hold(2.4, lambda t: setattr(model, "yaw", 50 * ease(t)))
    film.say("wire")
    film.click(viewer.wireframe)
    film.hold(2.4, lambda t: setattr(model, "yaw", 50 + 200 * ease(t)))
    film.click(viewer.wireframe)
    film.hold(1.2, lambda t: setattr(model, "yaw", 250 + 110 * ease(t)))
    model.close()
    film.model = None
    film.card(3.2, [("Polylode", 84, "#ffffff"), (text["end"], 36, "#c9d1dc"), (ADDRESS, 34, "#6f9dff")])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", default="en", choices=sorted(TEXT))
    parser.add_argument("--source", default="endfield")
    parser.add_argument("--pick", default="pelica", help="what is typed in the search box; the first row found is shown")
    parser.add_argument("--more", type=int, default=2, help="how many other models are exported with it")
    parser.add_argument("--faces", nargs="*", default=["mouth_laugh_a", "eye_happy_l_R"],
                        help="parts of the names of the expressions shown")
    parser.add_argument("--out", type=Path, help="Description/Videos/intro_<language>.mp4 without it")
    parser.add_argument("--poster", type=Path, help="a picture of the film, for the page's player")
    parser.add_argument("--loop", type=Path, help="an animated WebP of the part with the 3D model")
    parser.add_argument("--rate", type=int, default=1_100_000, help="bits per second")
    parser.add_argument("--frames", type=Path, help="keep the pictures in this folder")
    args = parser.parse_args()
    if args.out is None:
        name, media = f"intro_{args.language.replace('-', '_')}", ROOT / "Description"
        args.out = media / "Videos" / f"{name}.mp4"
        args.poster = args.poster or media / "Images" / f"{name}.jpg"
        args.loop = args.loop or media / "Images" / f"{name}.webp"

    os.environ["QT_SCALE_FACTOR"] = str(SCALE)
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from polylode.extractor import app as A
    from polylode.extractor import i18n
    from polylode.extractor import settings as S
    from polylode.extractor.preview import use_opengl
    saved = S.load()
    use_opengl()
    work = Path(tempfile.gettempdir()) / "Polylode"
    if work.exists():
        print(f"{work} is there already: a run that was cut short left it, or another one is going on")
        return 1
    (work / "Exports").mkdir(parents=True)
    frames = args.frames or work / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.jpg"):
        old.unlink()
    S.SETTINGS = work / "settings.json"                      # the copy: the user's own file is not written
    S.save(replace(saved, language=args.language, output=str(work / "Exports"), formats=["glb", "fbx"], window={},
                   installs={key: "" for key in saved.installs},
                   tools={key: path if key in ("dotnet", "animestudio") else "" for key, path in saved.tools.items()},
                   parallel_exports=2, export_shaders=False))
    qt = QApplication.instance() or QApplication([])
    A.apply_theme(qt)
    i18n.set_language(args.language)
    i18n.install(qt)
    window = A.Window()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.resize(round((WIDTH - 2 * LEFT) / SCALE), round((HEIGHT - TOP - 15) / SCALE))
    window.show()
    A.retranslate()
    film = Film(qt, window, frames, TEXT[args.language])
    try:
        play(film, window, args.source, args.pick, args.more, args.faces)
        if args.poster:
            shutil.copy2(frames / f"{film.marks['turn'] + 15:05}.jpg", args.poster)
        if args.loop:
            loop(frames, film.marks["turn"], film.marks["export"], args.loop)
        encode(qt, frames, args.out, args.rate)
    finally:
        window.close()
        qt.processEvents()
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
