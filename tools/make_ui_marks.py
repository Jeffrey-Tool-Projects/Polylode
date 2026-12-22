"""The marks the window's style sheet draws (``polylode/extractor/ui``): a tick, a dash for "some", and two arrows.

    python tools/make_ui_marks.py

Each is written at 1x and 2x; Qt takes the ``@2x`` file on a scaled screen by itself.  PNG, not SVG: the packaged
program carries no SVG plugin.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen

OUT = Path(__file__).resolve().parents[1] / "polylode" / "extractor" / "ui"
SIZE = 14
MARKS = {"tick": ("#ffffff", 2.0, ((3, 7.4), (5.9, 10.2), (11, 4.2))),
         "some": ("#ffffff", 2.0, ((3.5, 7), (10.5, 7))),
         "down": ("#98a1b0", 1.6, ((3.5, 5.5), (7, 9), (10.5, 5.5))),
         "up": ("#98a1b0", 1.6, ((3.5, 8.5), (7, 5), (10.5, 8.5)))}


def main() -> int:
    application = QGuiApplication.instance() or QGuiApplication([])
    OUT.mkdir(exist_ok=True)
    for name, (colour, width, points) in MARKS.items():
        for scale, suffix in ((1, ""), (2, "@2x")):
            image = QImage(SIZE * scale, SIZE * scale, QImage.Format_ARGB32)
            image.fill(Qt.transparent)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.scale(scale, scale)
            painter.setPen(QPen(QColor(colour), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPolyline([QPointF(*point) for point in points])
            painter.end()
            image.save(str(OUT / f"{name}{suffix}.png"))
    del application
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
