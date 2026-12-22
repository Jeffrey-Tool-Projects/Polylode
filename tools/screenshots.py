"""The README's screenshots: the window in one language, taken through its own flows.

    python tools/screenshots.py [--language en] [--source gf2] [--pick c_LennaSSR01_slg_skin] [--out Description/Images]

The window is made with ``WA_DontShowOnScreen``: Qt draws it into its own buffer and ``grab()`` saves that, so
nothing appears on the desktop and nothing takes the focus.  The 3D view is a window of another process, which
``grab()`` leaves blank: the same view of the same file, drawn off-screen (``preview.Offscreen``), is put in its
place.  It runs a real scan of the source's install (the
scan job, with its progress bar caught part way), previews the row whose model name contains ``--pick`` (the
preview job and the 3D view), exports it with the ``--more`` rows after it (the queue caught part way), opens the
exported file in the model viewer, and shows the settings page.

It works from a scratch settings file: the pictures are published, so of the user's own settings only the shot
source's install folder is in it.  A source that needs a tool or a key file has to be given it with ``--tool
NAME=PATH``, and its path is then on the settings picture.  The scan and preview use the caches of wherever the data
folder is: set ``ISLANDLIFE_DERIVED_ROOT`` to the packaged program's (``%LOCALAPPDATA%\\Polylode``) to reuse
its bundle index and stores instead of building them again in the checkout.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def picture(window, panel=None, look: tuple[float, float] | None = None):
    """*window* as an image, with *panel*'s model drawn where its view is, turned to *look* (yaw, pitch)."""
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtGui import QPainter
    from polylode.extractor.preview import Offscreen, shown_copy
    image = window.grab()
    if panel is None or panel.container is None:
        return image
    place = QRect(panel.container.mapTo(window, QPoint(0, 0)), panel.container.size())
    view = Offscreen(place.width(), place.height())
    state = view.failure or view.load(shown_copy(panel.current))
    if state != "ready":
        raise SystemExit(f"{panel.current} did not load: {state}")
    if look is not None:
        view.root.look(*look)
    painter = QPainter(image)
    painter.drawImage(place, view.image())
    painter.end()
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", default="en")
    parser.add_argument("--source", default="gf2")
    parser.add_argument("--pick", default="c_LennaSSR01_slg_skin", help="part of the model name of the row to preview")
    parser.add_argument("--more", type=int, default=3, help="how many other models are exported with it")
    parser.add_argument("--out", type=Path,
                        help="Description/Images without it; the other languages in a folder of their own there")
    parser.add_argument("--tool", action="append", default=[], metavar="NAME=PATH", help="a tool or key file it needs")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "Description" / "Images"
        if args.language != "en":
            args.out /= args.language.replace("-", "_")

    from PySide6.QtCore import QItemSelectionModel, Qt
    from PySide6.QtWidgets import QAbstractItemView, QApplication
    from polylode.extractor import app as A
    from polylode.extractor import i18n
    from polylode.extractor import settings as S
    from polylode.extractor.preview import use_opengl

    saved = S.load()
    install = saved.install(args.source)
    if install is None or not install.is_dir():
        print(f"the {args.source} install is not set or not there: {install}")      # the scan would stop to ask
        return 1
    use_opengl()
    work = Path(tempfile.gettempdir()) / "Polylode"          # a plain name: it is on the pictures
    if work.exists():
        print(f"{work} is there already: a run that was cut short left it, or another one is going on")
        return 1
    output = work / "Exports"
    output.mkdir(parents=True)
    S.SETTINGS = work / "settings.json"                      # the copy: the user's own file is not written
    S.save(S.Settings(installs={args.source: str(install)}, tools=dict(row.split("=", 1) for row in args.tool),
                      language=args.language, output=str(output), formats=["glb", "fbx"]))

    qt = QApplication.instance() or QApplication([])
    A.apply_theme(qt)
    i18n.set_language(args.language)
    i18n.install(qt)
    window = A.Window()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.resize(args.width, args.height)
    window.show()
    A.retranslate()
    args.out.mkdir(parents=True, exist_ok=True)

    def pump(seconds: float, until=lambda: False) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            qt.processEvents()
            if until():
                return True
            time.sleep(0.02)
        return until()

    def shoot(name: str, panel=None, look=None, held=None) -> None:
        if held is None:
            pump(0.5)
            held = picture(window, panel, look)
        path = args.out / f"{name}.png"
        held.save(str(path))
        print(f"wrote {path}")

    page = next(window.pages.widget(i) for i in range(window.pages.count())
                if getattr(getattr(window.pages.widget(i), "source", None), "id", "") == args.source)
    window.nav.setCurrentRow(window.pages.indexOf(page))

    # the scan, caught while its bar counts; one too quick to count, as its bar was last seen
    page.scan()
    if page.process is None:
        print(f"the scan did not start: {page.status.text()}")
        return 1
    seen = []

    def counting() -> bool:
        bar = page.scan_bar.bar
        if page.process is not None and page.scan_bar.isVisible():
            seen[:] = [window.grab().toImage()]
        return bar.maximum() > 0 and bar.value() >= bar.maximum() // 4 and page.scan_bar.isVisible()
    pump(1800, lambda: page.process is None or counting())
    if seen:
        shoot("scan", held=seen[0])
    else:
        print("the scan showed no bar: no scan picture")
    if not pump(3600, lambda: page.process is None):
        print("the scan did not finish")
        return 1
    print(page.status.text())

    # a preview: the row, the preview job, the view once the file is in
    page.search.setText(args.pick)
    pump(0.3)
    if page.proxy.rowCount() == 0:
        print(f"no row has {args.pick!r}")
        return 1
    index = page.proxy.index(0, 0)
    page.table.selectionModel().setCurrentIndex(index, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
    page.preview()
    pump(600, lambda: page.preview_process is None)
    if not pump(120, lambda: page.preview_panel.loaded):
        print(f"the preview did not load: {page.preview_panel.caption.text()}")
        return 1
    page.search.setText("")
    pump(0.3)                                       # the whole list is laid out again before it can be scrolled
    page.table.scrollTo(page.table.currentIndex(), QAbstractItemView.PositionAtCenter)
    shoot("preview", page.preview_panel)

    # the export: this model and the rows after it, caught once the first file is written and others are not
    first = page.table.currentIndex().row()
    for row in range(first, min(first + 1 + args.more, page.proxy.rowCount())):
        page.table_model.itemFromIndex(page.proxy.mapToSource(page.proxy.index(row, 0))).setCheckState(Qt.Checked)
    page.export()
    pump(0.3)                                       # the queue opens under the list
    page.table.scrollTo(page.table.currentIndex(), QAbstractItemView.PositionAtCenter)

    def written():
        return [window.queue_list.item(i) for i in range(window.queue_list.count())
                if window.queue_list.item(i).data(A.STATE) == "done"]
    if pump(1800, lambda: written() or not window.running) and window.running:
        shoot("export", page.preview_panel, (0, 0))
    else:
        print("nothing was running any more once the first file was written: no export picture")
    pump(3600, lambda: not window.running and not window.pending)
    if not written():
        print("nothing was exported:\n" + window.log_view.toPlainText()[-2000:])
        return 1

    # the model viewer, on the exported file
    viewer = window.viewer_page
    window.queue_list.itemDoubleClicked.emit(written()[0])
    window.activity_button.click()                  # the queue put away: the picture is of the viewer
    pump(120, lambda: viewer.panel.loaded)
    shoot("viewer", viewer.panel, (35, -10))        # a three-quarter view

    window.nav.setCurrentRow(window.pages.indexOf(window.settings_page))
    shoot("settings")
    window.close()
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
