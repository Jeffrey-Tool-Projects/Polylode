"""The window's own behaviour: what it keeps between starts, its queue's stop and retry, its state shown."""
import json
import sys
import time
from pathlib import Path

import pytest

from polylode.extractor import i18n
from polylode.extractor import settings as S
from polylode.extractor.sources import Model


@pytest.fixture
def open_window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("ISLANDLIFE_DERIVED_ROOT", str(tmp_path / "derived"))
    from PySide6.QtWidgets import QApplication
    from polylode.extractor import app as A
    monkeypatch.setattr(S, "SETTINGS", tmp_path / "settings.json")
    qt = QApplication.instance() or QApplication([])
    out = tmp_path / "out"
    out.mkdir()
    S.save(S.Settings(output=str(out), parallel_exports=1))
    windows = []

    def make():
        windows.append(A.Window())
        return A, windows[-1]
    yield make
    for window in windows:
        window.pending.clear()
        for process in list(window.running):
            process.kill()
            process.waitForFinished(3000)
        window.close()
    i18n.set_language("zh-TW")
    del qt


def _until(done, seconds=20):
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        QApplication.instance().processEvents()
        time.sleep(0.01)
    assert done()


def _page(window, ident="gf2"):
    return next(window.pages.widget(i) for i in range(window.pages.count())
                if getattr(getattr(window.pages.widget(i), "source", None), "id", "") == ident)


def _models(*names):
    return [Model("gf2", f"c_{name}", name, "x") for name in names]


def _worker(tmp_path, body):
    script = tmp_path / "worker.py"
    script.write_text(body, encoding="utf-8")
    return lambda job: [sys.executable, str(script), str(job)]


def test_a_finished_scan_is_listed_at_the_next_start_until_its_paths_change(open_window, tmp_path):
    from polylode.extractor import scans
    A, window = open_window()
    page = _page(window)
    scans.keep(page.source, window.settings, _models("A", "B"))
    A, window = open_window()
    page = _page(window)
    assert not page.models                                     # read when the page is first seen
    window.go(page)
    window.show()
    assert [m.ident for m in page.models] == ["c_A", "c_B"] and "重新掃描" in page.status.text()
    assert page.body.currentIndex() == 1
    assert window.nav.item(window.pages.indexOf(page)).data(A.NavDelegate.BADGE) == "2"
    window.settings.installs["gf2"] = str(tmp_path / "elsewhere")
    assert scans.kept(page.source, window.settings) is None
    (tmp_path / "scans" / "gf2.json").write_text("{", encoding="utf-8")
    assert scans.kept(page.source, S.load()) is None           # unreadable: as if there were none


def test_a_scan_again_keeps_the_ticks_and_a_failed_one_the_list(open_window, monkeypatch, tmp_path):
    A, window = open_window()
    page = _page(window)
    page._list(_models("A", "B"))
    page.table_model.item(1, 0).setCheckState(A.Qt.Checked)
    assert page.export_button.isEnabled() and "1" in page.ticked_count.text()
    monkeypatch.setattr(page, "ask_install", lambda: True)
    monkeypatch.setattr(page, "ask_tools", lambda: True)
    command = _worker(tmp_path, "print('ERROR 讀不到安裝'.encode().decode('utf-8', 'replace'))\nraise SystemExit(1)\n")
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    monkeypatch.setattr(A.jobs, "scan_command", lambda source, settings: command(settings))
    page.scan()
    assert page.scan_button.text() == "停止掃描" and not page.export_button.isEnabled()
    _until(lambda: page.process is None)
    assert "讀不到安裝" in page.status.text() and page.status.property("state") == "bad"
    assert len(page.models) == 2 and window.activity_button.isChecked()          # the log is opened on it
    page._list(_models("C", "B"))
    ticked = [page.models[row].ident for row in range(2)
              if page.table_model.item(row, 0).checkState() == A.Qt.Checked]
    assert ticked == ["c_B"]


def test_only_the_ticked_rows_are_listed_when_asked(open_window):
    A, window = open_window()
    page = _page(window)
    page._list(_models("A", "B", "C"))
    page.table_model.item(2, 0).setCheckState(A.Qt.Checked)
    page.only_ticked.setChecked(True)
    assert page.proxy.rowCount() == 1 and page.proxy.index(0, 2).data() == "c_C"
    page.only_ticked.setChecked(False)
    assert page.proxy.rowCount() == 3


def test_the_queue_skips_what_it_holds_and_stops_and_retries(open_window, monkeypatch, tmp_path):
    A, window = open_window()
    slow = _worker(tmp_path, "import time\nprint('PROGRESS 1 4 x', flush=True)\ntime.sleep(60)\n")
    monkeypatch.setattr(A.jobs, "command", slow)
    window.queue(_models("A", "B"))
    window.queue(_models("A", "B"))                            # both already there: two jobs would write one file
    assert window.queue_list.count() == 2 and window.queued == 2
    _until(lambda: "25%" in window.queue_list.item(0).text())
    window._stop(window._items("waiting", "running"))
    _until(lambda: not window.running)
    assert [window.queue_list.item(i).text()[0] for i in range(2)] == ["⊘", "⊘"]
    assert window.finished == 2 and window.failed == 0 and not window.pending
    monkeypatch.setattr(A.jobs, "command", _worker(tmp_path, "print('ERROR no mesh')\nraise SystemExit(1)\n"))
    window.retry_failed()
    _until(lambda: not window.running and not window.pending)
    assert [window.queue_list.item(i).data(A.STATE) for i in range(2)] == ["failed", "failed"]
    assert window.queue_list.item(0).toolTip() == "no mesh" and "2 個失敗" in window.summary.text()
    window.clear_ended()
    assert window.queue_list.count() == 0


def test_a_preview_that_fails_leaves_nothing_in_the_cache(open_window, monkeypatch, tmp_path):
    from polylode.extractor import preview
    A, window = open_window()
    page = _page(window)
    model, = _models("A")
    page._list([model])
    page.table.setCurrentIndex(page.proxy.index(0, 0))
    monkeypatch.setattr(page, "ask_tools", lambda: True)
    monkeypatch.setattr(A.jobs, "command", _worker(tmp_path, (
        "import json, pathlib, sys\n"
        "out = pathlib.Path(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))['output'])\n"
        "(out / 'half.glb').write_bytes(b'glTF')\nprint('ERROR broken')\nraise SystemExit(1)\n")))
    page.preview()
    assert page.preview_button.text() == "停止轉換"
    _until(lambda: page.preview_process is None)
    assert preview.cached(model) is None and "broken" in page.preview_panel.caption.text()


def test_the_window_opens_as_it_was_left_and_keeps_what_was_saved_meanwhile(open_window, tmp_path):
    A, window = open_window()
    window.go(_page(window, "wuwa"))
    window.show_activity(True)
    saved = S.load()
    saved.language = "ko"                                      # another window's change
    S.save(saved)
    window.close()
    kept = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert kept["language"] == "ko" and kept["window"]["source"] == "wuwa"
    A, window = open_window()
    assert window.pages.currentWidget().source.id == "wuwa" and window.activity_button.isChecked()


def test_the_backdrop_button_works_in_another_language(open_window):
    A, window = open_window()
    i18n.set_language("en")
    A.retranslate()
    viewer = window.viewer_page
    viewer._toggle_backdrop()
    assert viewer.backdrop.text() == "Light background"
    viewer._toggle_backdrop()
    assert viewer.backdrop.text() == "Dark background"


def test_the_marks_the_style_sheet_names_are_there():
    import re
    from pathlib import Path
    from polylode.extractor import theme
    named = {Path(path) for path in re.findall(r'url\("([^"]+)"\)', theme.STYLE)}
    assert len(named) == 4
    for path in named:
        assert path.is_file() and path.with_name(f"{path.stem}@2x.png").is_file()


def test_the_games_found_in_steam_fill_only_empty_fields(open_window, monkeypatch, tmp_path):
    from polylode.extractor import settings_page as P
    A, window = open_window()
    page = window.settings_page
    page.set_path("gf2", str(tmp_path))
    found = tmp_path / "game"
    monkeypatch.setattr(P.locate, "steam_installs", lambda marker: [found])
    page.find_games()
    _until(page.find_button.isEnabled)
    assert S.load().installs["gf2"] == str(tmp_path) and S.load().installs["endfield"] == str(found)


@pytest.mark.parametrize("language", ["en", "zh-CN", "ja", "ko"])
def test_every_path_of_the_settings_page_is_translated(language):
    """A path's name, hint and explanation are data of its source: one left out of the catalogue shows as Chinese."""
    from polylode.extractor import settings_page
    from polylode.extractor.sources import registry
    catalogue = json.loads(Path(i18n.__file__).with_name("i18n.json").read_text(encoding="utf-8"))
    specs = [settings_page.BLENDER, settings_page.PAGES, *(spec for source in registry().values() for spec in source.paths)]
    texts = {text for spec in specs for text in (spec.label, spec.hint, spec.explain)
             if any("\u4e00" <= letter <= "\u9fff" for letter in text)}
    assert texts and not [text for text in texts if not catalogue.get(text, {}).get(language)]


def test_the_keys_and_the_double_click_of_the_guide(open_window, monkeypatch, tmp_path):
    A, window = open_window()
    from PySide6.QtTest import QTest
    page, key, control = _page(window), A.Qt, A.Qt.ControlModifier
    previews, scans_, opened = [], [], []
    monkeypatch.setattr(page, "preview", lambda *a: previews.append(page._selected().ident))
    monkeypatch.setattr(A.SourcePage, "scan", lambda self: scans_.append(self.source.id))
    monkeypatch.setattr(window, "open_model", opened.append)
    page._list(_models("A", "B", "C"))
    window.go(page)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)

    page.table.setFocus()
    page.table.selectRow(1)
    QTest.keyClick(page.table, key.Key_Space)
    assert [page.table_model.item(row, 0).checkState() == key.Checked for row in range(3)] == [False, True, False]
    QTest.keyClick(page.table, key.Key_Return)
    assert previews == ["c_B"]
    QTest.keyClick(window, key.Key_F5)
    assert scans_ == ["gf2"]
    QTest.keyClick(window, key.Key_F, control)
    assert page.search.hasFocus()
    shown = window.activity.isVisible()
    QTest.keyClick(window, key.Key_J, control)
    assert window.activity.isVisible() is not shown
    QTest.keyClick(window, key.Key_1, control)
    assert window.pages.currentIndex() == 0
    QTest.keyClick(window, key.Key_Comma, control)
    assert window.pages.currentWidget() is window.settings_page

    written = tmp_path / "out" / "a.glb"
    monkeypatch.setattr(A.jobs, "command",
                        _worker(tmp_path, f"open({str(written)!r}, 'wb').close()\nprint('OUTPUT ' + {str(written)!r})\n"))
    window.queue(_models("A"))
    _until(lambda: not window.running and not window.pending)
    window.show_activity(True)
    A.QApplication.processEvents()
    where = window.queue_list.visualItemRect(window.queue_list.item(0)).center()
    QTest.mouseClick(window.queue_list.viewport(), key.LeftButton, pos=where)
    QTest.mouseDClick(window.queue_list.viewport(), key.LeftButton, pos=where)
    assert opened == [written]


def test_an_outfits_own_word_follows_the_language_in_the_list_the_queue_and_the_caption(open_window):
    A, window = open_window()
    page = _page(window)
    page._list([Model("gf2", "c_A", "A", "已轉換"), Model("gf2", "c_B", "B", "")])
    words = lambda: {page.table_model.item(row, 0).text(): page.table_model.item(row, 1).text() for row in range(2)}
    assert words() == {"A": "已轉換", "B": ""}
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QListWidgetItem
    item = QListWidgetItem()
    item.setData(Qt.UserRole, page.models[0])
    window.queue_list.addItem(item)
    window._state(item, "done")
    i18n.set_language("en")
    A.retranslate()
    converted = i18n.tr("已轉換")
    assert converted != "已轉換" and words() == {"A": converted, "B": ""}
    assert converted in item.text() and "已轉換" not in item.text()
    assert A.named(page.models[0]) == f"A　{converted}" and A.named(page.models[1]) == "B"
    page._list(page.models)                              # listed while that language is on
    assert words()["A"] == converted
    panel = page.preview_panel
    panel._list_expressions(["smile"])
    assert panel.expression_list.itemText(0) == i18n.tr("無") != "無"


def test_a_file_shown_again_is_loaded_again(open_window, tmp_path):
    """An export written over the last one, opened by a double click: the view had its path already and kept the old
    model, with the pose list emptied for the new one."""
    from polylode.extractor import preview as PV
    _app, window = open_window()
    panel = window.viewer_page.panel
    glb = PV.triangle_glb(tmp_path / "x.glb")
    for _ in range(2):
        panel.show_file(glb, "x.glb")
        assert panel.pose_list.count() == 0
        _until(lambda: panel.loaded and panel.pose_list.count() == len(PV.TRIANGLE_POSES))
        assert panel.pose_list.count() == len(PV.TRIANGLE_POSES)
