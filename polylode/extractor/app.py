"""The window: name the paths, scan an install, tick models, export them; every scan and export in its own process."""
from __future__ import annotations

import json
import re
import tempfile
import time
from html import escape
from pathlib import Path

from PySide6.QtCore import QByteArray, QEvent, QProcess, QSortFilterProxyModel, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QKeySequence, QShortcut, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QInputDialog,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QSplitter, QStackedWidget, QTableView, QVBoxLayout, QWidget,
)

from . import i18n, jobs, locate, scans
from .i18n import put, tr
from . import settings as S
from .preview import PreviewPanel, adopt, cache_folder, cached, fresh_folder, preview_settings
from .settings_page import PARALLEL_MOST, SettingsPage
from .sources import Model, PathSpec, registry
from .stepbar import StepBar
from .theme import C, apply_theme, restyle
from .widgets import Elided, EmptyState, Lines, NavDelegate, failed_start, kill_tree, text_label

TITLE = "Polylode"
#: drawn by ``tools/make_extractor_icon.py``; the packaged program's own icon is its ``icon.ico``
ICON = Path(__file__).with_name("icon.png")


class ModelFilter(QSortFilterProxyModel):
    """The rows the search leaves; with :attr:`ticked_only`, of the ticked ones."""

    ticked_only = False

    def show_ticked(self, only: bool) -> None:
        self.ticked_only = only
        self.invalidate()

    def filterAcceptsRow(self, row, parent) -> bool:
        if self.ticked_only and self.sourceModel().item(row, 0).checkState() != Qt.Checked:
            return False
        return super().filterAcceptsRow(row, parent)


class SourcePage(QWidget):
    """One source: scan its install, filter, tick models, queue them."""

    def __init__(self, window, source):
        super().__init__()
        self.window_ = window
        self.source = source
        self.models: list[Model] = []
        #: what the scan now running has listed: shown when it is done, the earlier list staying until then
        self.found: list[Model] = []
        self.process: QProcess | None = None
        self.preview_process: QProcess | None = None
        self.keys_settings_file: Path | None = None
        self.scanning = self.stopped = self.preview_stopped = self.looked = self._ticking = False
        self.scan_error = self.preview_error = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 10)
        top = QHBoxLayout()
        top.addWidget(text_label(source.label, "title"))
        top.addStretch(1)
        self.keys_button = None
        self.download_keys_button = None
        if source.id == "wuwa":
            self.keys_button = QPushButton("自動取得 AES 金鑰")
            self.keys_button.setObjectName("flat")
            self.keys_button.clicked.connect(self.discover_keys)
            top.addWidget(self.keys_button)
            self.download_keys_button = QPushButton("下載公開 AES 金鑰…")
            self.download_keys_button.setObjectName("flat")
            self.download_keys_button.clicked.connect(self.download_keys)
            top.addWidget(self.download_keys_button)
        self.scan_button = QPushButton("掃描安裝")
        self.scan_button.setToolTip("讀取安裝資料夾，列出可以匯出的模型（F5）")
        self.scan_button.clicked.connect(self._scan_clicked)
        top.addWidget(self.scan_button)
        layout.addLayout(top)
        self.status = text_label("尚未掃描", "statusLine", wrap=True)
        layout.addWidget(self.status)
        self.scan_bar = StepBar()
        layout.addWidget(self.scan_bar)

        self.table_model = QStandardItemModel(0, 3)
        self.table_model.setHorizontalHeaderLabels(["角色", "衣裝／版本", "模型編號"])
        self.proxy = ModelFilter()
        self.proxy.setSourceModel(self.table_model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.proxy.setFilterKeyColumn(-1)

        listing = QWidget()
        left = QVBoxLayout(listing)
        left.setContentsMargins(0, 0, 0, 0)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜尋角色、衣裝或編號…")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Ctrl+F")
        self.search.textChanged.connect(self.proxy.setFilterFixedString)
        filters.addWidget(self.search, 1)
        filters.addSpacing(8)
        self.only_ticked = QCheckBox("只看勾選的")
        self.only_ticked.toggled.connect(self.proxy.show_ticked)
        filters.addWidget(self.only_ticked)
        filters.addSpacing(8)
        # one box for all the rows listed (those the search leaves): ticked when every one is, part-ticked when some
        # are; a click ticks them all, or, when every one already is, none
        self.tick_all = QCheckBox("全選")
        self.tick_all.setTristate(True)
        self.tick_all.setToolTip("勾選或取消勾選列出的所有模型（有搜尋時只算搜尋到的）")
        self.tick_all.clicked.connect(lambda _on: self._tick_all_clicked())
        self.tick_all.setEnabled(False)
        filters.addWidget(self.tick_all)
        left.addLayout(filters)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.AscendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.doubleClicked.connect(lambda _index: self.preview())
        self.table.selectionModel().currentRowChanged.connect(lambda _now, _before: self._row_chosen())
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._row_menu)
        self.table.installEventFilter(self)
        left.addWidget(self.table, 1)
        actions = QHBoxLayout()
        self.ticked_count = text_label("沒有勾選模型", "pill")
        actions.addWidget(self.ticked_count)
        self.destination = Elided("muted")
        actions.addWidget(self.destination, 1)
        change = QPushButton("變更…")
        change.setObjectName("flat")
        change.setToolTip("變更輸出資料夾與匯出格式")
        change.clicked.connect(lambda: self.window_.open_settings("output"))
        actions.addWidget(change)
        self.export_button = QPushButton("匯出勾選的模型")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self.export)
        actions.addWidget(self.export_button)
        left.addLayout(actions)

        side = QWidget()
        right = QVBoxLayout(side)
        right.setContentsMargins(0, 0, 0, 0)
        views = QHBoxLayout()
        self.preview_button = QPushButton("預覽")
        self.preview_button.setToolTip("轉出選取那一列的 .glb 並在右邊顯示（雙擊一列也可以）")
        self.preview_button.clicked.connect(lambda _on: self._preview_clicked())
        views.addWidget(self.preview_button)
        self.again_button = QPushButton("重新轉換")
        self.again_button.setToolTip("不用之前的預覽，重新轉換選取那一列並顯示（程式或遊戲檔更新後用）")
        self.again_button.clicked.connect(lambda: self.preview(again=True))
        views.addWidget(self.again_button)
        views.addStretch(1)
        right.addLayout(views)
        self.preview_panel = PreviewPanel()
        right.addWidget(self.preview_panel, 1)

        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(14)
        split.addWidget(listing)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setChildrenCollapsible(False)
        self.empty = EmptyState("還沒有模型清單", "", "掃描安裝", self.scan)
        self.body = QStackedWidget()
        self.body.addWidget(self.empty)
        self.body.addWidget(split)
        layout.addWidget(self.body, 1)

        self.table_model.itemChanged.connect(lambda _item: self._sync())
        for signal in (self.proxy.rowsInserted, self.proxy.rowsRemoved, self.proxy.modelReset, self.proxy.layoutChanged):
            signal.connect(lambda *_a: self._sync())
        self._sync()

    # -- what the page shows of its state ----------------------------------------------------------------------
    def say(self, text: str, state: str = "") -> None:
        """The status line: *state* "ok" or "bad" colours it."""
        put(self.status, text)
        if self.status.property("state") != state:
            self.status.setProperty("state", state)
            restyle(self.status)

    def _sync(self) -> None:
        """The counts, buttons and card as the page now stands."""
        if self._ticking:
            return
        self._sync_tick_all()
        rows = self.table_model.rowCount()
        ticked = sum(self.table_model.item(row, 0).checkState() == Qt.Checked for row in range(rows))
        busy, previewing = self.process is not None, self.preview_process is not None
        self.body.setCurrentIndex(1 if rows else 0)
        put(self.empty.title, "掃描中…" if self.scanning else "還沒有模型清單")
        put(self.empty.body, "掃描完成後，模型會列在這裡。" if self.scanning else
            "掃描會讀取遊戲的安裝資料夾，列出可以預覽和匯出的模型；不會改動遊戲檔案。還沒設定資料夾時會先請你選。")
        self.empty.action.setVisible(not busy)
        put(self.scan_button, "停止掃描" if self.scanning else "重新掃描" if rows else "掃描安裝")
        self.scan_button.setEnabled(self.scanning or not (busy or previewing))
        for button in (self.keys_button, self.download_keys_button):
            if button is not None:
                button.setEnabled(not (busy or previewing))
        chosen = self._selected() is not None
        put(self.preview_button, "停止轉換" if previewing else "預覽")
        self.preview_button.setEnabled(previewing or (chosen and not busy))
        self.again_button.setEnabled(chosen and not busy and not previewing)
        put(self.ticked_count, f"已勾選 {ticked} 個" if ticked else "沒有勾選模型")
        if self.ticked_count.property("state") != ("on" if ticked else ""):
            self.ticked_count.setProperty("state", "on" if ticked else "")
            restyle(self.ticked_count)
        self.export_button.setEnabled(bool(ticked) and not busy)
        settings = self.window_.settings
        kinds = " / ".join(kind.upper() for kind in settings.formats)
        put(self.destination, f"{kinds or '—'} → {settings.output}" if settings.output else "還沒有選輸出資料夾")
        self.destination.setToolTip(settings.output)
        self.window_.mark(self, str(rows) if rows else "", busy or previewing)

    def _row_chosen(self) -> None:
        self._sync()
        self._show_cached()

    def showEvent(self, event) -> None:
        """The first time the page is seen, the list its last scan made (``scans``), when there is one."""
        super().showEvent(event)
        if not self.looked:
            self.looked = True
            before = scans.kept(self.source, self.window_.settings) if not self.models and self.process is None else None
            if before is not None:
                self._list(before[0])
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(before[1]))
                self.say(f"{len(self.models)} 個模型，{when} 掃描；遊戲更新後請重新掃描")
        self._sync()

    def eventFilter(self, watched, event) -> bool:
        """In the table: Space ticks every row selected (or unticks them, when all are), Enter previews."""
        if watched is self.table and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key_Space:
                self._tick_rows(self._selected_items())
                return True
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.preview()
                return True
        return super().eventFilter(watched, event)

    def _selected_items(self) -> list:
        return [self.table_model.itemFromIndex(self.proxy.mapToSource(index))
                for index in self.table.selectionModel().selectedRows(0)]

    def _row_menu(self, where) -> None:
        if not self.table.indexAt(where).isValid():
            return
        model, items = self._selected(), self._selected_items()
        menu = QMenu(self)
        menu.addAction(tr("預覽"), self.preview).setEnabled(self.again_button.isEnabled())
        menu.addAction(tr("重新轉換"), lambda: self.preview(again=True)).setEnabled(self.again_button.isEnabled())
        menu.addSeparator()
        every = all(item.checkState() == Qt.Checked for item in items)
        menu.addAction(tr("取消勾選" if every else "勾選"), lambda: self._tick_rows(items))
        menu.addAction(tr("只匯出這些"), lambda: self._export([self.models[item.data(Qt.UserRole)] for item in items])) \
            .setEnabled(bool(items) and self.process is None)
        menu.addSeparator()
        menu.addAction(tr("複製模型編號"), lambda: QApplication.clipboard().setText(model.ident))
        folder = self.window_.folder_of(model)
        menu.addAction(tr("開啟匯出的資料夾"), lambda: open_folder(folder)).setEnabled(folder is not None and folder.is_dir())
        menu.exec(self.table.viewport().mapToGlobal(where))

    # -- what a scan and a conversion need ---------------------------------------------------------------------
    def ask_install(self) -> bool:
        """Before a scan: the source's install folders, asked for when unset, gone or without the game's data;
        the games Steam's libraries hold are offered first (``locate``). False when none was given."""
        settings = self.window_.settings
        for spec in (spec for spec in self.source.paths if spec.install):
            current = settings.installs.get(spec.key, "")
            if current and Path(current).is_dir() and (not spec.marker or locate.game_root(Path(current), spec.marker)):
                continue
            chosen, other = "", tr("選擇其他資料夾…")
            found = locate.steam_installs(spec.marker) if spec.marker else []
            if found:
                picked, ok = QInputDialog.getItem(self, tr(f"選擇{spec.label}"), tr("在 Steam 遊戲庫找到："),
                                                  [str(p) for p in found] + [other], 0, False)
                if not ok:
                    self.say(f"還沒有選{spec.label}，沒有掃描", "bad")
                    return False
                chosen = "" if picked == other else picked
            if not chosen:
                chosen = QFileDialog.getExistingDirectory(self, tr(f"選擇{spec.label}（{spec.hint}）"), current)
            if not chosen:
                self.say(f"還沒有選{spec.label}，沒有掃描", "bad")
                return False
            if spec.marker:
                root = locate.game_root(Path(chosen), spec.marker)
                if root is None:
                    self.say(f"{chosen} 裡找不到唯一一份 {spec.marker}，沒有掃描", "bad")
                    return False
                chosen = str(root)
            self.window_.settings_page.set_path(spec.key, chosen)
        return True

    def ask_tools(self, skip_keys: bool = False) -> bool:
        """Before a scan, a preview or an export: each tool the source cannot convert without
        (``PathSpec.required``), when unset or gone, is the one the program carries, one already on this
        computer (``find_tool``), or asked for.  False when one was not given."""
        from . import bundled
        settings = self.window_.settings
        for spec in (spec for spec in self.source.paths if spec.required and not spec.install
                     and not (skip_keys and spec.key == "wuwa_keys")
                     and not (spec.key == "silver_palace_keys" and settings.tool("silver_palace_scenes"))):
            current = settings.tool(spec.key)
            if current is not None and (current.is_dir() if spec.kind == "dir" else current.is_file()):
                continue
            if current is None and spec.bundled and getattr(bundled, spec.bundled)() is not None:
                continue                                    # an empty field: the one this program carries
            finder = getattr(self.source, "find_tool", None)
            found = finder(spec.key, settings) if finder is not None else None
            if found is not None:                           # one the user already has: asked for only without
                self.window_.settings_page.set_path(spec.key, str(found))
                self.window_.log(f"[{self.source.label}] 找到{spec.label}：{found}")
                continue
            chosen = self._ask_tool(spec, current)
            if not chosen:
                self.say(f"還沒有選{spec.label}，沒有轉換", "bad")
                return False
            self.window_.settings_page.set_path(spec.key, str(chosen))
        self.window_.settings_page._save()
        return True

    def _how(self, spec: PathSpec) -> str | None:
        """How the user gives *spec*: "file" or "paste" after its explanation (``PathSpec.explain``), or None."""
        if not spec.explain:
            return "file"
        box = QMessageBox(QMessageBox.Icon.Information, tr(spec.label), tr(spec.explain), parent=self)
        choose = box.addButton(tr("選擇檔案…"), QMessageBox.ButtonRole.AcceptRole)
        paste = box.addButton(tr("貼上金鑰…"), QMessageBox.ButtonRole.ActionRole) if spec.pasted else None
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        return "file" if clicked is choose else "paste" if paste is not None and clicked is paste else None

    def _ask_tool(self, spec: PathSpec, current: Path | None) -> Path | None:
        """*spec* from the user — a file or folder chosen, or text pasted (``PathSpec.pasted``) — checked by the
        source (``tool_problem``) and asked again until it passes or the user stops."""
        problem_of = getattr(self.source, "tool_problem", None)
        while True:
            how = self._how(spec)
            if how is None:
                return None
            if how == "paste":
                text, ok = QInputDialog.getMultiLineText(self, tr(spec.label), tr("貼上金鑰字串，或整個金鑰檔的 JSON："))
                if not ok or not text.strip():
                    continue
                try:
                    return getattr(self.source, f"paste_{spec.key}")(text)
                except ValueError as wrong:
                    QMessageBox.warning(self, tr(spec.label), tr(str(wrong)))
                    continue
            title = tr(f"選擇{spec.label}") + (f"（{tr(spec.hint)}）" if spec.hint else "")
            start = str(current.parent) if current is not None else ""
            chosen = (QFileDialog.getExistingDirectory(self, title, start) if spec.kind == "dir"
                      else QFileDialog.getOpenFileName(self, title, start)[0])
            if not chosen:
                if not spec.explain:
                    return None
                continue
            problem = problem_of(spec.key, Path(chosen)) if problem_of is not None else None
            if problem is None:
                return Path(chosen)
            QMessageBox.warning(self, tr(spec.label), tr(problem))

    # -- the scan ----------------------------------------------------------------------------------------------
    def _scan_clicked(self) -> None:
        if not self.scanning:
            self.scan()
        elif QMessageBox.question(self, TITLE, "要停止掃描嗎？還沒寫下的進度下次要重做。") == QMessageBox.StandardButton.Yes \
                and self.scanning:
            self.stopped = True
            kill_tree(self.process)

    def scan(self) -> None:
        if self.process is not None or self.preview_process is not None:
            return
        self.window_.settings_page._save()
        if not self.ask_install() or not self.ask_tools():
            return
        settings_file = Path(tempfile.gettempdir()) / f"extractor_scan_{self.source.id}.json"
        S.save(self.window_.settings, settings_file)
        self.found, self.scan_error, self.stopped, self.scanning = [], "", False, True
        self.say("掃描中…")
        self.scan_bar.start("掃描中")
        self.process = QProcess(self)
        self.lines = Lines()
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._scan_output)
        self.process.finished.connect(self._scan_done)
        self.process.errorOccurred.connect(lambda _error: failed_start(self.process) and self._scan_done(-1, None))
        program, *arguments = jobs.scan_command(self.source.id, settings_file)
        self._sync()
        self.process.start(program, arguments)

    def _scan_output(self) -> None:
        self._scan_lines(self.lines.feed(self.process.readAllStandardOutput()))

    def _scan_lines(self, lines: list[str]) -> None:
        for line in lines:
            if self.scan_bar.take(line):
                continue
            if line.startswith("MODEL "):
                self.found.append(Model(**json.loads(line[6:])))
            else:
                kind, _, text = line.partition(" ")
                if kind == "ERROR" and text.strip():
                    self.scan_error = text.strip()          # a traceback's last line says what it was
                shown = text if kind == "LOG" else f"錯誤：{text}" if kind == "ERROR" else line
                self.window_.log(f"[{self.source.label}] {shown}")

    def _scan_done(self, code: int, status) -> None:
        if self.process is None:
            return
        self._scan_lines(self.lines.rest())
        crashed = status == QProcess.ExitStatus.CrashExit
        if code == -1:
            self.scan_error = self.process.errorString()
            self.window_.log(f"[{self.source.label}] 無法啟動掃描：{self.scan_error}")
        self.scan_bar.stop()
        self.process.deleteLater()
        self.process, self.scanning = None, False
        if code == 0 and not crashed:
            self._list(self.found)
            scans.keep(self.source, self.window_.settings, self.models)
            self.say(f"找到 {len(self.models)} 個可匯出的模型", "ok" if self.models else "")
        elif self.stopped:
            self.say("已停止掃描")
        else:
            self.say(f"掃描失敗：{self.scan_error}" if self.scan_error else "掃描失敗，見下方記錄", "bad")
            self.window_.show_activity(True)
        self._sync()

    def relabel(self) -> None:
        """The outfits' own words (``已轉換``) in the language now chosen."""
        for row in range(self.table_model.rowCount()):
            model = self.models[self.table_model.item(row, 0).data(Qt.UserRole)]
            self.table_model.item(row, 1).setText(tr(model.outfit))

    def _list(self, models: list[Model]) -> None:
        """*models* in the table instead of what it held; a model ticked before stays ticked."""
        rows = [self.table_model.item(row, 0) for row in range(self.table_model.rowCount())]
        ticked = {self.models[item.data(Qt.UserRole)].ident for item in rows if item.checkState() == Qt.Checked}
        self._ticking = True                     # one update of the counts at the end, not one a row
        self.table.setSortingEnabled(False)
        try:
            self.table_model.removeRows(0, self.table_model.rowCount())
            self.models = list(models)
            for number, model in enumerate(self.models):
                row = [QStandardItem(model.character), QStandardItem(tr(model.outfit)), QStandardItem(model.ident)]
                row[0].setCheckable(True)
                row[0].setCheckState(Qt.Checked if model.ident in ticked else Qt.Unchecked)
                row[0].setData(number, Qt.UserRole)
                for item in row:
                    item.setEditable(False)
                self.table_model.appendRow(row)
        finally:
            self.table.setSortingEnabled(True)
            self._ticking = False
        self._sync()

    def download_keys(self) -> None:
        if self.process is not None or self.preview_process is not None:
            return
        if self.window_.process is not None or self.window_.pending:
            self.say("請等待匯出完成再取得 AES 金鑰")
            return
        from ..core.paths import _platform_user_root
        from ..wuthering_waves.keys import PUBLIC_URL
        message = tr("從第三方公開來源下載 AES 金鑰？\n\n來源：{0}\n專案：https://github.com/yarik0chka/wuwa-keys\n儲存位置：{1}\n\n程式會以選定的本機遊戲驗證金鑰；失敗時保留原有檔案。").format(
            PUBLIC_URL, _platform_user_root() / "wuwa_aes_key.json")
        answer = QMessageBox.question(self, tr("下載公開 AES 金鑰…"), message,
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self._start_keys(public=True)

    def discover_keys(self) -> None:
        self._start_keys(public=False)

    def _start_keys(self, public: bool) -> None:
        if self.process is not None or self.preview_process is not None:
            return
        if self.window_.process is not None or self.window_.pending:
            self.say("請等待匯出完成再取得 AES 金鑰")
            return
        self.window_.settings_page._save()
        if not self.ask_install() or not self.ask_tools(skip_keys=True):
            return
        fd, name = tempfile.mkstemp(prefix="extractor_wuwa_keys_", suffix=".json")
        import os
        os.close(fd)
        self.keys_settings_file = Path(name)
        S.save(self.window_.settings, self.keys_settings_file)
        self.keys_written = None
        self.say("正在取得 AES 金鑰…")
        self.process = QProcess(self)
        self.lines = Lines()
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._keys_output)
        self.process.finished.connect(self._keys_done)
        self.process.errorOccurred.connect(lambda _error: failed_start(self.process) and self._keys_done(-1, None))
        program, *arguments = (jobs.keys_command(self.keys_settings_file, public=True) if public
                               else jobs.keys_command(self.keys_settings_file))
        self._sync()
        self.process.start(program, arguments)

    def _keys_output(self) -> None:
        self._keys_lines(self.lines.feed(self.process.readAllStandardOutput()))

    def _keys_lines(self, lines: list[str]) -> None:
        for line in lines:
            kind, _, text = line.partition(" ")
            if kind == "OUTPUT":
                self.keys_written = Path(text)
            else:
                self.window_.log(f"[{self.source.label}] {tr(text)}")

    def _keys_done(self, code: int, status) -> None:
        if self.process is None:
            return
        self._keys_output()
        self._keys_lines(self.lines.rest())
        self.keys_settings_file.unlink(missing_ok=True)
        self.keys_settings_file = None
        from .wuwa_source import is_keys_file
        ok = (code == 0 and status != QProcess.ExitStatus.CrashExit and self.keys_written is not None
              and is_keys_file(self.keys_written))
        if ok:
            self.window_.settings_page.set_path("wuwa_keys", str(self.keys_written))
            self.window_.settings_page._save()
        elif code == -1:
            self.window_.log(f"[{self.source.label}] {self.process.errorString()}")
        self.say("AES 金鑰已取得" if ok else "取得 AES 金鑰失敗，見下方記錄", "ok" if ok else "bad")
        if not ok:
            self.window_.show_activity(True)
        self.process.deleteLater()
        self.process = None
        self._sync()

    def stop_key_discovery(self) -> None:
        if self.process is not None and self.keys_settings_file is not None:
            kill_tree(self.process)
            self.process.waitForFinished(3000)

    # -- the preview -------------------------------------------------------------------------------------------
    def _selected(self) -> Model | None:
        index = self.table.currentIndex()
        if not index.isValid():
            return None
        item = self.table_model.item(self.proxy.mapToSource(index).row(), 0)
        return self.models[item.data(Qt.UserRole)]

    def _show_cached(self) -> None:
        """A row whose preview was made before is shown at once; any other leaves the view as it is."""
        model = self._selected()
        path = cached(model) if model is not None else None
        if path is not None and self.preview_process is None:
            self.preview_panel.show_file(path, f"{named(model)}（之前的預覽）")

    def _preview_clicked(self) -> None:
        if self.preview_process is None:
            self.preview()
        else:
            self.preview_stopped = True
            kill_tree(self.preview_process)

    def preview(self, again: bool = False) -> None:
        """The selected row as a turnable model: from the cache, or converted to .glb by a job of its own —
        *again*: converted even when cached, into a folder of its own that replaces the cached one when done."""
        model = self._selected()
        if model is None:
            QMessageBox.information(self, TITLE, "先在表格選一列。")
            return
        path = None if again else cached(model)
        if path is not None:
            self.preview_panel.show_file(path, f"{named(model)}（之前的預覽）")
            return
        if self.preview_process is not None or self.process is not None:
            return
        self.window_.settings_page._save()
        if not self.ask_tools():
            return
        folder = fresh_folder(model) if again else cache_folder(model)
        if again and folder.exists():
            import shutil
            shutil.rmtree(folder, ignore_errors=True)       # what an earlier try left
        folder.mkdir(parents=True, exist_ok=True)
        job = jobs.write_job(Path(tempfile.gettempdir()) / f"extractor_preview_{model.source}.json", model,
                             preview_settings(self.window_.settings), folder, ["glb"])
        self.preview_model, self.preview_written, self.preview_again = model, None, again
        self.preview_error, self.preview_stopped = "", False
        self.preview_panel.show_message(f"轉換 {named(model)} 以預覽（第一次要幾十秒到幾分鐘）…")
        self.preview_panel.steps.start("轉換模型以預覽")
        self.preview_process = QProcess(self)
        self.preview_lines = Lines()
        self.preview_process.setProcessChannelMode(QProcess.MergedChannels)
        self.preview_process.readyReadStandardOutput.connect(self._preview_output)
        self.preview_process.finished.connect(self._preview_done)
        self.preview_process.errorOccurred.connect(
            lambda _error: failed_start(self.preview_process) and self._preview_done(-1, None))
        program, *arguments = jobs.command(job)
        self.window_.log(f"重新轉換預覽 {model.ident}" if again else f"預覽 {model.ident}")
        self._sync()
        self.preview_process.start(program, arguments)

    def _preview_output(self) -> None:
        self._preview_lines(self.preview_lines.feed(self.preview_process.readAllStandardOutput()))

    def _preview_lines(self, lines: list[str]) -> None:
        for line in lines:
            if self.preview_panel.steps.take(line):
                continue
            kind, _, text = line.partition(" ")
            if kind == "OUTPUT" and text.endswith(".glb"):
                self.preview_written = Path(text)
            elif kind == "ERROR":
                self.window_.log(f"  預覽錯誤：{text}")
                self.preview_error = text.strip() or self.preview_error

    def _preview_done(self, code: int, status) -> None:
        if self.preview_process is None:
            return
        self._preview_lines(self.preview_lines.rest())
        model, written = self.preview_model, self.preview_written
        self.preview_panel.steps.stop()
        if code == 0 and written is not None and written.is_file():
            if self.preview_again:
                written = adopt(model, written)
            self.preview_panel.show_file(written, named(model))
        else:
            # what it had written is not a preview: left in the cache, it was shown as one the next time
            import shutil
            shutil.rmtree(fresh_folder(model) if self.preview_again else cache_folder(model), ignore_errors=True)
            if code == -1:
                self.preview_panel.show_message(f"無法啟動預覽：{self.preview_process.errorString()}")
            elif self.preview_stopped:
                self.preview_panel.show_message("已停止轉換")
            else:
                self.preview_panel.show_message(f"預覽失敗：{self.preview_error or '沒有寫出 .glb'}")
        self.preview_process.deleteLater()
        self.preview_process = None
        self._sync()

    # -- ticks and the export ----------------------------------------------------------------------------------
    def _listed(self) -> list:
        """The first-column items of the rows listed now (the search's)."""
        return [self.table_model.itemFromIndex(self.proxy.mapToSource(self.proxy.index(row, 0)))
                for row in range(self.proxy.rowCount())]

    def _tick(self, items: list, state) -> None:
        self._ticking = True                     # one update of the box at the end, not one a row
        try:
            for item in items:
                item.setCheckState(state)
        finally:
            self._ticking = False
        self._sync()

    def _tick_rows(self, items: list) -> None:
        """*items* ticked, or unticked when every one already is."""
        if items:
            every = all(item.checkState() == Qt.Checked for item in items)
            self._tick(items, Qt.Unchecked if every else Qt.Checked)

    def _tick_all_clicked(self) -> None:
        listed = self._listed()
        every = bool(listed) and all(item.checkState() == Qt.Checked for item in listed)
        self._tick(listed, Qt.Unchecked if every else Qt.Checked)

    def _sync_tick_all(self) -> None:
        """The box shows whether every row listed is ticked, some are, or none."""
        listed = self._listed()
        ticked = sum(item.checkState() == Qt.Checked for item in listed)
        state = Qt.Checked if listed and ticked == len(listed) else Qt.PartiallyChecked if ticked else Qt.Unchecked
        self.tick_all.blockSignals(True)
        self.tick_all.setCheckState(state)
        self.tick_all.blockSignals(False)
        self.tick_all.setEnabled(bool(listed))

    def export(self) -> None:
        if self.process is not None:
            return
        chosen = [self.models[self.table_model.item(row, 0).data(Qt.UserRole)]
                  for row in range(self.table_model.rowCount())
                  if self.table_model.item(row, 0).checkState() == Qt.Checked]
        if not chosen:
            QMessageBox.information(self, TITLE, "先勾選要匯出的模型。")
            return
        self._export(chosen)

    def _export(self, models: list[Model]) -> None:
        if self.ask_tools():
            self.window_.queue(models)


def named(model: Model) -> str:
    """The character and the outfit, as the lists and captions name a model."""
    return f"{model.character}　{tr(model.outfit)}" if model.outfit else model.character


def open_folder(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


#: a queue row's state → what stands before its name
MARKS = {"waiting": "⏳", "running": "▶", "done": "✓", "failed": "✗", "stopped": "⊘"}
STATE, FILES, WHY = Qt.UserRole + 1, Qt.UserRole + 2, Qt.UserRole + 3
#: a log line that says something went wrong (in the source language, before it is turned)
WRONG = re.compile(r"錯誤：|失敗|無法啟動|Traceback")


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setWindowIcon(QIcon(str(ICON)))
        self.setAcceptDrops(True)
        # fitted to the screen it opens on: 1280 × 800 at most, and never past 90 % of what is free
        screen = QApplication.primaryScreen()
        free = screen.availableGeometry() if screen is not None else None
        self.resize(min(1280, int(free.width() * 0.9)) if free else 1280,
                    min(800, int(free.height() * 0.9)) if free else 800)
        self.settings = S.load()
        # the games first; what another project converted is for the few who have it
        self.sources = dict(sorted(registry().items(), key=lambda row: row[0] == "converted"))
        self.pending: list[QListWidgetItem] = []
        #: the export jobs running: their process → (queue row, its unfinished output)
        self.running: dict = {}
        self.queued = self.finished = self.failed = 0

        side = QFrame()
        side.setObjectName("side")
        self.side = side
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 8)
        side_layout.setSpacing(0)
        side_layout.addWidget(text_label(TITLE, "brand"))
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setItemDelegate(NavDelegate(self.nav))
        self.nav.setMouseTracking(True)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_layout.addWidget(self.nav, 1)

        self.pages = QStackedWidget()
        self._activity_parts()
        self.settings_page = SettingsPage(self.settings, self.sources, retranslate)
        for source in self.sources.values():
            self._add_page(source.label, SourcePage(self, source))
        from .viewer import ViewerPage
        self.viewer_page = ViewerPage(self)
        self._add_page("模型檢視器", self.viewer_page)
        self._add_page("設定", self.settings_page)
        self.nav.item(0).setData(NavDelegate.CAPTION, "遊戲")
        self.nav.item(self.pages.indexOf(self.viewer_page)).setData(NavDelegate.CAPTION, "工具")
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)

        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(self.pages)
        self.split.addWidget(self.activity)
        # the page takes what the window gains
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setChildrenCollapsible(False)
        self.split.setSizes([520, 240])
        main = QWidget()
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addWidget(self.split, 1)
        main_layout.addWidget(self.strip)
        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        body_layout.addWidget(side)
        body_layout.addWidget(main, 1)
        self.setCentralWidget(body)
        self.fit_nav()
        self._shortcuts()
        self._restore()
        self._sync_queue()

    def _add_page(self, label: str, page: QWidget) -> None:
        self.nav.addItem(label)
        self.pages.addWidget(page)

    def _activity_parts(self) -> None:
        """The queue and log (:attr:`activity`, closed until wanted) and the strip under the window that opens them."""
        self.activity = QWidget()
        panel = QHBoxLayout(self.activity)
        panel.setContentsMargins(20, 6, 20, 10)
        panel.setSpacing(14)
        left = QVBoxLayout()
        head = QHBoxLayout()
        head.addWidget(text_label("匯出佇列", "section"))
        head.addStretch(1)
        self.stop_button = QPushButton("停止全部")
        self.stop_button.clicked.connect(self.stop_all)
        self.retry_button = QPushButton("重試失敗的")
        self.retry_button.clicked.connect(self.retry_failed)
        self.clear_button = QPushButton("清除已結束的")
        self.clear_button.clicked.connect(self.clear_ended)
        for button in (self.stop_button, self.retry_button, self.clear_button):
            button.setObjectName("flat")
            head.addWidget(button)
        left.addLayout(head)
        self.queue_list = QListWidget()
        self.queue_list.setMinimumHeight(44)     # two rows: the window still fits a small screen with the queue open
        self.queue_list.setToolTip("雙擊完成的模型在檢視器開啟；右鍵有更多動作")
        self.queue_list.itemDoubleClicked.connect(self._open_exported)
        self.queue_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.queue_list.customContextMenuRequested.connect(self._queue_menu)
        left.addWidget(self.queue_list, 1)
        self.job_bar = StepBar()
        left.addWidget(self.job_bar)
        panel.addLayout(left, 1)
        right = QVBoxLayout()
        head = QHBoxLayout()
        head.addWidget(text_label("記錄", "section"))
        head.addStretch(1)
        copy = QPushButton("複製記錄")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.log_view.toPlainText()))
        clear = QPushButton("清除記錄")
        clear.clicked.connect(lambda: self.log_view.clear())
        for button in (copy, clear):
            button.setObjectName("flat")
            head.addWidget(button)
        right.addLayout(head)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("log")
        self.log_view.setMinimumHeight(44)
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        right.addWidget(self.log_view, 1)
        panel.addLayout(right, 1)
        self.activity.hide()

        self.strip = QFrame()
        self.strip.setObjectName("strip")
        strip = QHBoxLayout(self.strip)
        strip.setContentsMargins(20, 5, 12, 5)
        strip.setSpacing(12)
        self.summary = text_label("", "muted")
        strip.addWidget(self.summary)
        self.progress = QProgressBar()
        self.progress.setObjectName("thin")
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setMaximumWidth(260)
        self.progress.hide()                         # nothing queued yet
        strip.addWidget(self.progress, 1)
        strip.addStretch(1)
        self.folder_button = QPushButton("開啟輸出資料夾")
        self.folder_button.clicked.connect(lambda: open_folder(Path(self.settings.output)))
        strip.addWidget(self.folder_button)
        self.activity_button = QPushButton("佇列與記錄")
        self.activity_button.setCheckable(True)
        self.activity_button.setToolTip("Ctrl+J")
        self.activity_button.toggled.connect(self.show_activity)
        strip.addWidget(self.activity_button)
        for button in (self.folder_button, self.activity_button):
            button.setObjectName("flat")

    def show_activity(self, on: bool) -> None:
        self.activity.setVisible(on)
        self.activity_button.setChecked(on)

    def _shortcuts(self) -> None:
        def press(keys, act) -> None:
            QShortcut(QKeySequence(keys), self, act)
        for row in range(min(9, self.nav.count())):
            press(f"Ctrl+{row + 1}", lambda row=row: self.nav.setCurrentRow(row))
        press("Ctrl+,", self.open_settings)
        press("Ctrl+J", self.activity_button.toggle)
        press("Ctrl+F", self._find)
        press("F5", self._refresh)

    def _find(self) -> None:
        search = getattr(self.pages.currentWidget(), "search", None)
        if search is not None and search.isVisible():
            search.setFocus()
            search.selectAll()

    def _refresh(self) -> None:
        page = self.pages.currentWidget()
        if isinstance(page, SourcePage):
            page.scan()
        elif page is self.viewer_page:
            page.refresh()

    def go(self, page: QWidget) -> None:
        self.nav.setCurrentRow(self.pages.indexOf(page))

    def open_settings(self, key: str = "") -> None:
        self.go(self.settings_page)
        if key:
            self.settings_page.reveal(key)

    def mark(self, page: QWidget, badge: str, busy: bool) -> None:
        """What *page*'s row in the navigation says: how many models it lists, or that it is working."""
        item = self.nav.item(self.pages.indexOf(page)) if self.pages.indexOf(page) >= 0 else None
        if item is not None:
            item.setData(NavDelegate.BADGE, badge)
            item.setData(NavDelegate.BUSY, busy)

    # -- how the window was left -------------------------------------------------------------------------------
    def _restore(self) -> None:
        left = self.settings.window if isinstance(self.settings.window, dict) else {}
        if left.get("geometry"):
            self.restoreGeometry(QByteArray.fromBase64(str(left["geometry"]).encode("ascii", "ignore")))
        self.show_activity(bool(left.get("activity")))
        ids = list(self.sources)
        first = next((i for i, source in enumerate(self.sources.values())
                      if any(spec.install and self.settings.installs.get(spec.key) for spec in source.paths)), 0)
        self.nav.setCurrentRow(ids.index(left["source"]) if left.get("source") in ids else first)

    def _remember(self) -> None:
        """Only these are written, over what the file holds now: another window may have saved since."""
        page = self.pages.currentWidget()
        kept = S.load()
        kept.window = {"geometry": bytes(self.saveGeometry().toBase64()).decode("ascii"),
                       "activity": self.activity_button.isChecked(),
                       "source": page.source.id if isinstance(page, SourcePage) else kept.window.get("source", "")}
        try:
            S.save(kept)
        except OSError:
            pass

    def fit_nav(self) -> None:
        """The side bar as wide as its longest name in the language shown and a count beside it, 180 to 300 px."""
        metrics = self.nav.fontMetrics()
        widest = max((metrics.horizontalAdvance(self.nav.item(i).text()) for i in range(self.nav.count())), default=0)
        self.side.setFixedWidth(max(180, min(300, widest + 84)))
        self.nav.viewport().update()

    def log(self, line: str) -> None:
        turned = tr(line)
        if WRONG.search(line):
            self.log_view.appendHtml(f'<span style="color:{C["bad"]}; white-space:pre-wrap">{escape(turned)}</span>')
        else:
            self.log_view.appendHtml(f'<span style="white-space:pre-wrap">{escape(turned)}</span>')

    # -- the export queue --------------------------------------------------------------------------------------
    def folder_of(self, model: Model) -> Path | None:
        return Path(self.settings.output) / model.source / model.ident if self.settings.output else None

    def _items(self, *states: str) -> list[QListWidgetItem]:
        rows = [self.queue_list.item(row) for row in range(self.queue_list.count())]
        return [item for item in rows if item.data(STATE) in states]

    def _state(self, item: QListWidgetItem, state: str, note: str = "") -> None:
        model: Model = item.data(Qt.UserRole)
        item.setData(STATE, state)
        item.setText(f"{MARKS[state]} {named(model)}　({model.ident}){f'　{note}' if note else ''}")
        colour = {"done": "ok", "failed": "bad", "stopped": "faint", "waiting": "muted"}.get(state, "text")
        item.setForeground(QColor(C[colour]))
        item.setToolTip(tr(item.data(WHY) or ""))

    def queue(self, models: list[Model]) -> None:
        self.settings_page._save()
        if not self.settings.output or not Path(self.settings.output).is_dir():
            chosen = QFileDialog.getExistingDirectory(self, tr("選擇輸出資料夾"), self.settings.output)
            if not chosen:
                return
            self.settings_page.output.edit.setText(chosen)
        if not self.settings.formats:
            QMessageBox.warning(self, TITLE, "先在「設定」至少勾選一種匯出格式。")
            self.open_settings("output")
            return
        # one already waiting or being converted would be written by two jobs at once
        busy = {(m.source, m.ident) for m in (item.data(Qt.UserRole) for item in self._items("waiting", "running"))}
        fresh = [model for model in models if (model.source, model.ident) not in busy]
        if len(fresh) < len(models):
            self.log(f"略過 {len(models) - len(fresh)} 個已經在佇列裡的模型")
        if not fresh:
            return
        if not self.running and not self.pending:
            self.queued = self.finished = self.failed = 0          # a new batch: the strip counts this one
            self.show_activity(True)
        for model in fresh:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, model)
            self._state(item, "waiting")
            self.queue_list.addItem(item)
            self.pending.append(item)
        self.queued += len(fresh)
        self._next()

    @property
    def process(self) -> QProcess | None:
        """An export job running (the first of them), or None: what the pages ask before starting a scan."""
        return next(iter(self.running), None)

    def _next(self) -> None:
        """Start queued jobs until as many run as "同時匯出" allows."""
        most = max(1, min(PARALLEL_MOST, int(self.settings.parallel_exports or 1)))
        while self.pending and len(self.running) < most:
            self._start_job(self.pending.pop(0))
        if not self.running and not self.pending:
            self.job_bar.stop()
        self._sync_queue()

    def _sync_queue(self) -> None:
        """The strip and the queue's buttons as the queue now stands."""
        active = bool(self.running or self.pending)
        failed = f"，{self.failed} 個失敗" if self.failed else ""
        if active:
            put(self.summary, f"匯出中：{self.finished} / {self.queued}{failed}")
        elif self.queued:
            put(self.summary, f"匯出結束：{self.finished} / {self.queued}{failed}")
        else:
            put(self.summary, "沒有進行中的匯出")
        self.progress.setVisible(active)
        self.progress.setRange(0, max(1, self.queued))
        self.progress.setValue(self.finished)
        self.stop_button.setEnabled(active)
        self.retry_button.setEnabled(bool(self._items("failed", "stopped")))
        self.clear_button.setEnabled(bool(self._items("done", "failed", "stopped")))
        self.folder_button.setEnabled(bool(self.settings.output) and Path(self.settings.output).is_dir())

    def _start_job(self, item: QListWidgetItem) -> None:
        model: Model = item.data(Qt.UserRole)
        item.setData(FILES, [])
        item.setData(WHY, "")
        self._state(item, "running")
        output = Path(self.settings.output) / model.source / model.ident
        job = jobs.write_job(Path(tempfile.gettempdir()) / f"extractor_job_{model.source}_{model.ident}.json",
                             model, self.settings, output, self.settings.formats)
        process = QProcess(self)
        self.running[process] = (item, Lines())
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self._job_output(process))
        process.finished.connect(lambda code, status: self._job_done(process, code, status))
        process.errorOccurred.connect(lambda _error: failed_start(process) and self._job_done(process, -1, None))
        program, *arguments = jobs.command(job)
        self.log(f"開始匯出 {model.ident} → {output}")
        if len(self.running) == 1:
            self.job_bar.start("開始匯出")
        process.start(program, arguments)

    def _job_output(self, process: QProcess) -> None:
        if process in self.running:
            self._job_lines(process, self.running[process][1].feed(process.readAllStandardOutput()))

    def _job_lines(self, process: QProcess, lines: list[str]) -> None:
        item, _lines = self.running[process]
        # with several jobs running, each line says whose it is; the step bar follows the first of them
        tag = f"[{item.data(Qt.UserRole).ident}] " if len(self.running) > 1 else ""
        followed = process is self.process
        for line in lines:
            kind, _, text = line.partition(" ")
            if kind == "PROGRESS":
                if followed:
                    self.job_bar.take(line)
                reported = jobs.read_progress(text)
                if reported is not None and item.data(STATE) == "running":
                    done, total, _step = reported
                    self._state(item, "running", f"{100 * max(0, min(done, total)) // total}%" if total > 0 else "")
                continue
            if kind == "OUTPUT":
                item.setData(FILES, [*(item.data(FILES) or []), text])
            elif kind == "ERROR" and text.strip():
                item.setData(WHY, text.strip())             # a traceback's last line says what it was
            shown = {"OUTPUT": f"寫出 {text}", "ERROR": f"錯誤：{text}"}.get(kind, text if kind == "LOG" else line)
            self.log(f"  {tag}{shown}")

    def _job_done(self, process: QProcess, code: int, status) -> None:
        if process not in self.running:
            return
        self._job_lines(process, self.running[process][1].rest())
        item, _lines = self.running.pop(process)
        if code == -1:
            item.setData(WHY, process.errorString())
            self.log(f"  無法啟動匯出：{process.errorString()}")
        if item.data(STATE) != "stopped":
            ok = code == 0 and status != QProcess.ExitStatus.CrashExit
            self.failed += not ok
            self._state(item, "done" if ok else "failed")
        self.finished += 1
        self.viewer_page.outdated = True
        process.deleteLater()
        if self.running:
            self.job_bar.start("匯出")              # the bar follows the next job still running
        self._next()
        if not self.running and not self.pending:
            if self.failed:
                self.show_activity(True)
            if not self.isActiveWindow():
                QApplication.alert(self)

    def _stop(self, items: list[QListWidgetItem]) -> None:
        for item in items:
            if item in self.pending:
                self.pending.remove(item)
                self.finished += 1
                self._state(item, "stopped")
        for process, (item, _lines) in list(self.running.items()):
            if item in items:
                self._state(item, "stopped")
                self.log(f"停止匯出 {item.data(Qt.UserRole).ident}；已寫出的檔案可能不完整")
                kill_tree(process)
        self._sync_queue()

    def stop_all(self) -> None:
        if QMessageBox.question(self, TITLE, "要停止所有匯出嗎？進行中的模型可能留下不完整的檔案。") \
                == QMessageBox.StandardButton.Yes:
            self._stop(self._items("waiting", "running"))

    def _again(self, items: list[QListWidgetItem]) -> None:
        models = [item.data(Qt.UserRole) for item in items]
        for item in items:
            self.queue_list.takeItem(self.queue_list.row(item))
        self.queue(models)

    def retry_failed(self) -> None:
        self._again(self._items("failed", "stopped"))

    def clear_ended(self) -> None:
        for item in self._items("done", "failed", "stopped"):
            self.queue_list.takeItem(self.queue_list.row(item))
        self._sync_queue()

    def _open_exported(self, item: QListWidgetItem) -> None:
        from .viewer import SUFFIXES
        files = [Path(name) for name in item.data(FILES) or []]
        shown = next((p for suffix in SUFFIXES for p in files if p.suffix.lower() == suffix and p.is_file()), None)
        if item.data(STATE) == "done" and shown is not None:
            self.open_model(shown)

    def _queue_menu(self, where) -> None:
        item = self.queue_list.itemAt(where)
        if item is None:
            return
        state, folder = item.data(STATE), self.folder_of(item.data(Qt.UserRole))
        menu = QMenu(self)
        if state in ("waiting", "running"):
            menu.addAction(tr("停止這一個"), lambda: self._stop([item]))
        else:
            menu.addAction(tr("在檢視器開啟"), lambda: self._open_exported(item)).setEnabled(state == "done")
            menu.addAction(tr("重新匯出"), lambda: self._again([item]))
        menu.addAction(tr("開啟匯出的資料夾"), lambda: open_folder(folder)).setEnabled(folder is not None and folder.is_dir())
        if item.data(WHY):
            menu.addAction(tr("複製錯誤訊息"), lambda: QApplication.clipboard().setText(item.data(WHY)))
        menu.exec(self.queue_list.viewport().mapToGlobal(where))

    # -- files dropped and the end -----------------------------------------------------------------------------
    def open_model(self, path: Path) -> None:
        self.go(self.viewer_page)
        self.viewer_page.show_file(path)

    def dragEnterEvent(self, event) -> None:
        self.viewer_page.dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        """A model file dropped anywhere in the window opens in the viewer."""
        self.go(self.viewer_page)
        self.viewer_page.dropEvent(event)

    def closeEvent(self, event) -> None:
        """Ask before closing over a running export or scan: closing stops it and leaves its file half written."""
        pages = [self.pages.widget(i) for i in range(self.pages.count())]
        scanning = [page for page in pages if getattr(page, "process", None) is not None]
        if (self.running or scanning) and QMessageBox.question(self, TITLE, "還有匯出或掃描在進行，關閉會中止它。要關閉嗎？") \
                != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self._remember()
        self.pending.clear()                         # nothing else is started as the running ones end
        self.settings_page.ready = False
        for process in [*self.running, *(page.process for page in scanning)]:
            kill_tree(process)
        # a preview only fills a cache: it is stopped without asking
        for page in pages:
            if getattr(page, "preview_process", None) is not None:
                page._preview_clicked()
                if page.preview_process is not None:
                    page.preview_process.waitForFinished(3000)
        event.accept()


def retranslate() -> None:
    """Every open window in the language now chosen: widgets, the preview's own texts, the combo's first item."""
    app = QApplication.instance()
    i18n.retranslate(app)
    for window in app.topLevelWidgets():
        for panel in window.findChildren(PreviewPanel):
            panel.apply_texts()
        for combo in window.findChildren(QComboBox):
            if combo.count() and combo.itemData(0) == "":
                combo.setItemText(0, tr("跟隨系統"))
        for page in window.findChildren(SourcePage):
            page.relabel()
        if isinstance(window, Window):
            window.fit_nav()
            for item in window._items("waiting", "done", "failed", "stopped"):
                window._state(item, item.data(STATE))


def run(open_file: Path | None = None) -> int:
    """The window; with *open_file* (``Polylode.exe <model file>``), opened on the viewer showing it."""
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    i18n.set_language(S.load().language)
    i18n.install(app)
    window = Window()
    if open_file is not None:
        window.open_model(open_file)
    window.show()
    retranslate()
    return app.exec()
