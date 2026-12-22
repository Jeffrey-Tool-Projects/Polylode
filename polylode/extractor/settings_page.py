"""The settings page: what is exported, each game's paths, the tools and the account a share uses, in cards.

Every change is saved as it is made (``settings.save``)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from . import i18n, locate
from . import settings as S
from .i18n import put
from .preview import background
from .sources import PathSpec
from .widgets import PathRow, text_label

#: Tools every source shares.
BLENDER = PathSpec("blender", "Blender 執行檔", "file", "blender.exe（4.x 或 5.x）；.blend 需要，.glb／FBX 有它時多做讀回核對")
PAGES = PathSpec("pages_site", "GitHub Pages 網站資料夾", "dir",
                 "可留空：分享時登入 GitHub，上傳到你帳號的倉庫；指定本機 clone 則改用 Git 推送到那裡")
#: the most models the export queue converts at once ("同時匯出")
PARALLEL_MOST = 4
FORMATS = (("glb", "glTF（.glb，貼圖內嵌）"), ("fbx", "FBX（貼圖內嵌）"),
           ("blend", "Blender（.blend，貼圖打包在檔內，需 Blender）"))
#: the cards are no wider than a line of text is comfortable to read
WIDEST = 880


class Card(QFrame):
    def __init__(self, title: str, note: str = ""):
        super().__init__()
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 14, 18, 18)
        self.body.setSpacing(12)
        self.head = QHBoxLayout()
        self.head.addWidget(text_label(title, "cardTitle"))
        self.head.addStretch(1)
        self.body.addLayout(self.head)
        if note:
            self.body.addWidget(text_label(note, "muted", wrap=True))

    def field(self, name: str, *widgets, note: str = "") -> None:
        """A named field: its label over its widgets, side by side, with a line saying more under them."""
        column = QVBoxLayout()
        column.setSpacing(4)
        column.addWidget(text_label(name, "fieldLabel"))
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget, 1 if isinstance(widget, (QLineEdit, QLabel)) else 0)
        if not any(isinstance(widget, (QLineEdit, QLabel)) for widget in widgets):
            row.addStretch(1)
        column.addLayout(row)
        if note:
            column.addWidget(text_label(note, "faint", wrap=True))
        self.body.addLayout(column)


class SettingsPage(QWidget):
    def __init__(self, settings: S.Settings, sources: dict, language_changed=lambda: None):
        super().__init__()
        self.settings = settings
        self.sources = sources
        self.language_changed = language_changed
        self.ready = False                              # nothing is saved while the fields are being made
        self.rows: list[PathRow] = []
        # the page scrolls instead of widening the window: its longest label and three format boxes set the
        # window's minimum width at 1,393 px, wider than a laptop screen at 150 % scaling (§7.1455)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 8, 0)
        outer.setSpacing(4)
        outer.addWidget(text_label("設定", "title"))
        outer.addWidget(text_label("變更會立即儲存在你的使用者資料夾。", "muted", wrap=True))
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll, 1)
        content = QWidget()
        self.scroll.setWidget(content)
        across = QHBoxLayout(content)
        across.setContentsMargins(0, 10, 10, 20)
        holder = QWidget()
        holder.setMaximumWidth(WIDEST)
        across.addWidget(holder, 1)
        across.addStretch(0)
        self.cards = QVBoxLayout(holder)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(14)
        self._export_card()
        self._games_cards()
        self._tools_card()
        self._share_card()
        self._general_card()
        self.cards.addStretch(1)
        self.ready = True

    # -- the cards ---------------------------------------------------------------------------------------------
    def _export_card(self) -> None:
        settings = self.settings
        card = Card("匯出")
        self.output = PathRow(PathSpec("output", "輸出資料夾", "dir", "匯出的模型寫到這裡，依遊戲與模型編號分資料夾"),
                              settings.output, self._save)
        card.body.addWidget(self.output)
        card.body.addWidget(text_label("匯出格式", "fieldLabel"))
        self.format_boxes = {key: self._box(card, label, key in settings.formats) for key, label in FORMATS}
        card.body.addWidget(text_label("匯出內容", "fieldLabel"))
        self.poses = self._box(card, "姿勢（寫進 .glb）", settings.poses,
                               "角色有姿勢時一起寫進 .glb（終末地、少女前線 2、鳴潮；預覽和分享的網頁可以切換）")
        self.expressions = self._box(card, "表情（寫進 .glb）", settings.expressions,
                                     "角色有表情時一起寫進 .glb（各自的表情動畫；預覽和分享的網頁跟姿勢分開選）")
        self.silver_shaders = self._box(card, "白銀之城一併輸出角色著色與貼圖", settings.silver_shaders)
        self.export_shaders = self._box(card, "其他遊戲一併輸出 Blender 角色著色", settings.export_shaders)
        self.parallel = QSpinBox()
        self.parallel.setRange(1, PARALLEL_MOST)
        self.parallel.setValue(max(1, min(PARALLEL_MOST, int(settings.parallel_exports or 1))))
        self.parallel.setMinimumWidth(90)
        self.parallel.valueChanged.connect(lambda _n: self._save())
        card.field("同時匯出", self.parallel, note="匯出佇列同時轉換幾個模型；每個都是自己的行程，記憶體與 CPU 用量跟著加倍")
        self.cards.addWidget(card)

    def _games_cards(self) -> None:
        head = QHBoxLayout()
        head.addWidget(text_label("遊戲", "cardTitle"))
        head.addStretch(1)
        self.find_note = text_label("", "muted")
        head.addWidget(self.find_note)
        self.find_button = QPushButton("在 Steam 尋找遊戲")
        self.find_button.setToolTip("在 Steam 遊戲庫尋找還沒有設定的遊戲；已經填好的路徑不會更動")
        self.find_button.clicked.connect(self.find_games)
        head.addWidget(self.find_button)
        self.cards.addLayout(head)
        for source in self.sources.values():
            card = Card(source.label)
            for spec in source.paths:
                self._path(card, spec)
            self.cards.addWidget(card)

    def _tools_card(self) -> None:
        card = Card("工具")
        self._path(card, BLENDER)
        self.cards.addWidget(card)

    def _share_card(self) -> None:
        card = Card("分享")
        # the account the model viewer's Share uploads to (``github``): shown, and signed out of, here
        self.account = QLabel()
        self.sign_out = QPushButton("登出")
        self.sign_out.clicked.connect(self._sign_out)
        card.field("GitHub 帳號", self.account, self.sign_out)
        self._path(card, PAGES)
        # an id, not a path: a plain field (the share reads it from the settings, viewer.ACTIVITY)
        self.activity = QLineEdit(self.settings.tools.get("discord_activity", ""))
        self.activity.setPlaceholderText("可留空：填 Discord 應用程式的 Application ID，分享的網站首頁就是它的 Activity")
        self.activity.textChanged.connect(lambda _text: self._save())
        card.field("Discord Activity", self.activity)
        self.refresh_account()
        self.cards.addWidget(card)

    def _general_card(self) -> None:
        card = Card("一般")
        self.language = QComboBox()
        self.language.addItem("跟隨系統", "")
        for code, name in i18n.LANGUAGES.items():
            self.language.addItem(name, code)
        self.language.setCurrentIndex(max(0, self.language.findData(self.settings.language or "")))
        self.language.setMinimumWidth(200)
        self.language.currentIndexChanged.connect(self._language_changed)
        card.field("語言", self.language)
        self.cards.addWidget(card)

    def _box(self, card: Card, label: str, on: bool, tip: str = "") -> QCheckBox:
        box = QCheckBox(label)
        box.setChecked(on)
        box.setToolTip(tip)
        box.toggled.connect(lambda _on: self._save())
        card.body.addWidget(box)
        return box

    def _path(self, card: Card, spec: PathSpec) -> None:
        value = (self.settings.installs if spec.install else self.settings.tools).get(spec.key, "")
        row = PathRow(spec, value, self._save)
        self.rows.append(row)
        card.body.addWidget(row)

    # -- what they do ------------------------------------------------------------------------------------------
    def find_games(self) -> None:
        """Each game not set yet, looked for in Steam's libraries on a thread; set when there is exactly one."""
        wanted = [row.spec for row in self.rows if row.spec.install and row.spec.marker and not row.value()]
        if not wanted:
            put(self.find_note, "每個遊戲都已經設定")
            return
        self.find_button.setEnabled(False)
        put(self.find_note, "尋找中…")

        def found(result, error) -> None:
            self.find_button.setEnabled(True)
            placed = [(key, paths[0]) for key, paths in (result or {}).items() if len(paths) == 1]
            for key, path in placed:
                if not next(row for row in self.rows if row.spec.key == key).value():
                    self.set_path(key, str(path))
            put(self.find_note, f"找到 {len(placed)} 個遊戲" if placed else "Steam 遊戲庫裡沒有找到")

        background(self, lambda: {spec.key: locate.steam_installs(spec.marker) for spec in wanted}, found)

    def refresh_account(self) -> None:
        from . import github
        login = github.account()
        put(self.account, login if login else "未登入（第一次分享時在瀏覽器登入）")
        self.sign_out.setEnabled(bool(login))

    def _sign_out(self) -> None:
        from . import github
        github.forget()
        self.refresh_account()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_account()

    def _language_changed(self) -> None:
        """Another language: kept in the settings and shown at once in every open window."""
        self.settings.language = self.language.currentData() or ""
        self._save()
        i18n.set_language(self.settings.language)
        self.language_changed()

    def set_path(self, key: str, value: str) -> None:
        """Put *value* in the field of path *key* (it saves the settings as typing would)."""
        for row in self.rows:
            if row.spec.key == key:
                row.edit.setText(value)

    def reveal(self, key: str) -> None:
        """The field of path *key* (or "output") scrolled to and ready to type in."""
        row = self.output if key == "output" else next((row for row in self.rows if row.spec.key == key), None)
        if row is not None:
            self.scroll.ensureWidgetVisible(row, 0, 80)
            row.edit.setFocus()

    def _save(self) -> None:
        if not self.ready:
            return
        settings = self.settings
        for row in self.rows:
            (settings.installs if row.spec.install else settings.tools)[row.spec.key] = row.value()
        settings.output = self.output.value()
        settings.formats = [key for key, box in self.format_boxes.items() if box.isChecked()]
        settings.poses = self.poses.isChecked()
        settings.expressions = self.expressions.isChecked()
        settings.export_shaders = self.export_shaders.isChecked()
        settings.silver_shaders = self.silver_shaders.isChecked()
        settings.parallel_exports = self.parallel.value()
        settings.tools["discord_activity"] = self.activity.text().strip()
        S.save(settings)
