"""The window in each language (``extractor/i18n.py``)."""
import ast
import json
import re
from pathlib import Path

import pytest

from polylode.extractor import i18n
from polylode.extractor import settings as S


@pytest.fixture(autouse=True)
def _source_language():
    yield
    i18n.set_language("zh-TW")


def test_every_entry_has_every_language_and_its_values():
    catalog = json.loads(i18n.CATALOG.read_text(encoding="utf-8"))
    for source, targets in catalog.items():
        assert set(targets) == {"en", "zh-CN", "ja", "ko"}, source
        for target in targets.values():                      # a pattern's values all come through
            for n in range(source.count("{")):
                assert "{%d}" % n in target, (source, target)


def test_texts_patterns_values_and_indented_log_lines_are_turned():
    i18n.set_language("en")
    assert i18n.tr("掃描安裝") == "Scan install"
    assert i18n.tr("找到 223 個可匯出的模型") == "Models to export: 223"
    # a value that is itself a message is turned too, and a log line keeps its indent
    assert i18n.tr("  錯誤：安裝裡沒有 chr_x") == "  Error: chr_x is not in the install"
    assert i18n.tr("  可玩角色預製物 42 個") == "  42 playable character prefabs"
    assert i18n.tr("沒有人寫過的句子") == "沒有人寫過的句子"                 # unknown: shown as it is
    i18n.set_language("zh-TW")
    assert i18n.tr("掃描安裝") == "掃描安裝"


def test_the_window_turns_into_a_language_and_back(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QPushButton
    from polylode.extractor import app as A
    monkeypatch.setattr(S, "SETTINGS", tmp_path / "settings.json")
    S.save(S.Settings())
    qt = QApplication.instance() or QApplication([])
    i18n.set_language("en")
    window = A.Window()
    A.retranslate()
    navigation = [window.nav.item(i).text() for i in range(window.nav.count())]
    assert "Settings" in navigation and "Model viewer" in navigation
    assert any(b.text() == "Scan install" for b in window.findChildren(QPushButton))
    i18n.set_language("ja")                                   # from the source text, not from the English
    A.retranslate()
    assert "設定" in [window.nav.item(i).text() for i in range(window.nav.count())]
    assert any(b.text() == "インストールをスキャン" for b in window.findChildren(QPushButton))
    i18n.set_language("zh-TW")
    A.retranslate()
    assert any(b.text() == "掃描安裝" for b in window.findChildren(QPushButton))
    window.close()
    del qt


def _written(node) -> str | None:
    """The text a call is given, an f-string's values as ``7``; None when it is not written there."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "7" for part in node.values)
    return None


#: the packages a scan, a preview or an export runs
PARTS = ("extractor", "endfield", "gf2", "wuthering_waves", "silver_palace", "interchange", "actor", "core")


def test_every_message_the_jobs_write_has_every_language():
    root = Path(i18n.__file__).parents[1]
    names = {"log", "step", "say", "put", "_log", "emit", "_emit"}
    chinese = re.compile("[\u4e00-\u9fff]")
    missing = set()
    i18n.set_language("en")
    try:
        for file in (file for name in PARTS for file in (root / name).rglob("*.py")):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call):
                    continue
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", "")
                for text in map(_written, node.args if name in names or name.endswith("Error") else ()):
                    if text and chinese.search(text) and chinese.search(i18n.tr(text)):
                        missing.add(f"{file.relative_to(root)}:{node.lineno} {text}")
    finally:
        i18n.set_language("zh-TW")
    assert not missing
