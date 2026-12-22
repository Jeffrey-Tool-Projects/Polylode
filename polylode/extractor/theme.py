"""The window's look: one set of colours, the palette Qt's own drawing reads, and the style sheet.

Everything the window draws takes its colours from :data:`C`, so a control Qt draws itself (a tick box, a
combo's arrow, a dialog's buttons) and one the style sheet draws agree.  The ticks and arrows are the images in
``ui`` (``tools/make_ui_marks.py``), carried with the package's other data files.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QPalette

#: the colours, by what they are for
C = {
    "side": "#111318",        # the navigation bar
    "window": "#171a20",      # behind the pages
    "surface": "#1e2129",     # fields, lists, cards
    "raised": "#262a34",      # buttons, a hovered row
    "hover": "#303541",
    "border": "#2c313c",
    "border_strong": "#3a4050",
    "text": "#e7e9ee",
    "muted": "#98a1b0",
    "faint": "#6b7385",
    "accent": "#2f6feb",
    "accent_hover": "#4682f0",
    "accent_soft": "#1f3355",  # a selected row
    "ok": "#3fb950",
    "warn": "#d29922",
    "bad": "#f85149",
}

UI = Path(__file__).with_name("ui").as_posix()
FONT = '"Microsoft JhengHei UI", "Microsoft JhengHei", "Segoe UI", "Yu Gothic UI", "Malgun Gothic", sans-serif'


def palette() -> QPalette:
    """The colours Qt's own drawing (Fusion) uses, the same ones as the style sheet's."""
    p = QPalette()
    for role, name in ((QPalette.Window, "window"), (QPalette.WindowText, "text"), (QPalette.Base, "surface"),
                       (QPalette.AlternateBase, "window"), (QPalette.Text, "text"), (QPalette.Button, "raised"),
                       (QPalette.ButtonText, "text"), (QPalette.ToolTipBase, "raised"), (QPalette.ToolTipText, "text"),
                       (QPalette.Highlight, "accent"), (QPalette.HighlightedText, "text"), (QPalette.Link, "accent_hover"),
                       (QPalette.PlaceholderText, "faint"), (QPalette.Light, "hover"), (QPalette.Midlight, "raised"),
                       (QPalette.Mid, "border_strong"), (QPalette.Dark, "side"), (QPalette.Shadow, "side")):
        p.setColor(role, QColor(C[name]))
    p.setColor(QPalette.BrightText, QColor("#ffffff"))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(C["faint"]))
    return p


STYLE = """
QWidget {{ color: {text}; font-size: 10pt; font-family: {font}; }}
QMainWindow, QDialog, QMessageBox, QInputDialog, QFileDialog {{ background: {window}; }}
QToolTip {{ background: {raised}; color: {text}; border: 1px solid {border_strong}; padding: 5px 8px; }}

/* the navigation bar */
QFrame#side {{ background: {side}; border-right: 1px solid {border}; }}
QLabel#brand {{ font-size: 13pt; font-weight: 700; padding: 14px 16px 6px 16px; }}
QLabel#version {{ color: {faint}; font-size: 8.5pt; padding: 0 16px 8px 16px; }}
QListWidget#nav {{ border: none; background: transparent; outline: none; }}

/* text */
QLabel#title {{ font-size: 16pt; font-weight: 600; }}
QLabel#muted {{ color: {muted}; }}
QLabel#faint {{ color: {faint}; font-size: 9pt; }}
QLabel#section {{ color: {muted}; font-size: 9pt; font-weight: 600; }}
QLabel#cardTitle {{ font-size: 11pt; font-weight: 600; }}
QLabel#fieldLabel {{ font-weight: 600; }}
QLabel#emptyTitle {{ font-size: 12.5pt; font-weight: 600; }}
QLabel#pill {{ background: {raised}; color: {muted}; border-radius: 10px; padding: 2px 10px; font-size: 9pt; }}
QLabel#pill[state="on"] {{ background: {accent_soft}; color: #cfe0ff; }}
QLabel#ok {{ color: {ok}; }}
QLabel#bad {{ color: {bad}; }}
QLabel#statusLine {{ color: {muted}; }}
QLabel#statusLine[state="bad"] {{ color: {bad}; }}
QLabel#statusLine[state="ok"] {{ color: {ok}; }}

/* cards and panels */
QFrame#card {{ background: {surface}; border: 1px solid {border}; border-radius: 10px; }}
QFrame#card QLabel, QFrame#card QCheckBox {{ background: transparent; }}
QFrame#strip {{ background: {side}; border-top: 1px solid {border}; }}
QFrame#viewBar {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QWidget#empty {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QLabel#viewHint {{ background: {surface}; color: {muted}; border: 1px solid {border}; border-radius: 8px; }}

/* fields */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QComboBox {{
    background: {surface}; border: 1px solid {border}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {accent}; selection-color: white; }}
QLineEdit:hover, QSpinBox:hover, QComboBox:hover {{ border-color: {border_strong}; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{ color: {faint}; }}
QPlainTextEdit#log {{ font-family: "Cascadia Mono", "Consolas", {font}; font-size: 9.5pt; }}
QComboBox {{ padding-right: 22px; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{ui}/down.png"); width: 14px; height: 14px; }}
QComboBox QAbstractItemView {{ background: {raised}; border: 1px solid {border_strong}; outline: none;
    selection-background-color: {accent}; selection-color: white; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 20px; border: none; background: transparent; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {hover}; }}
QSpinBox::up-arrow {{ image: url("{ui}/up.png"); width: 12px; height: 12px; }}
QSpinBox::down-arrow {{ image: url("{ui}/down.png"); width: 12px; height: 12px; }}

/* buttons */
QPushButton, QToolButton {{ background: {raised}; border: 1px solid {border_strong}; border-radius: 6px; padding: 6px 14px; }}
QPushButton:hover, QToolButton:hover {{ background: {hover}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {border}; }}
QPushButton:focus {{ border-color: {accent}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {faint}; background: {surface}; border-color: {border}; }}
QPushButton:checked {{ background: {accent_soft}; border-color: {accent}; }}
QPushButton#primary {{ background: {accent}; border: 1px solid {accent}; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton#primary:disabled {{ background: {surface}; border-color: {border}; color: {faint}; }}
QPushButton#danger:hover {{ background: #4a2326; border-color: {bad}; }}
QPushButton#flat, QToolButton#flat {{ background: transparent; border: 1px solid transparent; padding: 4px 10px; color: {muted}; }}
QPushButton#flat:hover, QToolButton#flat:hover {{ background: {raised}; color: {text}; }}
QPushButton#flat:checked {{ background: {raised}; color: {text}; border-color: {border_strong}; }}
QPushButton#flat:disabled {{ color: {faint}; background: transparent; border-color: transparent; }}
QPushButton#seg {{ padding: 5px 7px; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox:disabled {{ color: {faint}; }}
QCheckBox::indicator, QTableView::indicator {{ width: 14px; height: 14px; border: 1px solid {faint}; border-radius: 4px;
    background: {window}; }}
QCheckBox::indicator:hover, QTableView::indicator:hover {{ border-color: {accent_hover}; }}
QCheckBox::indicator:checked, QTableView::indicator:checked {{ background: {accent}; border-color: {accent};
    image: url("{ui}/tick.png"); }}
QCheckBox::indicator:indeterminate {{ background: {accent}; border-color: {accent}; image: url("{ui}/some.png"); }}
QCheckBox::indicator:disabled {{ border-color: {border_strong}; }}
QCheckBox:focus {{ color: white; }}

/* lists and the table */
QTableView, QListWidget {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; outline: none;
    alternate-background-color: #21252e; }}
QTableView {{ gridline-color: transparent; selection-background-color: {accent_soft}; selection-color: {text}; }}
QTableView::item {{ padding: 2px 6px; border: none; }}
QTableView::item:hover {{ background: {raised}; }}
QTableView::item:selected {{ background: {accent_soft}; color: {text}; }}
QListWidget::item {{ padding: 5px 8px; border-radius: 5px; }}
QListWidget::item:hover {{ background: {raised}; }}
QListWidget::item:selected {{ background: {accent_soft}; color: {text}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {surface}; border: none; border-bottom: 1px solid {border}; padding: 7px 8px;
    color: {muted}; font-weight: 600; }}
QTableCornerButton::section {{ background: {surface}; border: none; }}

/* progress */
QProgressBar {{ border: none; border-radius: 4px; text-align: center; background: {raised}; min-height: 16px;
    font-size: 9pt; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}
QProgressBar#thin {{ min-height: 6px; max-height: 6px; border-radius: 3px; }}
QProgressBar#thin::chunk {{ border-radius: 3px; }}

/* scroll bars: thin, no arrows */
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle {{ background: {border_strong}; border-radius: 4px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {faint}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

/* the rest */
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 12px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QSplitter::handle:hover {{ background: {border}; }}
QSlider::groove:horizontal {{ height: 4px; background: {border_strong}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; margin: -6px 0; border-radius: 7px; background: {text}; }}
QSlider::handle:horizontal:hover {{ background: white; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QMenu {{ background: {raised}; border: 1px solid {border_strong}; padding: 5px; }}
QMenu::item {{ padding: 6px 22px 6px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background: {accent}; color: white; }}
QMenu::item:disabled {{ color: {faint}; }}
QMenu::separator {{ height: 1px; background: {border_strong}; margin: 5px 8px; }}
""".format(font=FONT, ui=UI, **C)


def apply_theme(app) -> None:
    """The application drawn this way: Fusion, :func:`palette` and :data:`STYLE`."""
    app.setStyle("Fusion")
    app.setPalette(palette())
    app.setStyleSheet(STYLE)


def restyle(widget) -> None:
    """Have *widget* read the style sheet again, after a property a rule selects on has changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
