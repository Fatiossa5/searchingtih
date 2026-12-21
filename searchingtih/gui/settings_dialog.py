"""Settings dialog: interface preferences only — theme, language, animations and the analysis circle.

Every analysis setting (checks, thresholds, algorithms, settings files) lives on the Algorithms page,
so there is exactly one place for each kind of setting.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from searchingtih.gui.theme import DARK_UI, DEFAULT_THEME, THEMES, UiPalette
from searchingtih.gui.widgets.nav import ToggleSwitch
from searchingtih.i18n import SUPPORTED_LANGUAGES

Translate = Callable[..., str]


class Segmented(QWidget):
    """Joined, mutually exclusive buttons; ``value()`` is the data of the checked one."""

    def __init__(self, options: Sequence[tuple[str, str]], current: str) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.group = QButtonGroup(self)
        self._values = [value for value, _ in options]
        for index, (value, text) in enumerate(options):
            button = QPushButton(text)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            if index == 0:
                button.setProperty("position", "first")
            elif index == len(options) - 1:
                button.setProperty("position", "last")
            button.setChecked(value == current)
            self.group.addButton(button, index)
            layout.addWidget(button)

    def value(self) -> str:
        return self._values[max(0, self.group.checkedId())]


class SettingsDialog(QDialog):
    """Edits the interface preferences; ``result_language`` / ``result_theme`` / ``result_reduce_motion`` /
    ``result_show_overlay`` hold the outcome after ``exec()``."""

    def __init__(self, language: str, t: Translate, parent=None, theme: str = DEFAULT_THEME,
                 palette: UiPalette | None = None, reduce_motion: bool = False, show_overlay: bool = True) -> None:
        super().__init__(parent)
        self.t = t
        self.palette = palette or DARK_UI
        self.setWindowTitle(t("gui.settings.title"))
        self.setMinimumWidth(560)
        self.result_language, self.result_theme = language, theme
        self.result_reduce_motion, self.result_show_overlay = reduce_motion, show_overlay
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(8)
        heading = QLabel(t("gui.settings.title"))
        heading.setObjectName("settingsHeading")
        layout.addWidget(heading)

        self.theme = Segmented([(name, t(f"gui.theme.{name}")) for name in THEMES], theme)
        self.language = Segmented([(lang, t(f"gui.language.{lang}")) for lang in SUPPORTED_LANGUAGES], language)
        layout.addLayout(self._group(t("gui.settings.group.appearance"), [
            (t("gui.settings.theme"), self.theme), (t("gui.settings.language"), self.language)]))

        self.reduce_motion = ToggleSwitch(self.palette)
        self.reduce_motion.setChecked(reduce_motion)
        self.reduce_motion.setAccessibleName(t("gui.settings.reduce_motion"))
        self.show_overlay = ToggleSwitch(self.palette)
        self.show_overlay.setChecked(show_overlay)
        self.show_overlay.setAccessibleName(t("gui.settings.show_overlay"))
        layout.addLayout(self._group(t("gui.settings.group.behaviour"), [
            (t("gui.settings.show_overlay"), self.show_overlay),
            (t("gui.settings.reduce_motion"), self.reduce_motion)]))
        hint = QLabel(t("gui.settings.analysis_moved"))
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        layout.addSpacing(6)
        layout.addWidget(hint)

        layout.addSpacing(10)
        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton(t("gui.common.cancel"))
        cancel.clicked.connect(self.reject)
        ok = QPushButton(t("gui.common.ok"))
        ok.setObjectName("primary")
        ok.setDefault(True)
        ok.clicked.connect(self._accept)
        footer.addWidget(cancel)
        footer.addWidget(ok)
        layout.addLayout(footer)

    def _group(self, title: str, rows: Sequence[tuple[str, QWidget]]) -> QVBoxLayout:
        """A group title above a rounded card with one 'label …… control' row per entry."""
        group = QVBoxLayout()
        group.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("settingsGroup")
        group.addSpacing(10)
        group.addWidget(label)
        card = QFrame()
        card.setObjectName("settingsCard")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(16, 10, 16, 10)
        inner.setSpacing(10)
        for text, control in rows:
            row = QHBoxLayout()
            name = QLabel(text)
            name.setWordWrap(True)
            name.setBuddy(control)
            row.addWidget(name, 1)
            row.addSpacing(16)
            row.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            inner.addLayout(row)
        group.addWidget(card)
        return group

    def _accept(self) -> None:
        self.result_language = self.language.value()
        self.result_theme = self.theme.value()
        self.result_reduce_motion = self.reduce_motion.isChecked()
        self.result_show_overlay = self.show_overlay.isChecked()
        self.accept()
