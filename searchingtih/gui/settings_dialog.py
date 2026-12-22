"""Settings dialog: interface preferences only — theme, language, animations and the analysis circle.
Changes apply as soon as they are made.

Every analysis setting (checks, thresholds, algorithms, settings files) lives on the Algorithms page,
so there is exactly one place for each kind of setting.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from searchingtih.gui.theme import DARK_UI, DEFAULT_THEME, THEMES, UiPalette
from searchingtih.gui.widgets.nav import ToggleSwitch
from searchingtih.gui.widgets.theme_switch import ThemeSwitch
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
    """Edits the interface preferences; every change applies at once (no OK button).

    ``result_language`` / ``result_theme`` / ``result_reduce_motion`` / ``result_show_overlay`` always
    hold the current choice and ``changed`` is emitted after each edit. :meth:`refresh` redraws the
    dialog in a new language or palette while it stays open.
    """

    changed = Signal()

    def __init__(self, language: str, t: Translate, parent=None, theme: str = DEFAULT_THEME,
                 palette: UiPalette | None = None, reduce_motion: bool = False, show_overlay: bool = True) -> None:
        super().__init__(parent)
        self.t = t
        self.palette = palette or DARK_UI
        self.setMinimumWidth(560)
        self.result_language, self.result_theme = language, theme
        self.result_reduce_motion, self.result_show_overlay = reduce_motion, show_overlay
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.body: QWidget | None = None
        self._populate()

    def refresh(self, palette: UiPalette | None = None) -> None:
        """Rebuild the contents (new language) with ``palette`` (new theme) keeping the current choices."""
        if palette is not None:
            self.palette = palette
        focus = self._focused_control()
        self._populate()
        if focus is not None:                   # keyboard users keep their place
            button = getattr(self, focus).group.checkedButton()
            button.setFocus()                   # and again later: after an arrow key Qt focuses the old one
            QTimer.singleShot(0, button, button.setFocus)

    def _focused_control(self) -> str | None:
        """Attribute name of the theme/language control that has the focus, if any."""
        for name in ("theme", "language"):
            if any(button.hasFocus() for button in getattr(self, name).group.buttons()):
                return name
        return None

    def _populate(self) -> None:
        """(Re)build the contents in the current language from the current choices."""
        t = self.t
        if self.body is not None:
            self.layout().removeWidget(self.body)
            self.body.hide()                    # never shown together with its replacement
            self.body.deleteLater()
        self.body = QWidget()
        self.layout().addWidget(self.body)
        self.setWindowTitle(t("gui.settings.title"))
        layout = QVBoxLayout(self.body)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(8)
        heading = QLabel(t("gui.settings.title"))
        heading.setObjectName("settingsHeading")
        layout.addWidget(heading)

        self.theme = ThemeSwitch(self.palette, {name: t(f"gui.theme.{name}") for name in THEMES}, self.result_theme)
        self.language = Segmented([(lang, t(f"gui.language.{lang}")) for lang in SUPPORTED_LANGUAGES],
                                  self.result_language)
        layout.addLayout(self._group(t("gui.settings.group.appearance"), [
            (t("gui.settings.theme"), self.theme), (t("gui.settings.language"), self.language)]))

        self.reduce_motion = ToggleSwitch(self.palette)
        self.reduce_motion.setChecked(self.result_reduce_motion)
        self.reduce_motion.setAccessibleName(t("gui.settings.reduce_motion"))
        self.show_overlay = ToggleSwitch(self.palette)
        self.show_overlay.setChecked(self.result_show_overlay)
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
        close = QPushButton(t("gui.common.close"))
        close.setObjectName("primary")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)

        self.theme.chosen.connect(self._on_edit)
        self.language.group.idClicked.connect(self._on_edit)
        self.reduce_motion.toggled.connect(self._on_edit)
        self.show_overlay.toggled.connect(self._on_edit)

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

    def _on_edit(self, *_: object) -> None:
        """Take the current choices and report them; the window applies them immediately."""
        choice = (self.language.value(), self.theme.value(), self.reduce_motion.isChecked(),
                  self.show_overlay.isChecked())
        if choice == (self.result_language, self.result_theme, self.result_reduce_motion,
                      self.result_show_overlay):
            return
        self.result_language, self.result_theme, self.result_reduce_motion, self.result_show_overlay = choice
        self.changed.emit()
