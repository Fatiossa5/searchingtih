"""Settings drawer: interface preferences only — theme, language, animations and the analysis window.
It slides in from the right over the window (docs/ARAYUZ.md, ``.drw``); changes apply as soon as they are made.

Every analysis setting (checks, thresholds, algorithms, settings files) lives on the Algorithms page,
so there is exactly one place for each kind of setting.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from searchingtih.gui.theme import DARK_UI, DEFAULT_THEME, THEMES, UiPalette
from searchingtih.gui.widgets.animation import ease, reduced_motion
from searchingtih.gui.widgets.nav import ToggleSwitch
from searchingtih.gui.widgets.theme_switch import ThemeSwitch
from searchingtih.i18n import SUPPORTED_LANGUAGES

Translate = Callable[..., str]
#: Width of the drawer (px), its slide (ms) and how dark the window behind gets (0–1).
DRAWER_PX, SLIDE_MS, SHADE = 420, 500, 0.5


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
        self.setObjectName("settings")
        self.t = t
        self.palette = palette or DARK_UI
        if parent is not None:                  # part of the window, not a window of its own
            self.setWindowFlags(Qt.WindowType.Widget)
            self.setGeometry(parent.rect())
            parent.installEventFilter(self)
        self._shade = 0.0                       # 0 closed … 1 open
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(SLIDE_MS)
        self._slide.setEasingCurve(ease())
        self._slide.valueChanged.connect(self._on_slide)
        self._slide.finished.connect(self._after_slide)
        self._result: int | None = None         # set while the drawer slides out
        self.result_language, self.result_theme = language, theme
        self.result_reduce_motion, self.result_show_overlay = reduce_motion, show_overlay
        self.drawer = QFrame(self)
        self.drawer.setObjectName("drawer")
        layout = QVBoxLayout(self.drawer)
        layout.setContentsMargins(0, 0, 0, 0)
        self.body: QWidget | None = None
        self._populate()
        self._place()

    # ------------------------------------------------------------------ drawer
    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(DRAWER_PX, 560)

    def _place(self) -> None:
        width = min(DRAWER_PX, self.width())
        self.drawer.setGeometry(self.width() - round(width * self._shade), 0, width, self.height())

    def _on_slide(self, value: float) -> None:
        self._shade = float(value)
        self._place()
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self.raise_()
        self.drawer.findChild(QPushButton, "primary").setFocus()
        self._move_to(1.0)

    def _move_to(self, shade: float) -> None:
        self._slide.stop()
        if reduced_motion() or not self.isVisible():
            self._on_slide(shade)
            self._after_slide()
            return
        self._slide.setStartValue(self._shade)
        self._slide.setEndValue(shade)
        self._slide.start()

    def done(self, result: int) -> None:
        """Slide out first (also after Esc or a click beside the drawer), then close."""
        if self._result is None:
            self._result = result
            self._move_to(0.0)

    def _after_slide(self) -> None:
        if self._result is not None:
            result, self._result = self._result, None
            super().done(result)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._place()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if obj is self.parent() and event.type() == QEvent.Type.Resize:
            self.setGeometry(obj.rect())
        return False

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.accept()                          # the window behind stays untouched
        # Not while it still slides: the second click of a double click on "Settings" would close it again.
        if self._shade == 1.0 and not self.drawer.geometry().contains(event.position().toPoint()):
            self.reject()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.accept()

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802 - Qt API
        """Tab stays inside the drawer."""
        start = widget = self.window().focusWidget() or self
        while True:                             # the chain is a ring through every widget of the window
            widget = widget.nextInFocusChain() if forward else widget.previousInFocusChain()
            if widget is None or widget is start:
                return True                     # nothing else to go to: stay
            if (self.drawer.isAncestorOf(widget) and widget.isVisible() and widget.isEnabled()
                    and widget.focusPolicy() & Qt.FocusPolicy.TabFocus):
                widget.setFocus(Qt.FocusReason.TabFocusReason if forward else Qt.FocusReason.BacktabFocusReason)
                return True

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        shade = QColor(self.palette.backdrop)
        shade.setAlphaF(SHADE * self._shade)
        QPainter(self).fillRect(self.rect(), shade)

    def refresh(self, palette: UiPalette | None = None) -> None:
        """Rebuild the contents (new language) with ``palette`` (new theme) keeping the current choices."""
        if palette is not None:
            self.palette = palette
        focus = self._focused_control()
        self._populate()
        self.raise_()                           # above the contents the window has just rebuilt
        if focus is not None:                   # keyboard users keep their place
            button = getattr(self, focus).group.checkedButton()
            button.setFocus()                   # and again later: after an arrow key Qt focuses the old one
            QTimer.singleShot(0, button, button.setFocus)
        else:
            self.body.findChild(QPushButton, "primary").setFocus()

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
            self.drawer.layout().removeWidget(self.body)
            self.body.hide()                    # never shown together with its replacement
            self.body.deleteLater()
        self.body = QWidget()
        self.drawer.layout().addWidget(self.body)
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
        layout.addStretch(1)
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
