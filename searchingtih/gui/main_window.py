"""Main window: top bar (page tabs), sidebar (logo + analysed datasets), pages, the
"analysis finished" banner, status bar and the analysis overlay.

Analyses run in a worker thread; the overlay can be sent to the background, so the window stays
usable while a dataset is analysed. Results are kept in the on-disk result cache, so a dataset whose
files did not change opens instantly in a later session.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

import shiboken6
from PySide6.QtCore import QLibraryInfo, QSettings, QSize, QStandardPaths, Qt, QTimer, QTranslator
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPainterPath, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMenu, QProgressBar, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

from searchingtih.core.advisor.readiness import compute_readiness, whole_points
from searchingtih.core.cache import ResultCache
from searchingtih.core.errors import SearchingtihError
from searchingtih.core.pipeline import AnalysisResult
from searchingtih.core.progress import STAGES
from searchingtih.gui.pictures import app_icon, asset
from searchingtih.gui.pages.compare_page import ComparePage
from searchingtih.gui.pages.dashboard import DashboardPage
from searchingtih.gui.persistence import save_state
from searchingtih.gui.pages.feedback_page import FeedbackPage
from searchingtih.gui.pages.other_pages import (DatasetsPage, ReportsPage, ValidationPage, choose_report_path,
                                                show_error)
from searchingtih.gui.pages.basic_page import BasicPage
from searchingtih.gui.pages.results_page import ResultsPage
from searchingtih.gui.settings_dialog import SettingsDialog
from searchingtih.gui.state import AppState, DatasetEntry
from searchingtih.gui import titlebar
from searchingtih.gui.theme import THEMES, mixed, resolve, stylesheet
from searchingtih.gui.widgets.animation import enter, set_reduced_motion
from searchingtih.gui.widgets.theme_fade import LookTransition
from searchingtih.gui.widgets.theme_switch import ThemeSwitch
from searchingtih.gui.widgets.common import DockedArea, plain_tip
from searchingtih.gui.widgets.files import copy_text, reveal
from searchingtih.gui.widgets.icons import icon
from searchingtih.gui.widgets.nav import NavBar
from searchingtih.gui.widgets.overlay import AnalysisOverlay
from searchingtih.gui.widgets.toast import Toast
from searchingtih.gui.widgets.view_state import capture, restore
from searchingtih.gui.widgets.wheel_guard import guard_wheel
from searchingtih.gui.worker import AnalysisRunner
from searchingtih.i18n import Translator
from searchingtih.gui.feedback import FeedbackSender, clean_pasted
from searchingtih.gui.logs import LOG_FILE
from searchingtih.report.compare_render import write_compare_report
from searchingtih.report.render import check_output_path, write_report

#: Page tabs (page key → i18n key), left to right; Ctrl+1 … Ctrl+7 select them.
NAV = (("datasets", "gui.nav.datasets"), ("basic", "gui.nav.basic"), ("validation", "gui.nav.validation"),
       ("algorithms", "gui.nav.algorithms"),
       ("results", "gui.nav.results"), ("compare", "gui.nav.compare"), ("reports", "gui.nav.reports"))
NAV_INDEX = {key: index for index, (key, _) in enumerate(NAV)}
#: The feedback page follows the tabs; its button is in the top bar.
FEEDBACK_INDEX = len(NAV)
#: Width of the analysed-datasets sidebar and its margins (px); the logo above the list fills the room between them.
SIDEBAR_PX = 272
SIDE_LEFT_PX, SIDE_RIGHT_PX = 18, 14
LOGO_PX = SIDEBAR_PX - SIDE_LEFT_PX - SIDE_RIGHT_PX
LOGO_RADIUS_PX = 12
#: Room in a sidebar row taken by the status dot and margins (name is elided to the rest) and by the list margins.
HISTORY_TEXT_INSET_PX = 92
HISTORY_ROW_INSET_PX = 0
#: Margins and borders of a history card in theme.qss, top and bottom together (px).
HISTORY_FRAME_PX = 11
#: Longest path in a message (px).
TOAST_PATH_PX = 320
#: Side margin of the top bar and the pages (px).
MARGIN_PX = 24
#: Status messages that also slide in: the outcome of something the user just did.
TOASTS = frozenset({"gui.status.copied_path", "gui.status.copied_files", "gui.status.copied_command",
                    "gui.status.feedback_sent", "gui.status.feedback_failed",
                    "gui.status.report_written", "gui.status.export_written", "gui.status.split_written",
                    "gui.status.drop_folders_only", "gui.status.already_running", "gui.status.cannot_remove_running"})
#: Keyboard shortcuts (action → key sequence; shown in tooltips).
SHORTCUTS = {"load": "Ctrl+O", "start": "F5", "report": "Ctrl+E", "settings": "Ctrl+,", "feedback": "Ctrl+8",
             "cancel": "Esc"}


def default_cache_dir() -> Path:
    """Per-user folder of the result cache (never inside a dataset)."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    return Path(base or Path.home() / ".searchingtih") / "cache"


def _dot(color: str, size: int = 10) -> QPixmap:
    """Round status dot."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(0, 0, size, size)
    painter.end()
    return pixmap


def _rounded(picture: QPixmap, radius: float, ratio: float) -> QPixmap:
    """``picture`` with rounded corners (transparent outside)."""
    result = QPixmap(picture.size())
    result.fill(Qt.GlobalColor.transparent)
    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(0, 0, picture.width(), picture.height(), radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, picture)
    painter.end()
    result.setDevicePixelRatio(ratio)
    return result


def _scrolled(widget: QWidget) -> QScrollArea:
    """The page in a scroll area; a page's ``dock`` stays fixed at the bottom."""
    widget.setObjectName("page")
    dock = getattr(widget, "dock", None)
    area = QScrollArea() if dock is None else DockedArea(dock)
    area.setWidgetResizable(True)
    area.setWidget(widget)
    if dock is not None:                    # Tab reaches the bar after everything on the page
        fields = [w for w in widget.findChildren(QWidget) if w.focusPolicy() & Qt.FocusPolicy.TabFocus]
        QWidget.setTabOrder(fields[-1], dock.findChild(QPushButton))
    return area


def _number(value: int) -> str:
    return f"{value:,}".replace(",", "\N{NO-BREAK SPACE}")


def summary_of(result: AnalysisResult) -> dict:
    """Facts of an analysis kept in the history between sessions (``DatasetEntry.summary``)."""
    return {"analyzed_at": datetime.now().astimezone().isoformat(timespec="minutes"),
            **({} if result.dataset.num_images is None else {"images": int(result.dataset.num_images)}),
            "labels": int(result.dataset.num_label_files), "classes": int(result.dataset.num_classes),
            "errors": int(result.n_errors), "score": float(compute_readiness(result).score)}


class MainWindow(QMainWindow):
    """Owns the state, the analysis runner and the result cache; rebuilds its widgets when the
    language or theme changes."""

    def __init__(self, state: AppState | None = None, settings: QSettings | None = None,
                 analyze_on_start: bool = False, cache: ResultCache | None = None, prewarm: bool = False) -> None:
        """``settings``: where the session is saved on every change and on close (None = not saved,
        e.g. in tests), so a forced kill or crash loses nothing.
        ``analyze_on_start``: open the selected (restored) dataset once the window is shown — from the
        result cache when its files did not change, else by analysing it.
        ``cache``: result cache (default: the per-user cache when ``settings`` is given, else none).
        ``prewarm``: keep an analysis process ready so "Start" begins at once (the desktop application)."""
        super().__init__()
        self.state = state or AppState()
        self.settings = settings
        self.cache = cache if cache is not None else (ResultCache(default_cache_dir()) if settings is not None else None)
        if settings is not None:
            for signal in (self.state.datasets_changed, self.state.current_changed, self.state.config_changed,
                           self.state.language_changed, self.state.theme_changed, self.state.history_changed,
                           self.state.prefs_changed):
                signal.connect(lambda: save_state(settings, self.state))
        app = QApplication.instance()
        if app is not None:
            app.styleHints().colorSchemeChanged.connect(self._on_system_scheme)
        set_reduced_motion(self.state.reduce_motion)
        self.feedback_sender = FeedbackSender(self)
        self.feedback_sender.finished.connect(self._on_feedback_sent)
        self.runner = AnalysisRunner(prewarm=prewarm)
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.state.datasets_changed.connect(self._refresh_dataset_list)
        self.state.current_changed.connect(self._sync_dataset_selection)
        self.state.current_changed.connect(self._open_current)
        self.state.language_changed.connect(self._build)
        self.state.theme_changed.connect(self._apply_theme)
        self.state.prefs_changed.connect(lambda: set_reduced_motion(self.state.reduce_motion))
        if settings is not None:
            clean_pasted()
        self.setWindowIcon(app_icon())
        self.setAcceptDrops(True)                  # drop dataset folders anywhere on the window
        self.resize(1500, 950)
        # The welcome screen while nothing is loaded, else "Algorithms" like the reference.
        self._page_index = NAV_INDEX["algorithms"] if self.state.datasets else NAV_INDEX["datasets"]
        self._status_message: tuple[str, dict] = ("gui.status.ready", {})   # re-translated on rebuild
        self._progress: tuple[float, str, str] = (0.0, "", "")   # fraction, stage, algorithm: kept on rebuild
        self._banner_message: tuple[str, dict] | None = None      # "analysis finished" banner, kept on rebuild
        self._backgrounded = False                 # the running analysis continues without the overlay
        self._running_entry: DatasetEntry | None = None
        self._before = ("pending", "")             # its status and error before the analysis started
        self._settings_dialog: SettingsDialog | None = None    # while it is open
        self._running_label: QLabel | None = None
        self.theme_switch: ThemeSwitch | None = None      # in the top bar
        self._qt_translator = QTranslator(self)
        self._transition: LookTransition | None = None    # a running theme/language transition
        self._shortcuts()
        self._apply_theme()
        titlebar.set_class_icon(self, app_icon())
        if analyze_on_start and self.state.current_entry() is not None:
            QTimer.singleShot(0, self._open_on_start)

    # ------------------------------------------------------------------ UI
    def t(self, key: str, **params) -> str:
        return self.translator.t(key, **params)

    def _apply_theme(self) -> None:
        """Apply the chosen theme to the whole application and rebuild the widgets with its colors.

        The old widgets are deleted at once, so this must never run from a signal of a widget inside
        the central widget (the settings dialog and the OS colour scheme trigger it).
        """
        palette = resolve(self.state.theme)
        if getattr(self, "palette_", None) == palette:
            return                 # e.g. dark → system on a dark OS: same colors, no rebuild
        self.palette_ = palette
        app = QApplication.instance()
        if app is not None:
            # The old widgets are replaced anyway: delete them first, so the new style sheet is not
            # applied to hundreds of widgets about to disappear (that alone took most of a second).
            self._shutdown_pages()       # before the deletion (_build calls it again: then a no-op)
            old = self.takeCentralWidget()
            if old is not None:
                shiboken6.delete(old)
            app.setStyleSheet(stylesheet(self.palette_))
            fading = self._transition is not None      # then the title bars change with everything else
            titlebar.follow(self.palette_, repaint=not fading)
            if not fading:
                titlebar.paint_widget(self, self.palette_)
        self._build()

    def _change_look(self, change: Callable[[], None], *others: QWidget) -> None:
        """Run ``change`` (it sets the theme and/or the language) with one soft transition of this
        window and ``others`` instead of parts of the interface changing one after the other."""
        if self._transition is not None:
            self._transition.finish()              # quick successive choices: the last one wins
        transition = LookTransition([self, *(w for w in others if w.isWindow())], self)
        self._transition = transition if transition.active else None
        old, old_theme = self.palette_, self.state.theme
        view = self._view()
        set_reduced_motion(True)                   # the new pages appear complete below the covers
        try:
            change()
        finally:
            self._restore_view(view)               # first: the charts of its tabs are drawn before the fade
            set_reduced_motion(self.state.reduce_motion)
            self.overlay.resume_motion()
            new, faded = self.palette_, transition.active
            switches = [self.theme_switch, *(w.theme for w in others if isinstance(w, SettingsDialog))]

            def step(progress: float) -> None:
                if faded and new != old:
                    titlebar.blend(old, new, progress)
                    for switch in filter(shiboken6.isValid, switches):
                        switch.set_palette_colors(mixed(old, new, progress, ThemeSwitch.TOKENS))
                if progress >= 1.0 and self._transition is transition:
                    self._transition = None

            def slide() -> None:
                for switch in filter(shiboken6.isValid, switches):
                    switch.slide_from(old_theme)

            transition.start(step, switches, slide)

    def _view(self) -> dict[str, Any]:
        """What the user sees and entered on every page (a rebuild must not throw it away)."""
        focus = self.focusWidget()                 # of this window, also while a dialog is open
        return {"pages": [capture(self.pages.widget(i)) for i in range(self.pages.count())],
                "compare": self.compare_page.view(), "check": self.validation_page.predictions.outcome(),
                "split": self.basic_page.split_panel.suggestion, "feedback": self.feedback_page.view(),
                "focus": None if focus is None or self._settings_dialog is not None or not self.isAncestorOf(focus)
                else "switch" if self.theme_switch.isAncestorOf(focus) else "page"}

    def _restore_view(self, view: dict[str, Any]) -> None:
        self.compare_page.restore(view["compare"])
        self.validation_page.predictions.restore(view["check"])
        self.basic_page.split_panel.restore(view["split"])
        self.feedback_page.restore(view["feedback"])
        for index, state in enumerate(view["pages"]):
            restore(self.pages.widget(index), state)
        target = {"switch": self.theme_switch.group.checkedButton(), "page": self.pages.currentWidget()}.get(view["focus"])
        if target is not None:      # later: after an arrow key Qt still gives the focus to the replaced button
            QTimer.singleShot(0, target, target.setFocus)

    def _choose_theme(self, theme: str) -> None:
        """Theme switch in the top bar. Applied after its click: the change deletes the switch itself."""
        QTimer.singleShot(0, self, lambda: self._set_theme(theme))

    def _set_theme(self, theme: str) -> None:
        if resolve(theme) == self.palette_:
            self.state.set_theme(theme)            # e.g. dark → system on a dark OS: only remembered
        else:
            self._change_look(lambda: self.state.set_theme(theme))

    def _shutdown_pages(self) -> None:
        """End the background work of the current pages (before they are deleted)."""
        previous, self.validation_page = getattr(self, "validation_page", None), None
        if previous is not None:
            previous.predictions.task.shutdown()   # its thread must end before the old page is deleted

    def _on_system_scheme(self, *_: object) -> None:
        if self.state.theme == "system" and resolve("system") != self.palette_:
            dialog = self._settings_dialog
            if dialog is None:
                self._change_look(self._apply_theme)
            else:
                self._change_look(lambda: (self._apply_theme(), dialog.refresh(self.palette_)), dialog)

    def _shortcuts(self) -> None:
        """Window-wide keyboard shortcuts (created once; they survive rebuilds)."""
        actions = {"load": self.load_dataset, "start": self.start_analysis, "report": self._top_report,
                   "settings": self.open_settings, "cancel": self._cancel_shortcut,
                   "feedback": lambda: self.overlay.mode == "hidden" and self._go(FEEDBACK_INDEX)}
        self.shortcuts = {}
        for name, slot in actions.items():
            shortcut = QShortcut(QKeySequence(SHORTCUTS[name]), self)
            shortcut.activated.connect(slot)
            self.shortcuts[name] = shortcut
        for index in range(len(NAV)):
            shortcut = QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self)
            shortcut.activated.connect(lambda i=index: self.overlay.mode == "hidden" and self._go(i))
            self.shortcuts[f"page{index + 1}"] = shortcut

    def _build(self) -> None:
        self._shutdown_pages()
        self.translator = Translator(self.state.language)
        self._translate_qt(self.state.language)
        self.setWindowTitle(f"Searchingtih — {self.t('app.tagline')}")
        root = QWidget()
        root.setObjectName("root")
        body = QHBoxLayout(root)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._sidebar())
        column = QVBoxLayout()
        column.setSpacing(0)
        column.addWidget(self._top_bar())
        self.pages = QStackedWidget()
        self.dashboard = DashboardPage(self.state, self.t)
        self.dashboard.start_requested.connect(self.start_analysis)
        self.dashboard.config_loaded.connect(self._on_config_loaded)
        self.dashboard.error.connect(lambda exc: show_error(self, self.t, exc))
        self.datasets_page = DatasetsPage(self.state, self.t)
        self.datasets_page.add_requested.connect(self.load_dataset)
        self.datasets_page.remove_requested.connect(self.remove_dataset)
        self.datasets_page.analyze_requested.connect(self.start_analysis)
        self.reports_page = ReportsPage(self.state, self.t)
        self.reports_page.report_requested.connect(self.create_report)
        self.reports_page.json_requested.connect(self.export_json)
        self.reports_page.csv_requested.connect(self.export_csv)
        self.compare_page = ComparePage(self.state, self.t)
        self.compare_page.error.connect(lambda exc: show_error(self, self.t, exc))
        self.compare_page.report_requested.connect(self.create_compare_report)
        self.results_page = ResultsPage(self.state, self.t)
        self.basic_page = BasicPage(self.state, self.t)
        self.validation_page = ValidationPage(self.state, self.t)
        self.feedback_page = FeedbackPage(self.t, self.palette_, self.feedback_sender)
        for page in (self.results_page, self.basic_page, self.validation_page):
            page.load_requested.connect(self.load_dataset)
            page.start_requested.connect(self.start_analysis)
        for page in (self.results_page, self.basic_page):
            page.copied.connect(self._status)
        self.basic_page.split_panel.written.connect(lambda path: self._status("gui.status.split_written", path=path))
        for page in (self.datasets_page, self.basic_page, self.validation_page, self.dashboard,
                     self.results_page, self.compare_page, self.reports_page, self.feedback_page):
            self.pages.addWidget(_scrolled(page))
        column.addWidget(self.pages, 1)
        body.addLayout(column, 1)
        guard_wheel(root)
        self.setCentralWidget(root)
        self.toast = Toast(root, self.t("gui.common.close"))
        self.toast.top = self.top_bar.sizeHint().height() + 4       # below the buttons of the top bar
        self.toast.action.clicked.connect(lambda: (self._go(NAV_INDEX["results"]), self._close_banner()))
        self.toast.close_button.clicked.connect(self._close_banner)
        self.toast.on_timeout = self._close_banner
        self.toast.wheel_target = lambda: self.pages.currentWidget().verticalScrollBar()
        self._show_banner(animate=False)
        self._fit_top_bar(self.width())
        self.overlay = AnalysisOverlay(root, self.palette_, self.t("gui.status.cancel"),
                                       lambda value: self.t("gui.status.percent", value=value),
                                       self.t("gui.overlay.background"),
                                       [(stage, self.t(f"stage.{stage}")) for stage in STAGES])
        self.overlay.cancel_requested.connect(self.runner.cancel)
        self.overlay.background_requested.connect(self._to_background)
        self._go(self._page_index)
        self._refresh_dataset_list()
        self._set_running(self.runner.busy)
        if self.runner.busy:
            if self._progress[1]:      # the stage name in the new language
                self._status("gui.status.stage_running", stage=self._stage_name(*self._progress[1:]))
            if not self._backgrounded:
                entry = self._running_entry
                self.overlay.show_running(self.t("gui.overlay.running", name=entry.name if entry else ""),
                                          self._progress[0])
                self.overlay.set_progress(self._progress[0], self._stage_text(*self._progress[1:]), self._progress[1])

    def _on_config_loaded(self) -> None:
        """Show the loaded analysis settings; a feedback message being written is not part of them."""
        view = self.feedback_page.view()
        self._build()
        self.feedback_page.restore(view)

    def _translate_qt(self, language: str) -> None:
        """Texts Qt itself shows (context menus, file and message dialogs) in the interface language."""
        app = QApplication.instance()
        app.removeTranslator(self._qt_translator)
        if self._qt_translator.load(f"qtbase_{language}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            app.installTranslator(self._qt_translator)

    def _logo(self) -> QLabel:
        logo = QLabel()
        picture = asset("logo.png")
        if picture.isNull():
            logo.setText("Searchingtih")
            logo.setObjectName("appTitle")
        else:
            ratio = self.devicePixelRatioF()
            picture = picture.scaledToWidth(round(LOGO_PX * ratio), Qt.TransformationMode.SmoothTransformation)
            logo.setPixmap(_rounded(picture, LOGO_RADIUS_PX * ratio, ratio))   # the logo's dark plate as a badge
        logo.setAccessibleName("Searchingtih")
        logo.setContentsMargins(SIDE_LEFT_PX, 0, 0, 10)
        return logo

    def _top_bar(self) -> QWidget:
        """Tabs on the left; theme switch and buttons on the right, below the tabs when there is no room."""
        self.top_bar = bar = QWidget()
        bar.setObjectName("topBar")
        self._top_grid = grid = QGridLayout(bar)
        grid.setContentsMargins(MARGIN_PX, 14, MARGIN_PX, 12)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        self.nav = NavBar([self.t(key) for _, key in NAV])
        self.nav.selected.connect(self._go)
        for index in range(len(NAV)):
            button = self.nav.button(index)
            if button is not None:
                button.setToolTip(f"Ctrl+{index + 1}")
        grid.addWidget(self.nav, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._actions = actions = QWidget()
        layout = QHBoxLayout(actions)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        # Progress of an analysis running in the background (the analysis window shows it otherwise).
        self.top_progress = QProgressBar()
        self.top_progress.setRange(0, 100)
        self.top_progress.setFixedWidth(110)
        self.top_progress.setTextVisible(False)
        self.top_progress.setAccessibleName(self.t("gui.status.working"))
        self.top_progress.setVisible(False)
        layout.addWidget(self.top_progress, 0, Qt.AlignmentFlag.AlignVCenter)
        self.theme_switch = ThemeSwitch(self.palette_, {name: self.t(f"gui.theme.{name}") for name in THEMES},
                                        self.state.theme)
        self.theme_switch.chosen.connect(self._choose_theme)
        layout.addWidget(self.theme_switch, 0, Qt.AlignmentFlag.AlignVCenter)
        self._work_buttons: list[QPushButton] = []       # not needed on the feedback page
        for key, slot, shortcut in (("gui.top.load", self.load_dataset, "load"),
                                    ("gui.top.report", self._top_report, "report")):
            button = QPushButton(self.t(key))
            button.setToolTip(SHORTCUTS[shortcut])
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(slot)
            self._work_buttons.append(button)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.settings_button = self._icon_button("gear", "gui.top.settings", "settings")
        self.settings_button.clicked.connect(self._open_settings_later)
        self.feedback_button = self._icon_button("chat", "gui.top.feedback", "feedback")
        self.feedback_button.setCheckable(True)
        self.feedback_button.clicked.connect(lambda: self._go(FEEDBACK_INDEX))
        for button in (self.settings_button, self.feedback_button):
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(actions, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        # One row must not keep the window from becoming narrower: then there are two.
        bar.setMinimumWidth(max(self.nav.sizeHint().width(), actions.sizeHint().width()) + 2 * MARGIN_PX
                            + 2 * grid.horizontalSpacing())
        return bar

    def _icon_button(self, name: str, key: str, shortcut: str) -> QPushButton:
        button = QPushButton(icon(name, self.palette_.accent_text, self.palette_.accent_ink), "")
        button.setObjectName("topIcon")
        button.setFixedSize(38, 36)
        button.setIconSize(QSize(20, 20))
        button.setToolTip(f"{self.t(key)} ({SHORTCUTS[shortcut]})")
        button.setAccessibleName(self.t(key))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    def _sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidebar")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        side.setFixedWidth(SIDEBAR_PX)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 18, 0, 14)
        layout.setSpacing(8)
        layout.addWidget(self._logo())
        header = QHBoxLayout()
        header.setContentsMargins(SIDE_LEFT_PX, 0, SIDE_RIGHT_PX, 0)
        heading = QLabel(self.t("gui.sidebar.history"))
        heading.setObjectName("sidebarTitle")
        header.addWidget(heading, 1)
        add = QPushButton("+")
        add.setObjectName("iconButton")
        add.setFixedSize(30, 30)
        add.setToolTip(f"{self.t('gui.top.load')} ({SHORTCUTS['load']})")
        add.setAccessibleName(self.t("gui.top.load"))
        add.setCursor(Qt.CursorShape.PointingHandCursor)
        add.clicked.connect(self.load_dataset)
        header.addWidget(add)
        layout.addLayout(header)
        self.dataset_list = QListWidget()
        self.dataset_list.setObjectName("history")
        self.dataset_list.setAccessibleName(self.t("gui.sidebar.history"))
        self.dataset_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dataset_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.dataset_list.customContextMenuRequested.connect(self._history_menu)
        self.dataset_list.currentRowChanged.connect(self.state.select)
        self.dataset_list.itemClicked.connect(self._on_history_clicked)
        self.history_empty = QLabel(self.t("gui.sidebar.empty"))
        self.history_empty.setObjectName("sideMuted")
        self.history_empty.setWordWrap(True)
        self.history_empty.setContentsMargins(18, 4, 18, 0)
        layout.addWidget(self.history_empty)
        layout.addWidget(self.dataset_list, 1)
        layout.addStretch(0)
        layout.addLayout(self._status_lines())
        return side

    def _history_info(self, entry: DatasetEntry) -> tuple[str, str]:
        """The two small lines under a dataset's name: counts (or status), and score and time of the analysis."""
        if entry.status == "running":
            return self.t("gui.sidebar.running", percent=int(round(entry.progress * 100))), ""
        summary = entry.summary
        if entry.status == "stale":
            first = self.t("gui.sidebar.stale")
        elif summary:
            parts = [self.t(f"gui.sidebar.{key}", count=_number(summary[key]))
                     for key in ("images", "labels", "classes") if key in summary]
            first = " · ".join(parts)
        else:
            first = self.t(f"gui.status.{entry.status}")
        date = ""
        if summary.get("analyzed_at"):
            try:
                date = datetime.fromisoformat(summary["analyzed_at"]).strftime("%d.%m.%Y %H:%M")
            except ValueError:
                pass
        if entry.status != "stale" and "score" in summary:
            score = self.t("gui.sidebar.score", score=whole_points(summary["score"]))
            return first, f"{score} · {date}" if date else score
        return first, self.t("gui.sidebar.when", date=date) if date else ""

    def _history_item(self, entry: DatasetEntry) -> QWidget:
        """Sidebar row: status dot, dataset name, a summary line and the time of the last analysis."""
        row = QWidget(self.dataset_list)      # in the panel from the start: texts are measured in its font
        row.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(12, 8, 10, 8)
        layout.setSpacing(10)
        dot = QLabel()
        palette = self.palette_
        color = {"done": palette.accent, "running": palette.warning, "failed": palette.error,
                 "stale": palette.warning}.get(entry.status, palette.pending)
        dot.setPixmap(_dot(color))
        dot.setFixedWidth(12)
        dot.setContentsMargins(0, 5, 0, 0)     # level with the name's first line
        layout.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        texts = QVBoxLayout()
        texts.setSpacing(1)
        name = QLabel()
        name.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        name.setObjectName("historyName")
        name.ensurePolished()      # measure with the stylesheet's bold font, not the default one
        name.setText(name.fontMetrics().elidedText(entry.name, Qt.TextElideMode.ElideMiddle,
                                                   SIDEBAR_PX - HISTORY_TEXT_INSET_PX))
        first, when = self._history_info(entry)
        detail = QLabel(first)
        detail.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        detail.setObjectName("historyInfo")
        detail.setWordWrap(True)      # the counts of a large dataset take a second line
        texts.addWidget(name)
        texts.addWidget(detail, 0, Qt.AlignmentFlag.AlignLeft)
        if when:
            stamp = QLabel(when)
            stamp.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
            stamp.setObjectName("historyInfo")
            texts.addWidget(stamp)
        if entry.status == "running":
            self._running_label = detail
        layout.addLayout(texts, 1)
        detail.ensurePolished()
        width = SIDEBAR_PX - HISTORY_TEXT_INSET_PX
        detail.setFixedSize(width, detail.heightForWidth(width))
        row.setToolTip(plain_tip("\n".join(part for part in (str(entry.path), self.t(f"gui.status.{entry.status}"), when)
                                            if part)))
        row.setAccessibleName(f"{entry.name} — {first}")
        return row

    def _show_banner(self, message: tuple[str, dict] | None = None, animate: bool = True) -> None:
        """'Analysis finished' message with a button to the results; it leaves by itself after a while."""
        if message is not None:
            self._banner_message = message
        if self._banner_message is not None:
            key, params = self._banner_message
            self.toast.show_message(self.t(key, **params), self.t("gui.banner.show"), animate)

    def _close_banner(self) -> None:
        self._banner_message = None
        self.toast.leave()

    def _status_lines(self) -> QVBoxLayout:
        """What the program does, at the bottom of the left panel."""
        lines = QVBoxLayout()
        lines.setContentsMargins(18, 6, 18, 0)
        lines.setSpacing(2)
        self.ready = QLabel(self.t("gui.status.idle"))
        self.ready.setObjectName("sidebarTitle")
        self.status_text = QLabel()
        self.status_text.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.status_text.setObjectName("sideMuted")
        self.status_text.setMaximumWidth(SIDEBAR_PX - 36)
        lines.addWidget(self.ready)
        lines.addWidget(self.status_text)
        self._status(self._status_message[0], **self._status_message[1])
        return lines

    def _go(self, index: int) -> None:
        changed = index != self.pages.currentIndex()
        self._page_index = index
        self.pages.setCurrentIndex(index)
        if changed and self.isVisible():
            page = self.pages.currentWidget().widget()
            enter(page, page.parts() if hasattr(page, "parts") else
                  [part for part in page.findChildren(QFrame, options=Qt.FindChildOption.FindDirectChildrenOnly)])
        on_feedback = index == FEEDBACK_INDEX
        if on_feedback:
            self.nav.clear()
        else:
            self.nav.set_current(index, animate=changed)
        self.feedback_button.setChecked(on_feedback)
        for button in self._work_buttons:
            button.setVisible(not on_feedback)
        self._fit_top_bar(self.width())

    def _refresh_dataset_list(self) -> None:
        self._running_label = None
        self.dataset_list.blockSignals(True)
        self.dataset_list.clear()
        for entry in self.state.datasets:
            item = QListWidgetItem()
            row = self._history_item(entry)
            item.setSizeHint(QSize(SIDEBAR_PX - HISTORY_ROW_INSET_PX, row.sizeHint().height() + HISTORY_FRAME_PX))
            self.dataset_list.addItem(item)
            self.dataset_list.setItemWidget(item, row)
        self.dataset_list.setCurrentRow(self.state.current)
        self.dataset_list.blockSignals(False)
        self.history_empty.setVisible(not self.state.datasets)
        self.dataset_list.setVisible(bool(self.state.datasets))

    def _sync_dataset_selection(self) -> None:
        """Highlight the selected dataset when the selection changes elsewhere (e.g. a folder is loaded)."""
        if self.dataset_list.currentRow() != self.state.current:
            self.dataset_list.blockSignals(True)
            self.dataset_list.setCurrentRow(self.state.current)
            self.dataset_list.blockSignals(False)

    def _on_history_clicked(self, item: QListWidgetItem) -> None:
        """Clicking a set that has no usable result (never analysed, or its files changed) analyses it."""
        entry = self.state.current_entry()
        if entry is not None and entry.status in ("pending", "stale") and not self.runner.busy:
            self.start_analysis()

    def _history_menu(self, position) -> None:
        """Right-click menu of a sidebar row: analyse again, open its folder, copy its path, remove it."""
        item = self.dataset_list.itemAt(position)
        if item is None:
            return
        row = self.dataset_list.row(item)
        self.state.select(row)
        entry = self.state.current_entry()
        if entry is None:
            return
        menu = QMenu(self)
        analyse = menu.addAction(self.t("gui.sidebar.menu.analyze"), lambda: self.start_analysis(entry))
        analyse.setEnabled(not self.runner.busy)
        menu.addAction(self.t("gui.sidebar.menu.open_folder"), lambda: reveal(entry.path))
        menu.addAction(self.t("gui.sidebar.menu.copy_path"),
                       lambda: (copy_text(str(entry.path)), self._status("gui.status.copied_path")))
        menu.addSeparator()
        menu.addAction(self.t("gui.sidebar.menu.remove"), lambda: self.remove_dataset(entry))
        menu.exec(self.dataset_list.viewport().mapToGlobal(position))

    def _set_running(self, running: bool) -> None:
        self.dashboard.set_running(running)
        self.top_progress.setVisible(running and self._backgrounded)
        self.top_progress.setValue(int(round(self._progress[0] * 100)) if running else 0)
        self.ready.setText(self.t("gui.status.working") if running else self.t("gui.status.idle"))
        self._fit_top_bar(self.width())            # the progress bar takes room

    # ------------------------------------------------------------------ opening results
    def _open_on_start(self) -> None:
        """Show the restored dataset from the cache, or analyse it when that is not possible."""
        entry = self.state.current_entry()
        if entry is None:
            return
        self._open_current()
        if entry.result is None and not self.runner.busy:
            self.start_analysis()

    def _open_current(self) -> None:
        """Load the selected dataset's result from the cache if it has none in memory yet."""
        entry = self.state.current_entry()
        if entry is None or entry.result is not None or entry.status != "done" or self.cache is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = self.cache.load_unchanged(entry.path)
            if result is None:
                entry.previous = self.cache.load_latest(entry.path)   # for "since last analysis"
                entry.status = "stale" if entry.previous is not None else "pending"
            else:
                entry.result = result
        except Exception:  # noqa: BLE001 - a broken cache never stops the app
            logging.getLogger(__name__).exception("Result cache could not be read")
            entry.status = "pending"
        finally:
            QApplication.restoreOverrideCursor()
        self.state.notify_entry_changed()
        if entry.result is not None:
            self._status("gui.status.from_cache", name=entry.name)

    # ------------------------------------------------------------------ actions
    def load_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.t("gui.top.load"))
        if folder:
            self.add_folders([Path(folder)])

    def add_folders(self, folders: list[Path]) -> int:
        """Add dataset folders (file dialog or drag and drop); returns how many were folders."""
        accepted = [folder for folder in folders if folder.is_dir()]   # files are skipped
        for folder in accepted:
            self.state.add_dataset(folder)
        added = len(accepted)
        if added:
            self._status("gui.status.loaded", name=accepted[0].name if added == 1 else str(added))
            if self._page_index == NAV_INDEX["datasets"] and len(self.state.datasets) == added:
                self._go(NAV_INDEX["algorithms"])     # first dataset: on to the analysis settings
        return added

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if any(url.isLocalFile() and Path(url.toLocalFile()).is_dir() for url in urls):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        folders = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if self.add_folders(folders):
            event.acceptProposedAction()
        else:
            self._status("gui.status.drop_folders_only")
            event.ignore()

    def start_analysis(self, entry: DatasetEntry | None = None) -> None:
        entry = entry if isinstance(entry, DatasetEntry) else self.state.current_entry()
        if entry is None:
            show_error(self, self.t, ("gui.error.no_dataset", {}))
            return
        if self.runner.busy:
            self._status("gui.status.already_running")
            return
        if entry.result is None and entry.previous is None and self.cache is not None:
            try:
                entry.previous = self.cache.load_latest(entry.path)
            except Exception:  # noqa: BLE001 - only the "since last analysis" view needs it
                logging.getLogger(__name__).exception("Result cache could not be read")
        self._before = (entry.status, entry.error)
        entry.status, entry.error, entry.progress = "running", "", 0.0
        self._progress = (0.0, "", "")
        self._running_entry = entry
        self._close_banner()
        self._backgrounded = not self.state.show_overlay
        self.state.notify_entry_changed()
        self._set_running(True)
        if self._backgrounded:
            self._status("gui.status.background", name=entry.name)
        else:
            self.overlay.show_running(self.t("gui.overlay.running", name=entry.name))
        # The analysis process also stores the result in the cache (off the UI thread).
        try:
            self.runner.start(entry.path, self.state.config, cache_dir=self.cache.directory if self.cache else None)
        except OSError as exc:                     # the system refused a new process
            logging.getLogger(__name__).exception("The analysis process could not be started")
            self._on_failed("gui.error.unexpected", {"reason": type(exc).__name__, "log": str(LOG_FILE)})
            return
        self._go(NAV_INDEX["results"])     # results appear there when the analysis finishes

    def _to_background(self) -> None:
        """Hide the overlay; the analysis goes on and its progress shows in the sidebar."""
        self._backgrounded = True
        self.overlay.dismiss()
        self._set_running(self.runner.busy)
        entry = self._running_entry
        self._status("gui.status.background", name=entry.name if entry else "")

    def _cancel_shortcut(self) -> None:
        if self.overlay.isVisible():     # the window-wide shortcut sees Esc before the overlay does
            self.overlay.key_pressed(escape=True)
        elif self.runner.busy:
            self.runner.cancel()
            self._status("gui.status.cancelling")

    def _stage_name(self, stage: str, detail: str) -> str:
        """'Stage — algorithm' in the current language."""
        text = self.t(f"stage.{stage}")
        return f"{text} — {self.t(f'algo.{detail}.name')}" if detail else text

    def _stage_text(self, stage: str, detail: str) -> str:
        """'Stage — algorithm…' for the overlay ('' before the first progress report)."""
        return self.t("gui.status.stage_running", stage=self._stage_name(stage, detail)) if stage else ""

    def _on_progress(self, stage: str, fraction: float, detail: str) -> None:
        self._progress = (fraction, stage, detail)
        self._status("gui.status.stage_running", stage=self._stage_name(stage, detail))
        self.top_progress.setValue(int(round(fraction * 100)))
        entry = self._running_entry
        if entry is not None:
            entry.progress = fraction
            if self._running_label is not None:
                self._running_label.setText(self.t("gui.sidebar.running", percent=int(round(fraction * 100))))
        if not self._backgrounded:
            self.overlay.set_progress(fraction, self._stage_text(stage, detail), stage)

    def _on_finished(self, result: AnalysisResult) -> None:
        entry = self._running_entry
        if entry.result is not None:
            entry.previous = entry.result          # for "since last analysis"
        entry.status, entry.result, entry.progress = "done", result, 1.0
        entry.summary = summary_of(result)
        self._progress = (1.0, "", "")
        message = ("gui.status.finished", {"count": len(result.recommendations), "errors": result.n_errors})
        self._status(message[0], **message[1])
        self._set_running(False)
        self._show_banner(("gui.banner.finished", {"name": entry.name, "count": len(result.recommendations),
                                                   "errors": result.n_errors,
                                                   "score": whole_points(entry.summary["score"])}))
        if not self._backgrounded:
            self.overlay.show_done(self.t("gui.overlay.done"), self.t(*message[:1], **message[1]))
        self._backgrounded = False
        if not self.isActiveWindow():
            QApplication.alert(self)               # taskbar flash: the user may be in another window
        self.state.notify_entry_changed()

    def _on_failed(self, key: str, params: dict) -> None:
        entry = self._running_entry
        cancelled = key == "error.cancelled"
        # Cancelling changes nothing: an earlier result is as valid (or outdated) as before.
        entry.status, entry.error = self._before if cancelled else ("failed", self.t(key, **params))
        entry.progress = 0.0
        self._progress = (0.0, "", "")
        self._backgrounded = False
        self.overlay.dismiss()
        self._status(key, **params)
        self._set_running(False)
        self.state.notify_entry_changed()
        if not cancelled:
            if not self.isActiveWindow():
                QApplication.alert(self)
            show_error(self, self.t, (key, params))

    def create_report(self, language: str | None) -> None:
        """Write the selected dataset's HTML report (asks for the file) and open it."""
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            show_error(self, self.t, ("gui.error.no_result", {}))
            return
        self._write_and_open(f"{entry.name}_report.html",
                             lambda path: write_report(entry.result, path, language or self.state.language))

    def _write_and_open(self, default_name: str, writer: Callable[[Path], object],
                        extra_roots: tuple[Path, ...] = ()) -> None:
        """Ask for a path, write a report with ``writer``, show every failure as a message, open it."""
        path = choose_report_path(self, self.t, default_name)
        if path is None:
            return
        if path.suffix.lower() != ".html":   # it is opened afterwards: never as e.g. a .bat
            path = path.with_name(path.name + ".html")
        if self._write(path, writer, extra_roots):
            self.reports_page.add_history(path)
            self._status("gui.status.report_written", path=str(path))
            webbrowser.open(path.resolve().as_uri())

    def _write(self, path: Path, writer: Callable[[Path], object], extra_roots: tuple[Path, ...] = ()) -> bool:
        """Run ``writer(path)`` after the output-path checks; every failure becomes a message."""
        try:
            check_output_path(path, [*(d.path for d in self.state.datasets), *extra_roots])
            writer(path)
        except SearchingtihError as exc:
            show_error(self, self.t, exc)
            return False
        except OSError:
            show_error(self, self.t, ("gui.error.save_failed", {"path": str(path)}))
            return False
        except Exception as exc:  # noqa: BLE001 - never a traceback for the user
            logging.getLogger(__name__).exception("Writing an output failed")
            show_error(self, self.t, ("gui.error.unexpected", {"reason": type(exc).__name__, "log": str(LOG_FILE)}))
            return False
        return True

    def export_json(self) -> None:
        """Save the selected dataset's results as one JSON file."""
        from searchingtih.report.export import write_json   # noqa: PLC0415 - only when used

        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            show_error(self, self.t, ("gui.error.no_result", {}))
            return
        path = choose_report_path(self, self.t, f"{entry.name}_results.json", "JSON (*.json)")
        if path is not None and self._write(path, lambda p: write_json(
                entry.result, p, self.reports_page.language.currentData() or self.state.language,
                dataset_roots=[d.path for d in self.state.datasets])):
            self._status("gui.status.export_written", path=str(path))

    def export_csv(self) -> None:
        """Save the selected dataset's result tables as CSV files in a chosen folder."""
        from searchingtih.report.export import write_csv   # noqa: PLC0415 - only when used

        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            show_error(self, self.t, ("gui.error.no_result", {}))
            return
        folder = QFileDialog.getExistingDirectory(self, self.t("gui.reports.export_csv"))
        if not folder:
            return
        target = Path(folder)
        if self._write(target / f"{entry.name}_csv", lambda p: write_csv(
                entry.result, p, dataset_roots=[d.path for d in self.state.datasets])):
            self._status("gui.status.export_written", path=str(target / f"{entry.name}_csv"))

    def _open_settings_later(self) -> None:
        """Top-bar button: open the dialog after the click, since a theme change deletes the button."""
        QTimer.singleShot(0, self, self.open_settings)

    def open_settings(self) -> None:
        """Slide the settings in; each change is applied as soon as it is made."""
        dialog = SettingsDialog(self.state.language, self.t, self, theme=self.state.theme, palette=self.palette_,
                                reduce_motion=self.state.reduce_motion, show_overlay=self.state.show_overlay)

        def apply() -> None:
            self.state.set_prefs(dialog.result_reduce_motion, dialog.result_show_overlay)
            same_look = resolve(dialog.result_theme) == self.palette_ and dialog.result_language == self.state.language

            def change() -> None:
                self.state.set_theme(dialog.result_theme)
                self.state.set_language(dialog.result_language)
                if not same_look:
                    dialog.refresh(self.palette_)   # redraw the open dialog in the new language / colors

            if same_look:
                change()                            # e.g. dark → system on a dark OS: only remembered
                self.theme_switch.set_value(self.state.theme)
            else:
                self._change_look(change, dialog)

        dialog.changed.connect(apply)
        focused = self.focusWidget()
        self._settings_dialog = dialog
        for shortcut in self.shortcuts.values():       # Esc and F5 belong to the drawer while it is open
            shortcut.setEnabled(False)
        dialog.exec()
        for shortcut in self.shortcuts.values():
            shortcut.setEnabled(True)
        self._settings_dialog = None
        if self.overlay.mode == "running":
            focused = self.overlay
        elif focused is None or not shiboken6.isValid(focused) or not focused.isVisible():   # rebuilt meanwhile
            focused = self.pages.currentWidget()
        focused.setFocus()
        dialog.deleteLater()

    def _top_report(self) -> None:
        """Top-bar report button: the comparison report on the Compare page, else the dataset report."""
        if self.pages.currentIndex() == NAV_INDEX["compare"]:   # pages sit inside scroll areas
            self.create_compare_report()
        else:
            self.create_report(None)

    def create_compare_report(self) -> None:
        """Write the current comparison as an HTML report."""
        result = self.state.comparison
        if result is None:
            show_error(self, self.t, ("gui.error.no_comparison", {}))
            return
        self._write_and_open("comparison_report.html",
                             lambda path: write_compare_report(result, path, self.state.language),
                             tuple(Path(d.root) for d in result.datasets))

    def remove_dataset(self, entry: DatasetEntry | None = None) -> None:
        """Remove a dataset (default: the selected one) unless it is being analysed; its cached result goes too."""
        entry = entry if isinstance(entry, DatasetEntry) else self.state.current_entry()
        if entry is None:
            return
        if self.runner.busy and entry is self._running_entry:
            self._status("gui.status.cannot_remove_running")
            return
        if self.cache is not None:
            try:
                self.cache.remove(entry.path)
            except Exception:  # noqa: BLE001 - removing from the list must still work
                logging.getLogger(__name__).exception("Cached result could not be removed")
        self.state.remove_entry(entry)

    def _status(self, key: str, **params) -> None:
        """Status bar message (i18n key), elided to fit; the full text is in the tooltip."""
        self._status_message = (key, params)
        text = self.t(key, **params)
        if key in TOASTS and self.isVisible():
            path = params.get("path")
            if path:                                # shortened in the middle: drive and file name stay readable
                path = self.toast.fontMetrics().elidedText(path, Qt.TextElideMode.ElideMiddle, TOAST_PATH_PX)
                self.toast.show_message(self.t(key, **{**params, "path": path}), tip=text)
            else:
                self.toast.show_message(text)
        metrics = self.status_text.fontMetrics()
        self.status_text.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, self.status_text.maximumWidth()))
        self.status_text.setToolTip(plain_tip(text))
        self.status_text.setAccessibleName(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit_top_bar(event.size().width())

    def _fit_top_bar(self, width: int) -> None:
        """Theme switch and buttons beside the tabs, or in a second row in a narrow window."""
        if self.theme_switch is None or not shiboken6.isValid(self.theme_switch):    # between two builds
            return
        room = width - SIDEBAR_PX - 2 * MARGIN_PX - 2 * self._top_grid.horizontalSpacing()
        row = 0 if self.nav.sizeHint().width() + self._actions.sizeHint().width() <= room else 1
        if self._top_grid.itemAtPosition(row, 2) is None:
            self._top_grid.removeWidget(self._actions)
            first, span = (2, 1) if row == 0 else (0, 3)          # its own row is as wide as the window
            self._top_grid.addWidget(self._actions, row, first, 1, span,
                                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.toast.top = self.top_bar.sizeHint().height() + 4

    def _on_feedback_sent(self, ok: bool) -> None:
        """The feedback page shows the result itself; on another page it would go unnoticed."""
        if self.pages.currentIndex() != FEEDBACK_INDEX:
            self._status("gui.status.feedback_sent" if ok else "gui.status.feedback_failed")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.feedback_sender.busy:
            self.hide()                       # the message still leaves; the user need not watch
            if not self.feedback_sender.wait():
                self._go(FEEDBACK_INDEX)      # not sent: the text is still there
                self.show()
                event.ignore()
                return
        if self._transition is not None:
            self._transition.finish()
        self.runner.shutdown()   # cancel and wait (a running QThread must not be destroyed); ends the analysis process
        self.validation_page.predictions.task.shutdown()
        if self.settings is not None:
            save_state(self.settings, self.state)
        super().closeEvent(event)
