"""Main window: top bar, sidebar navigation, pages and status bar (layout of docs/ui_reference.png)."""

from __future__ import annotations

import logging
from collections.abc import Callable
import webbrowser
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout,
                               QWidget)

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.pipeline import AnalysisResult
from searchingtih.gui.pages.compare_page import ComparePage
from searchingtih.gui.pages.dashboard import DashboardPage
from searchingtih.gui.persistence import save_state
from searchingtih.gui.pages.other_pages import (DatasetsPage, ReportsPage, ValidationPage, choose_report_path,
                                                show_error)
from searchingtih.gui.pages.basic_page import BasicPage
from searchingtih.gui.pages.results_page import ResultsPage
from searchingtih.gui.settings_dialog import SettingsDialog
from searchingtih.gui.state import AppState
from searchingtih.gui.widgets.animation import SmoothProgress, fade_in
from searchingtih.gui.widgets.wheel_guard import install_wheel_guard
from searchingtih.gui.worker import AnalysisRunner
from searchingtih.i18n import Translator
from searchingtih.gui.logs import LOG_FILE
from searchingtih.report.compare_render import write_compare_report
from searchingtih.report.render import check_output_path, write_report

#: Sidebar entries (page key → i18n key), in the reference order.
NAV = (("datasets", "gui.nav.datasets"), ("basic", "gui.nav.basic"), ("validation", "gui.nav.validation"),
       ("algorithms", "gui.nav.algorithms"),
       ("results", "gui.nav.results"), ("compare", "gui.nav.compare"), ("reports", "gui.nav.reports"))
NAV_INDEX = {key: index for index, (key, _) in enumerate(NAV)}
STATUS_COLORS = {"pending": "#6b737c", "running": "#f2b33d", "done": "#3bc4db", "failed": "#ec6263"}


def _asset(name: str) -> QPixmap:
    """A picture shipped in ``searchingtih/gui/assets`` (null pixmap if missing)."""
    return QPixmap(str(resources.files("searchingtih.gui").joinpath("assets", name)))


def app_icon() -> QIcon:
    """Window / taskbar icon (the logo's mark)."""
    return QIcon(_asset("icon.png"))


def _dot(color: str) -> QIcon:
    pixmap = QPixmap(10, 10)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


def _scrolled(widget: QWidget) -> QScrollArea:
    widget.setObjectName("page")
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


class MainWindow(QMainWindow):
    """Owns the state and the analysis runner; rebuilds its widgets when the language changes."""

    def __init__(self, state: AppState | None = None, settings: QSettings | None = None,
                 analyze_on_start: bool = False) -> None:
        """``settings``: where the session is saved on every change and on close (None = not saved,
        e.g. in tests), so a forced kill or crash loses nothing.
        ``analyze_on_start``: analyse the selected (restored) dataset once the window is shown."""
        super().__init__()
        self.state = state or AppState()
        self.settings = settings
        if settings is not None:
            for signal in (self.state.datasets_changed, self.state.current_changed, self.state.config_changed,
                           self.state.language_changed, self.state.history_changed):
                signal.connect(lambda: save_state(settings, self.state))
        app = QApplication.instance()
        if app is not None:
            install_wheel_guard(app)
        self.runner = AnalysisRunner()
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.state.datasets_changed.connect(self._refresh_dataset_list)
        self.state.current_changed.connect(self._sync_dataset_selection)
        self.state.language_changed.connect(self._build)
        self.setWindowIcon(app_icon())
        self.resize(1500, 950)
        self._page_index = NAV_INDEX["algorithms"]   # start on "Algorithms", like the reference
        self._status_message: tuple[str, dict] = ("gui.status.ready", {})   # re-translated on rebuild
        self._progress_value = 0
        self._build()
        if analyze_on_start and self.state.current_entry() is not None:
            QTimer.singleShot(0, self.start_analysis)

    # ------------------------------------------------------------------ UI
    def t(self, key: str, **params) -> str:
        return self.translator.t(key, **params)

    def _build(self) -> None:
        self.translator = Translator(self.state.language)
        self.setWindowTitle(f"Searchingtih — {self.t('app.tagline')}")
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._top_bar())
        body = QHBoxLayout()
        body.setSpacing(0)
        body.addWidget(self._sidebar())
        self.pages = QStackedWidget()
        self.dashboard = DashboardPage(self.state, self.t)
        self.dashboard.start_requested.connect(self.start_analysis)
        self.datasets_page = DatasetsPage(self.state, self.t)
        self.datasets_page.add_requested.connect(self.load_dataset)
        self.datasets_page.remove_requested.connect(self.remove_dataset)
        self.datasets_page.analyze_requested.connect(self.start_analysis)
        self.reports_page = ReportsPage(self.state, self.t)
        self.reports_page.report_requested.connect(self.create_report)
        self.compare_page = ComparePage(self.state, self.t)
        self.compare_page.error.connect(lambda exc: show_error(self, self.t, exc))
        self.compare_page.report_requested.connect(self.create_compare_report)
        self.results_page = ResultsPage(self.state, self.t)
        self.basic_page = BasicPage(self.state, self.t)
        for page in (self.datasets_page, self.basic_page, ValidationPage(self.state, self.t), self.dashboard,
                     self.results_page, self.compare_page, self.reports_page):
            self.pages.addWidget(_scrolled(page))
        body.addWidget(self.pages, 1)
        outer.addLayout(body, 1)
        outer.addWidget(self._status_bar())
        self.setCentralWidget(root)
        self._go(self._page_index)
        self._refresh_dataset_list()
        self._set_running(self.runner.busy)

    def _top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 8, 12, 8)
        title = QLabel(f"Searchingtih - {self.t('app.tagline')}")
        title.setObjectName("appTitle")
        layout.addWidget(title)
        layout.addStretch(1)
        for key, slot in (("gui.top.load", self.load_dataset), ("gui.top.report", self._top_report),
                          ("gui.top.settings", self.open_settings)):
            button = QPushButton(self.t(key))
            button.clicked.connect(slot)
            layout.addWidget(button)
        return bar

    def _sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(250)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 20, 0, 16)
        logo = QLabel()
        picture = _asset("logo.png")
        if picture.isNull():
            logo.setText("Searchingtih")
            logo.setObjectName("appTitle")
        else:
            ratio = self.devicePixelRatioF()
            picture = picture.scaledToWidth(int(220 * ratio), Qt.TransformationMode.SmoothTransformation)
            picture.setDevicePixelRatio(ratio)
            logo.setPixmap(picture)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(logo)
        layout.addSpacing(18)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for index, (_, key) in enumerate(NAV):
            button = QPushButton(self.t(key))
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.clicked.connect(lambda _=False, i=index: self._go(i))
            self.nav_group.addButton(button, index)
            layout.addWidget(button)
        layout.addSpacing(24)
        heading = QLabel(self.t("gui.sidebar.loaded"))
        heading.setObjectName("sectionTitle")
        heading.setContentsMargins(16, 0, 0, 0)
        layout.addWidget(heading)
        self.dataset_list = QListWidget()
        self.dataset_list.setStyleSheet("QListWidget { border: none; background: transparent; }")
        self.dataset_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.dataset_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dataset_list.currentRowChanged.connect(self.state.select)
        layout.addWidget(self.dataset_list, 1)
        return side

    def _status_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 8, 18, 8)
        self.status_text = QLabel()
        self.status_text.setMinimumWidth(320)
        self.status_text.setMaximumWidth(620)
        self.progress = SmoothProgress()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.reset_to(self._progress_value)
        self.percent = QLabel("")
        self.percent.setMinimumWidth(48)
        self.cancel_button = QPushButton(self.t("gui.status.cancel"))
        self.cancel_button.clicked.connect(self.runner.cancel)
        self.ready = QLabel(self.t("gui.status.idle"))
        self.ready.setObjectName("muted")
        for widget, stretch in ((self.status_text, 0), (self.progress, 1), (self.percent, 0),
                                (self.cancel_button, 0), (self.ready, 0)):
            layout.addWidget(widget, stretch)
        self._status(self._status_message[0], **self._status_message[1])
        return bar

    def _go(self, index: int) -> None:
        changed = index != self.pages.currentIndex()
        self._page_index = index
        self.pages.setCurrentIndex(index)
        if changed and self.isVisible():
            fade_in(self.pages.currentWidget())
        button = self.nav_group.button(index)
        if button is not None:
            button.setChecked(True)

    def _refresh_dataset_list(self) -> None:
        self.dataset_list.blockSignals(True)
        self.dataset_list.clear()
        for entry in self.state.datasets:
            item = QListWidgetItem(_dot(STATUS_COLORS[entry.status]), entry.name)
            item.setToolTip(f"{entry.path}\n{self.t(f'gui.status.{entry.status}')}")
            self.dataset_list.addItem(item)
        self.dataset_list.setCurrentRow(self.state.current)
        self.dataset_list.blockSignals(False)

    def _sync_dataset_selection(self) -> None:
        """Highlight the selected dataset when the selection changes elsewhere (e.g. a folder is loaded)."""
        if self.dataset_list.currentRow() != self.state.current:
            self.dataset_list.blockSignals(True)
            self.dataset_list.setCurrentRow(self.state.current)
            self.dataset_list.blockSignals(False)

    def _set_running(self, running: bool) -> None:
        self.cancel_button.setVisible(running)
        self.progress.setVisible(True)
        self.dashboard.set_running(running)
        self.ready.setText(self.t("gui.status.working") if running else self.t("gui.status.idle"))

    # ------------------------------------------------------------------ actions
    def load_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.t("gui.top.load"))
        if folder:
            self.state.add_dataset(Path(folder))
            self._status("gui.status.loaded", name=Path(folder).name)

    def start_analysis(self) -> None:
        entry = self.state.current_entry()
        if entry is None:
            show_error(self, self.t, ("gui.error.no_dataset", {}))
            return
        if self.runner.busy:
            self._status("gui.status.already_running")
            return
        entry.status, entry.error = "running", ""
        self.state.notify_entry_changed()
        self._set_progress(0)
        self._set_running(True)
        self._running_entry = entry
        self.runner.start(entry.path, self.state.config)
        self._go(NAV_INDEX["results"])     # results appear there when the analysis finishes

    def _on_progress(self, stage: str, fraction: float, detail: str) -> None:
        text = self.t(f"stage.{stage}")
        if detail:
            text += f" — {self.t(f'algo.{detail}.name')}"
        self._status("gui.status.stage_running", stage=text)
        self._progress_value = int(fraction * 100)
        self.progress.animate_to(self._progress_value)
        self.percent.setText(self.t("gui.status.percent", value=int(fraction * 100)))

    def _on_finished(self, result: AnalysisResult) -> None:
        entry = self._running_entry
        entry.status, entry.result = "done", result
        self._set_progress(100)
        self.percent.setText("")
        self._status("gui.status.finished", count=len(result.recommendations), errors=result.n_errors)
        self._set_running(False)
        self.state.notify_entry_changed()

    def _on_failed(self, key: str, params: dict) -> None:
        entry = self._running_entry
        entry.status = "pending" if key == "error.cancelled" else "failed"
        entry.error = self.t(key, **params)
        self._set_progress(0)
        self.percent.setText("")
        self._status(key, **params)
        self._set_running(False)
        self.state.notify_entry_changed()
        if key != "error.cancelled":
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
        try:
            check_output_path(path, [*(d.path for d in self.state.datasets), *extra_roots])
            writer(path)
        except SearchingtihError as exc:
            show_error(self, self.t, exc)
            return
        except OSError:
            show_error(self, self.t, ("gui.error.save_failed", {"path": str(path)}))
            return
        except Exception as exc:  # noqa: BLE001 - never a traceback for the user
            logging.getLogger(__name__).exception("Report writing failed")
            show_error(self, self.t, ("gui.error.unexpected", {"reason": type(exc).__name__, "log": str(LOG_FILE)}))
            return
        self.reports_page.add_history(path)
        self._status("gui.status.report_written", path=str(path))
        webbrowser.open(path.resolve().as_uri())

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.state.config, self.state.language, self.t,
                                lambda exc: show_error(self, self.t, exc), self,
                                dataset_roots=[d.path for d in self.state.datasets])
        if dialog.exec():
            self.state.set_config(dialog.result_config)
            self.state.set_language(dialog.result_language)

    def _top_report(self) -> None:
        """Top-bar report button: the comparison report on the Compare page, else the dataset report."""
        if self.pages.currentWidget() is self.compare_page:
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

    def remove_dataset(self) -> None:
        """Remove the selected dataset unless it is being analyzed."""
        entry = self.state.current_entry()
        if entry is not None and self.runner.busy and entry is getattr(self, "_running_entry", None):
            self._status("gui.status.cannot_remove_running")
            return
        self.state.remove_current()

    def _status(self, key: str, **params) -> None:
        """Status bar message (i18n key), elided to fit; the full text is in the tooltip."""
        self._status_message = (key, params)
        text = self.t(key, **params)
        metrics = self.status_text.fontMetrics()
        self.status_text.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, self.status_text.maximumWidth()))
        self.status_text.setToolTip(text)

    def _set_progress(self, value: int) -> None:
        self._progress_value = value
        self.progress.reset_to(value)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.runner.shutdown()   # cancel and wait: destroying a running QThread aborts the process
        if self.settings is not None:
            save_state(self.settings, self.state)
        super().closeEvent(event)
