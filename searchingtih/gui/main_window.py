"""Main window: top bar (logo + page tabs), sidebar of analysed datasets, pages, status bar and the analysis overlay."""

from __future__ import annotations

import logging
from collections.abc import Callable
import webbrowser
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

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
from searchingtih.gui.theme import resolve, stylesheet
from searchingtih.gui.widgets.animation import fade_in
from searchingtih.gui.widgets.nav import NavBar
from searchingtih.gui.widgets.overlay import AnalysisOverlay
from searchingtih.gui.widgets.wheel_guard import install_wheel_guard
from searchingtih.gui.worker import AnalysisRunner
from searchingtih.i18n import Translator
from searchingtih.gui.logs import LOG_FILE
from searchingtih.report.compare_render import write_compare_report
from searchingtih.report.render import check_output_path, write_report

#: Page tabs (page key → i18n key), left to right.
NAV = (("datasets", "gui.nav.datasets"), ("basic", "gui.nav.basic"), ("validation", "gui.nav.validation"),
       ("algorithms", "gui.nav.algorithms"),
       ("results", "gui.nav.results"), ("compare", "gui.nav.compare"), ("reports", "gui.nav.reports"))
NAV_INDEX = {key: index for index, (key, _) in enumerate(NAV)}
STATUS_COLORS = {"pending": "#6b737c", "running": "#f2b33d", "done": "#3bc4db", "failed": "#ec6263"}
#: Width of the analysed-datasets sidebar and height of the logo in the top bar (px).
SIDEBAR_PX = 250
LOGO_PX = 34
LOGO_RADIUS_PX = 7
#: Room in a sidebar row taken by the status dot and margins (name is elided to the rest) and by the list margins.
HISTORY_TEXT_INSET_PX = 70
HISTORY_ROW_INSET_PX = 20


def _asset(name: str) -> QPixmap:
    """A picture shipped in ``searchingtih/gui/assets`` (null pixmap if missing)."""
    return QPixmap(str(resources.files("searchingtih.gui").joinpath("assets", name)))


def app_icon() -> QIcon:
    """Window / taskbar icon (the logo's mark)."""
    return QIcon(_asset("icon.png"))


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
                           self.state.language_changed, self.state.theme_changed, self.state.history_changed):
                signal.connect(lambda: save_state(settings, self.state))
        app = QApplication.instance()
        if app is not None:
            install_wheel_guard(app)
            app.styleHints().colorSchemeChanged.connect(self._on_system_scheme)
        self.runner = AnalysisRunner()
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.state.datasets_changed.connect(self._refresh_dataset_list)
        self.state.current_changed.connect(self._sync_dataset_selection)
        self.state.language_changed.connect(self._build)
        self.state.theme_changed.connect(self._apply_theme)
        self.setWindowIcon(app_icon())
        self.resize(1500, 950)
        self._page_index = NAV_INDEX["algorithms"]   # start on "Algorithms", like the reference
        self._status_message: tuple[str, dict] = ("gui.status.ready", {})   # re-translated on rebuild
        self._progress: tuple[float, str, str] = (0.0, "", "")   # fraction, stage, algorithm: kept on rebuild
        self._apply_theme()
        if analyze_on_start and self.state.current_entry() is not None:
            QTimer.singleShot(0, self.start_analysis)

    # ------------------------------------------------------------------ UI
    def t(self, key: str, **params) -> str:
        return self.translator.t(key, **params)

    def _apply_theme(self) -> None:
        """Apply the chosen theme to the whole application and rebuild the widgets with its colors."""
        palette = resolve(self.state.theme)
        if getattr(self, "palette_", None) == palette:
            return                 # e.g. dark → system on a dark OS: same colors, no rebuild
        self.palette_ = palette
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(stylesheet(self.palette_))
        self._build()

    def _on_system_scheme(self, *_: object) -> None:
        if self.state.theme == "system" and resolve("system") != self.palette_:
            self._apply_theme()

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
        self.overlay = AnalysisOverlay(root, self.palette_, self.t("gui.status.cancel"),
                                       lambda value: self.t("gui.status.percent", value=value))
        self.overlay.cancel_requested.connect(self.runner.cancel)
        self._go(self._page_index)
        self._refresh_dataset_list()
        self._set_running(self.runner.busy)
        if self.runner.busy:
            if self._progress[1]:      # the stage name in the new language
                self._status("gui.status.stage_running", stage=self._stage_name(*self._progress[1:]))
            entry = getattr(self, "_running_entry", None)
            self.overlay.show_running(self.t("gui.overlay.running", name=entry.name if entry else ""),
                                      self._progress[0])
            self.overlay.set_progress(self._progress[0], self._stage_text(*self._progress[1:]))

    def _top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 6, 14, 0)
        layout.setSpacing(10)
        logo = QLabel()
        picture = _asset("logo.png")
        if picture.isNull():
            logo.setText("Searchingtih")
            logo.setObjectName("appTitle")
        else:
            ratio = self.devicePixelRatioF()
            picture = picture.scaledToHeight(int(LOGO_PX * ratio), Qt.TransformationMode.SmoothTransformation)
            logo.setPixmap(_rounded(picture, LOGO_RADIUS_PX * ratio, ratio))   # the logo's dark plate as a badge
        logo.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(logo)
        layout.addSpacing(18)
        self.nav = NavBar([self.t(key) for _, key in NAV])
        self.nav.selected.connect(self._go)
        layout.addWidget(self.nav, 0, Qt.AlignmentFlag.AlignBottom)
        layout.addStretch(1)
        for key, slot in (("gui.top.load", self.load_dataset), ("gui.top.report", self._top_report),
                          ("gui.top.settings", self.open_settings)):
            button = QPushButton(self.t(key))
            button.clicked.connect(slot)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        return bar

    def _sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(SIDEBAR_PX)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 18, 0, 12)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.setContentsMargins(18, 0, 12, 0)
        heading = QLabel(self.t("gui.sidebar.history"))
        heading.setObjectName("sidebarTitle")
        header.addWidget(heading, 1)
        add = QPushButton("+")
        add.setObjectName("iconButton")
        add.setFixedSize(28, 28)
        add.setToolTip(self.t("gui.top.load"))
        add.setCursor(Qt.CursorShape.PointingHandCursor)
        add.clicked.connect(self.load_dataset)
        header.addWidget(add)
        layout.addLayout(header)
        self.dataset_list = QListWidget()
        self.dataset_list.setObjectName("history")
        self.dataset_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dataset_list.currentRowChanged.connect(self.state.select)
        self.dataset_list.itemClicked.connect(self._on_history_clicked)
        self.history_empty = QLabel(self.t("gui.sidebar.empty"))
        self.history_empty.setObjectName("muted")
        self.history_empty.setWordWrap(True)
        self.history_empty.setContentsMargins(18, 4, 18, 0)
        layout.addWidget(self.history_empty)
        layout.addWidget(self.dataset_list, 1)
        return side

    def _history_item(self, entry) -> QWidget:
        """Sidebar row: status dot, dataset name and a one-line summary (or the status)."""
        row = QWidget()
        row.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(12, 8, 10, 8)
        layout.setSpacing(10)
        dot = QLabel()
        color = self.palette_.accent if entry.status == "done" else STATUS_COLORS[entry.status]
        dot.setPixmap(_dot(color))
        dot.setFixedWidth(12)
        dot.setContentsMargins(0, 5, 0, 0)     # level with the name's first line
        layout.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        texts = QVBoxLayout()
        texts.setSpacing(1)
        name = QLabel()
        name.setObjectName("historyName")
        name.ensurePolished()      # measure with the stylesheet's bold font, not the default one
        name.setText(name.fontMetrics().elidedText(entry.name, Qt.TextElideMode.ElideMiddle,
                                                   SIDEBAR_PX - HISTORY_TEXT_INSET_PX))
        if entry.result is not None:
            info = self.t("gui.sidebar.summary", images=f"{entry.result.dataset.num_label_files:,}".replace(",", " "),
                          classes=entry.result.dataset.num_classes)
        else:
            info = self.t(f"gui.status.{entry.status}")
        detail = QLabel(info)
        detail.setObjectName("historyInfo")
        texts.addWidget(name)
        texts.addWidget(detail)
        layout.addLayout(texts, 1)
        row.setToolTip(f"{entry.path}\n{self.t(f'gui.status.{entry.status}')}")
        return row

    def _status_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("statusBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 6, 18, 6)
        self.status_text = QLabel()
        self.status_text.setObjectName("muted")
        self.status_text.setMinimumWidth(320)
        self.status_text.setMaximumWidth(900)
        self.ready = QLabel(self.t("gui.status.idle"))
        self.ready.setObjectName("muted")
        layout.addWidget(self.status_text)
        layout.addStretch(1)
        layout.addWidget(self.ready)
        self._status(self._status_message[0], **self._status_message[1])
        return bar

    def _go(self, index: int) -> None:
        changed = index != self.pages.currentIndex()
        self._page_index = index
        self.pages.setCurrentIndex(index)
        if changed and self.isVisible():
            fade_in(self.pages.currentWidget(), slide=True)
        self.nav.set_current(index, animate=changed)

    def _refresh_dataset_list(self) -> None:
        self.dataset_list.blockSignals(True)
        self.dataset_list.clear()
        for entry in self.state.datasets:
            item = QListWidgetItem()
            row = self._history_item(entry)
            item.setSizeHint(QSize(SIDEBAR_PX - HISTORY_ROW_INSET_PX, row.sizeHint().height()))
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
        """Clicking a set that has no result in this session analyses it (results are never stored)."""
        entry = self.state.current_entry()
        if entry is not None and entry.status == "pending" and not self.runner.busy:
            self.start_analysis()

    def _set_running(self, running: bool) -> None:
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
        self._progress = (0.0, "", "")
        self._set_running(True)
        self._running_entry = entry
        self.overlay.show_running(self.t("gui.overlay.running", name=entry.name))
        self.runner.start(entry.path, self.state.config)
        self._go(NAV_INDEX["results"])     # results appear there when the analysis finishes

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
        self.overlay.set_progress(fraction, self._stage_text(stage, detail))

    def _on_finished(self, result: AnalysisResult) -> None:
        entry = self._running_entry
        entry.status, entry.result = "done", result
        self._progress = (1.0, "", "")
        self._status("gui.status.finished", count=len(result.recommendations), errors=result.n_errors)
        self._set_running(False)
        self.overlay.show_done(self.t("gui.overlay.done"),
                               self.t("gui.status.finished", count=len(result.recommendations),
                                      errors=result.n_errors))
        self.state.notify_entry_changed()

    def _on_failed(self, key: str, params: dict) -> None:
        entry = self._running_entry
        entry.status = "pending" if key == "error.cancelled" else "failed"
        entry.error = self.t(key, **params)
        self._progress = (0.0, "", "")
        self.overlay.dismiss()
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
                                dataset_roots=[d.path for d in self.state.datasets], theme=self.state.theme,
                                palette=self.palette_)
        if dialog.exec():
            self.state.set_config(dialog.result_config)
            self.state.set_theme(dialog.result_theme)
            self.state.set_language(dialog.result_language)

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

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.runner.shutdown()   # cancel and wait: destroying a running QThread aborts the process
        if self.settings is not None:
            save_state(self.settings, self.state)
        super().closeEvent(event)
