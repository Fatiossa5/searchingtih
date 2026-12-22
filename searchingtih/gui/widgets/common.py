"""Small reusable widgets: panels, stat cards, chart canvas, data tables."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPalette, QTextOption
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSlider, QFrame, QHBoxLayout, QHeaderView, QLabel, QMenu,
                               QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

from searchingtih.gui.widgets.animation import count_up
from searchingtih.gui.widgets.files import copy_text, dataset_file, reveal
from searchingtih.gui.widgets.wheel_guard import enclosing_scroll_area

if TYPE_CHECKING:            # matplotlib is loaded when the first chart is drawn: the window opens faster
    from matplotlib.figure import Figure

CELL_SLACK_PX = 12   # extra column width: text drawn at fractional DPI (125 %) is a few px wider than measured
#: A donut chart gets at least this much width (px); narrower canvases wrap the donuts into rows.
DONUT_MIN_PX = 190
#: Height per row of donuts, plus room for the legend (px).
DONUT_ROW_PX = 250
DONUT_LEGEND_PX = 70



def plain_tip(text: str) -> str:
    """A tooltip that shows ``text`` literally: Qt would render a tooltip that looks like HTML
    (e.g. a crafted class or folder name with ``<img src=…>``) as rich text."""
    return "<p style='white-space:pre-wrap'>" + html.escape(text).replace("\n", "<br>") + "</p>"

def panel(title: str | None = None) -> tuple[QFrame, QVBoxLayout, QLabel | None]:
    """Rounded dark panel with an optional title; returns (frame, layout, title label)."""
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    label = None
    if title is not None:
        label = QLabel(title)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)
    return frame, layout, label


class StatCard(QFrame):
    """'Label above big number' card from the reference's summary row."""

    def __init__(self, label: str = "", value: str = "–") -> None:
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 12)
        self.label = QLabel(label)
        self.label.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.label.setObjectName("cardLabel")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value = QLabel(value)
        self.value.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.value.setObjectName("cardValue")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label)
        layout.addWidget(self.value)

    def set(self, label: str, value: str) -> None:
        self.label.setText(label)
        self.value.setText(value)

    def set_count(self, label: str, value: int, fmt: Callable[[int], str] = str) -> None:
        """Show ``value`` counting up from 0."""
        self.label.setText(label)
        count_up(self, value, lambda v: self.value.setText(fmt(v)))


#: Width of the input in a :func:`setting_row` (px).
FIELD_PX = 150


def setting_row(text: str, field: QWidget) -> QWidget:
    """'label …… input' row; the label wraps in a narrow panel instead of widening the page."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(text)
    label.setWordWrap(True)
    label.setBuddy(field)
    if not isinstance(field, QAbstractButton):     # a switch keeps its own size
        field.setFixedWidth(FIELD_PX)
    layout.addWidget(label, 1)
    layout.addWidget(field, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return row


#: Views waiting to draw their chart; one is drawn per event-loop turn (see :func:`_queue_draw`).
_DRAW_QUEUE: list[ChartView] = []


def _queue_draw(view: ChartView) -> None:
    """Draw ``view``'s pending chart on a later turn: one chart per turn, with painting and input
    handled in between, so several large charts never add up to one long freeze."""
    if view not in _DRAW_QUEUE:
        _DRAW_QUEUE.append(view)
    if len(_DRAW_QUEUE) == 1:
        QTimer.singleShot(0, _draw_next)


def charts_pending() -> bool:
    """True while a visible chart still waits to be drawn."""
    return any(shiboken6.isValid(view) and view.isVisible() for view in _DRAW_QUEUE)


def _draw_next() -> None:
    while _DRAW_QUEUE:
        view = _DRAW_QUEUE.pop(0)
        if shiboken6.isValid(view) and view.isVisible():   # hidden again: drawn when shown
            view._draw_pending()
            break
    if _DRAW_QUEUE:
        QTimer.singleShot(0, _draw_next)


class ChartView(QWidget):
    """Hosts a matplotlib Figure (built by searchingtih.report.charts) or a placeholder text."""

    def __init__(self, placeholder: str = "") -> None:
        super().__init__()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._widget: QWidget | None = None
        self._pending: Callable[[], Figure] | None = None     # chart to draw once the view is shown
        self.set_placeholder(placeholder)

    def _replace(self, widget: QWidget) -> None:
        if self._widget is not None:
            self._layout.removeWidget(self._widget)
            self._widget.hide()            # deleteLater alone may leave it visible during modal dialogs
            self._widget.setParent(None)
            self._widget.deleteLater()
        self._widget = widget
        self._layout.addWidget(widget)

    def set_chart(self, build: Callable[[], Figure]) -> None:
        """Draw ``build()`` once the view is on screen, on a later event-loop turn.

        Charts on hidden tabs are not drawn until shown, and charts are drawn one per turn, so showing
        a large result never freezes the window. The previous content stays until then.
        """
        self._pending = build
        if self.isVisible():
            _queue_draw(self)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if self._wants_draw():
            _queue_draw(self)

    def _wants_draw(self) -> bool:
        return self._pending is not None

    def _draw_pending(self) -> None:
        build, self._pending = self._pending, None
        if build is not None:
            self.set_figure(build())

    def set_figure(self, figure: Figure) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: PLC0415 - loaded with the first chart
        from matplotlib.colors import to_hex  # noqa: PLC0415

        self._pending = None
        canvas = FigureCanvasQTAgg(figure)
        # Charts are pictures here; matplotlib's canvas would swallow the wheel and stop the page scrolling.
        canvas.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        # Behind the picture: at fractional screen scales a white line showed at the canvas edge otherwise.
        canvas.setPalette(QPalette(QColor(to_hex(figure.get_facecolor()))))
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # A figure canvas defaults to its figure size as minimum; let layouts shrink it instead of overflowing.
        canvas.setMinimumSize(160, 220)
        self._replace(canvas)

    def set_placeholder(self, text: str) -> None:
        self._pending = None
        label = QLabel(text)
        label.setObjectName("muted")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        label.setMinimumHeight(160)
        self._replace(label)


class DonutView(ChartView):
    """Chart of one donut per item whose columns follow the available width (rebuilt on resize).

    Its minimum height grows with the rows, so a parent must not fix its own minimum height.
    """

    def __init__(self, placeholder: str = "") -> None:
        super().__init__(placeholder)
        self._builder: Callable[[int], Figure] | None = None
        self._count = 0
        self._columns = 0

    def set_donuts(self, builder: Callable[[int], Figure], count: int) -> None:
        """``builder(columns)`` draws the figure; ``count`` donuts are laid out in rows as needed."""
        self._builder, self._count, self._columns = builder, max(1, count), 0
        if self.isVisible():
            _queue_draw(self)              # hidden: drawn when shown (showEvent)

    def _wants_draw(self) -> bool:
        return self._builder is not None and self._columns == 0

    def _draw_pending(self) -> None:
        self._relayout()

    def set_placeholder(self, text: str) -> None:
        self._builder = None
        self.setMinimumHeight(DONUT_ROW_PX + DONUT_LEGEND_PX)
        super().set_placeholder(text)

    def _relayout(self) -> None:
        if self._builder is None or self.width() < DONUT_MIN_PX // 2:
            return       # not laid out yet: the first real resize draws it
        columns = max(1, min(self._count, self.width() // DONUT_MIN_PX))
        if columns == self._columns:
            return
        self._columns = columns
        self.set_figure(self._builder(columns))
        rows = -(-self._count // columns)
        self.setMinimumHeight(rows * DONUT_ROW_PX + DONUT_LEGEND_PX)   # the page scrolls instead of clipping

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if self.isVisible():
            QTimer.singleShot(0, self, self._relayout)   # never swap the canvas inside its own resize


#: Distance kept to the edge when a line is scrolled into view (px).
REVEAL_MARGIN_PX = 40
_PLAIN = (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)
_SCROLL_KEYS = {
    Qt.Key.Key_PageDown: QAbstractSlider.SliderAction.SliderPageStepAdd,
    Qt.Key.Key_PageUp: QAbstractSlider.SliderAction.SliderPageStepSub,
    Qt.Key.Key_Space: QAbstractSlider.SliderAction.SliderPageStepAdd,
    Qt.Key.Key_Down: QAbstractSlider.SliderAction.SliderSingleStepAdd,
    Qt.Key.Key_Up: QAbstractSlider.SliderAction.SliderSingleStepSub,
    Qt.Key.Key_Home: QAbstractSlider.SliderAction.SliderToMinimum,
    Qt.Key.Key_End: QAbstractSlider.SliderAction.SliderToMaximum,
}


class FlowText(QTextBrowser):
    """Rich text as tall as its content: the page scrolls, never a second scroll bar inside it."""

    def __init__(self, minimum_px: int = 120) -> None:
        super().__init__()
        self._minimum_px = minimum_px
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.document().documentLayout().documentSizeChanged.connect(lambda _: self._fit())

    def _fit(self) -> None:
        """Follow the content while shown; on a hidden tab it must not stretch the visible one."""
        frame = self.height() - self.viewport().height()
        needed = math.ceil(self.document().size().height()) + max(0, frame)
        self.setMinimumHeight(max(self._minimum_px, needed) if self.isVisible() else 0)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._fit()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._fit()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.ignore()                            # the page's

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Scrolling keys move the page; everything else (copy, select, links) stays here."""
        action = _SCROLL_KEYS.get(Qt.Key(event.key())) if event.modifiers() in _PLAIN else None
        area = enclosing_scroll_area(self)
        if action is None or area is None:
            super().keyPressEvent(event)
        else:
            area.verticalScrollBar().triggerAction(action)

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802 - Qt API
        moved = super().focusNextPrevChild(forward)
        if moved and self.hasFocus():
            self._reveal(self.cursorRect().center().y())      # the link that has the focus now
        return moved

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().mouseMoveEvent(event)
        if event.buttons() & Qt.MouseButton.LeftButton and self.textCursor().hasSelection():
            self._reveal(int(event.position().y()))           # selecting beyond the visible part

    def _reveal(self, y: int) -> None:
        area = enclosing_scroll_area(self)
        if area is not None:
            spot = self.viewport().mapTo(area.widget(), QPoint(0, y))
            area.ensureVisible(area.horizontalScrollBar().value(), spot.y(), 0, REVEAL_MARGIN_PX)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API
        menu = self.createStandardContextMenu(event.pos())
        for action in menu.actions():
            if action.objectName() == "link-copy":            # links are internal commands, not addresses
                menu.removeAction(action)
        menu.exec(event.globalPos())
        menu.deleteLater()


class DataTable(QTableWidget):
    """Read-only, sortable table filled from header + row lists.

    With :meth:`set_context` it gets a right-click menu: copy the row, and for tables listing dataset
    files, copy the file path and show the file in its folder.
    """

    def __init__(self) -> None:
        super().__init__()
        self._t: Callable[..., str] | None = None
        self._root: Callable[[], Path | None] = lambda: None
        self._file_column: int | None = None
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        self.setTabKeyNavigation(False)       # Tab leaves the table; arrows move inside it
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.setWordWrap(False)

    def fill(self, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
        self.setSortingEnabled(False)
        self.clear()
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(list(headers))
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                if isinstance(value, QTableWidgetItem):     # prepared cell (e.g. carrying data)
                    self.setItem(r, c, value)
                    continue
                item = QTableWidgetItem()
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    item.setData(Qt.ItemDataRole.DisplayRole, value)   # numeric sort
                else:
                    item.setText("" if value is None else str(value))
                self.setItem(r, c, item)
        self.setSortingEnabled(True)
        self.resizeColumnsToContents()
        for column in range(self.columnCount() - 1):   # (the last one stretches) without the slack, cells that just fit end in '…'
            self.setColumnWidth(column, self.columnWidth(column) + CELL_SLACK_PX)

    def sorting(self) -> tuple[int, Qt.SortOrder]:
        """Column and direction the table is sorted by."""
        header = self.horizontalHeader()
        return header.sortIndicatorSection(), header.sortIndicatorOrder()

    def set_sorting(self, sorting: tuple[int, Qt.SortOrder]) -> None:
        self.sortByColumn(*sorting)

    def show_all_rows(self) -> None:
        """No inner scrolling: at least as tall as its rows (for short tables)."""
        rows = sum(self.rowHeight(r) for r in range(self.rowCount()))
        self.setMinimumHeight(self.horizontalHeader().sizeHint().height() + rows + 2 * self.frameWidth() + CELL_SLACK_PX)

    def set_context(self, t: Callable[..., str], root: Callable[[], Path | None] = lambda: None,
                    file_column: int | None = None) -> None:
        """Enable the right-click menu; ``root()`` is the dataset folder the ``file_column`` paths are relative to."""
        self._t, self._root, self._file_column = t, root, file_column

    def row_text(self, row: int) -> str:
        """The cells of ``row`` separated by tabs (pastes as columns in a spreadsheet)."""
        return "\t".join(self.item(row, c).text() if self.item(row, c) else "" for c in range(self.columnCount()))

    def file_of(self, row: int) -> Path | None:
        """The dataset file named in ``row`` (or its nearest existing folder), if inside the dataset."""
        root = self._root()
        if root is None or self._file_column is None or self._file_column >= self.columnCount():
            return None
        item = self.item(row, self._file_column)
        return dataset_file(root, item.text()) if item and item.text() else None

    def _menu(self, position) -> None:
        if self._t is None:
            return
        row = self.rowAt(position.y())
        if row < 0:
            return
        t = self._t
        menu = QMenu(self)
        rows = sorted({index.row() for index in self.selectedIndexes()} | {row})
        menu.addAction(t("gui.table.copy_row"), lambda: copy_text("\n".join(self.row_text(r) for r in rows)))
        path = self.file_of(row)
        if path is not None:
            menu.addAction(t("gui.table.copy_path"), lambda: copy_text(str(path)))
            menu.addAction(t("gui.table.reveal"), lambda: reveal(path))
        menu.exec(self.viewport().mapToGlobal(position))


def truncated_text(t: Callable[..., str], shown: int, total: int) -> str:
    """'First N of M rows shown' note for a table cut at its row limit ('' when nothing was cut)."""
    return t("gui.table.truncated", shown=shown, total=total) if total > shown else ""


class EmptyState(QFrame):
    """Panel shown on result pages while there is nothing to show, with the one action that helps:
    add a dataset, or analyse the selected one."""

    load_requested = Signal()
    start_requested = Signal()

    def __init__(self, t: Callable[..., str]) -> None:
        super().__init__()
        self.t = t
        self.setObjectName("emptyState")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        self.text = QLabel()
        self.text.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.text.setWordWrap(True)
        self.button = QPushButton()
        self.button.setObjectName("primary")
        self.button.clicked.connect(self._clicked)
        layout.addWidget(self.text, 1)
        layout.addWidget(self.button)
        self._action = ""

    def update_for(self, entry) -> None:
        """Show the message for the selected dataset entry (hidden when it has a result)."""
        if entry is not None and entry.result is not None:
            self.hide()
            return
        if entry is None:
            text, action = self.t("gui.empty.no_dataset"), "load"
        elif entry.status == "running":
            text, action = self.t("gui.empty.running", name=entry.name), ""
        elif entry.status == "stale":
            text, action = self.t("gui.empty.stale", name=entry.name), "start"
        else:
            text, action = self.t("gui.empty.not_analyzed", name=entry.name), "start"
        self._action = action
        self.text.setText(text)
        self.button.setText(self.t("gui.datasets.add") if action == "load" else self.t("gui.dashboard.start"))
        self.button.setVisible(bool(action))
        self.show()

    def _clicked(self) -> None:
        (self.load_requested if self._action == "load" else self.start_requested).emit()
