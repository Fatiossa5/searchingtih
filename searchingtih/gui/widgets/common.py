"""Small reusable widgets: panels, stat cards, chart canvas, data tables."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QSizePolicy, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from searchingtih.gui.widgets.animation import count_up

CELL_SLACK_PX = 12   # extra column width: text drawn at fractional DPI (125 %) is a few px wider than measured
#: A donut chart gets at least this much width (px); narrower canvases wrap the donuts into rows.
DONUT_MIN_PX = 190
#: Height per row of donuts, plus room for the legend (px).
DONUT_ROW_PX = 250
DONUT_LEGEND_PX = 70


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
        self.label.setObjectName("cardLabel")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value = QLabel(value)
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


class ChartView(QWidget):
    """Hosts a matplotlib Figure (built by searchingtih.report.charts) or a placeholder text."""

    def __init__(self, placeholder: str = "") -> None:
        super().__init__()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._widget: QWidget | None = None
        self.set_placeholder(placeholder)

    def _replace(self, widget: QWidget) -> None:
        if self._widget is not None:
            self._layout.removeWidget(self._widget)
            self._widget.hide()            # deleteLater alone may leave it visible during modal dialogs
            self._widget.setParent(None)
            self._widget.deleteLater()
        self._widget = widget
        self._layout.addWidget(widget)

    def set_figure(self, figure: Figure) -> None:
        canvas = FigureCanvasQTAgg(figure)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # A figure canvas defaults to its figure size as minimum; let layouts shrink it instead of overflowing.
        canvas.setMinimumSize(160, 220)
        self._replace(canvas)

    def set_placeholder(self, text: str) -> None:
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
        QTimer.singleShot(0, self, self._relayout)   # never swap the canvas inside its own resize


class DataTable(QTableWidget):
    """Read-only, sortable table filled from header + row lists."""

    def __init__(self) -> None:
        super().__init__()
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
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
                item = QTableWidgetItem()
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    item.setData(Qt.ItemDataRole.DisplayRole, value)   # numeric sort
                else:
                    item.setText("" if value is None else str(value))
                self.setItem(r, c, item)
        self.setSortingEnabled(True)
        self.resizeColumnsToContents()
        for column in range(self.columnCount()):   # without the slack, cells that just fit end in '…'
            self.setColumnWidth(column, self.columnWidth(column) + CELL_SLACK_PX)
