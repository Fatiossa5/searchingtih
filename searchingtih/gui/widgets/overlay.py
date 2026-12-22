"""Analysis window (docs/ARAYUZ.md, ``.ov`` / ``.scan``): a scanned grid of label files, progress and stages."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from PySide6.QtCore import QEasingCurve, QElapsedTimer, QEvent, QObject, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsOpacityEffect, QPushButton, QWidget

from searchingtih.gui.theme import UiPalette
from searchingtih.gui.widgets.animation import reduced_motion

#: Card, scanned grid (columns × rows, height, gap and padding) and stage list (px).
CARD_W, CARD_PAD, CARD_RADIUS = 520, 26, 22
COLUMNS, ROWS, GRID_PX, GRID_GAP, GRID_PAD = 8, 4, 190, 4, 6
STAGE_PX, BAR_PX = 24, 6
#: Light band: width (px) and one pass (ms).
BAND_PX, SWEEP_MS = 60, 1600
#: A new cell lights up this often, stays this long (ms); share of "suspicious" ones.
HIT_MS, HIT_STAY_MS, SUSPICIOUS = 120, 900, 0.2
#: Check-mark drawing / fade durations and how long the "done" state stays visible (ms).
CHECK_MS = 650
FADE_MS = 300
DONE_HOLD_MS = 1300
#: Space between the "cancel" and "continue in background" buttons (px).
BUTTON_SPACING_PX = 12
#: Glide of the progress bar to a new value (ms).
PROGRESS_MS = 400


class AnalysisOverlay(QWidget):
    """Covers its parent: a dimmed backdrop and a card with the scanned grid, the progress and the stages
    (``show_running`` / ``set_progress``), then a drawn check mark (``show_done``) before fading out.

    The grid is a picture of work going on; its cells do not stand for particular files.
    """

    cancel_requested = Signal()
    background_requested = Signal()

    def __init__(self, parent: QWidget, palette: UiPalette, cancel_text: str,
                 percent: Callable[[int], str] = lambda value: f"{value}%", background_text: str = "",
                 stages: Sequence[tuple[str, str]] = ()) -> None:
        """``percent`` formats the progress (translated: '%42' in Turkish); ``stages``: ``(key, name)`` in order;
        ``background_text``: label of the button that hides the overlay while the analysis goes on
        (no button if empty)."""
        super().__init__(parent)
        self.palette = palette
        self._percent = percent
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)   # keys never reach the window behind
        self._mode = "hidden"
        self._fraction = 0.0
        self._sweep = 0.0
        self._stages = list(stages)
        self._stage = ""
        self._hits: dict[int, tuple[bool, float]] = {}      # cell → (suspicious, sweep-independent end time)
        self._random = random.Random(0)
        self._clock = QElapsedTimer()
        self._clock.start()
        self._next_hit = 0.0
        self._check = 0.0
        self._title = ""
        self._detail = ""
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.cancel_button = QPushButton(cancel_text, self)
        self.cancel_button.clicked.connect(self.cancel_requested)
        self.background_button = QPushButton(background_text, self)
        self.background_button.setObjectName("primary")
        self.background_button.clicked.connect(self.background_requested)
        self._has_background = bool(background_text)
        self.setAccessibleName(cancel_text)
        self._spin = QVariantAnimation(self)
        self._spin.setStartValue(0.0)
        self._spin.setEndValue(1.0)
        self._spin.setDuration(SWEEP_MS)
        self._spin.setLoopCount(-1)
        self._spin.valueChanged.connect(self._on_spin)
        self._progress = QVariantAnimation(self)
        self._progress.setDuration(PROGRESS_MS)
        self._progress.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._progress.valueChanged.connect(self._on_progress)
        self._check_anim = QVariantAnimation(self)
        self._check_anim.setStartValue(0.0)
        self._check_anim.setEndValue(1.0)
        self._check_anim.setDuration(CHECK_MS)
        self._check_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._check_anim.valueChanged.connect(self._on_check)
        self._fade = QGraphicsOpacityEffect(self)
        self._fade.setOpacity(1.0)
        self.setGraphicsEffect(self._fade)
        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(FADE_MS)
        self._fade_anim.valueChanged.connect(lambda v: self._fade.setOpacity(float(v)))
        self._fade_anim.finished.connect(self._after_fade)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._fade_out)
        parent.installEventFilter(self)
        self.hide()

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802 - Qt API
        """Tab goes back and forth between the two buttons, never to the window behind."""
        buttons = [b for b in (self.cancel_button, self.background_button) if b.isVisible()]
        if buttons:
            at = next((i for i, b in enumerate(buttons) if b.hasFocus()), -1 if forward else len(buttons))
            buttons[(at + (1 if forward else -1)) % len(buttons)].setFocus(Qt.FocusReason.TabFocusReason)
        return True

    # ------------------------------------------------------------------ state
    @property
    def mode(self) -> str:
        """``hidden``, ``running`` or ``done``."""
        return self._mode

    def show_running(self, title: str, fraction: float = 0.0) -> None:
        """Show the scan (called when an analysis starts, or after a rebuild while one runs)."""
        self._hide_timer.stop()
        self._fade_anim.stop()
        self._mode, self._title, self._detail, self._stage = "running", title, "", ""
        self._hits.clear()
        self._progress.stop()
        self._fraction = max(0.0, min(1.0, fraction))
        self.cancel_button.show()
        self.background_button.setVisible(self._has_background)
        if not reduced_motion():
            self._spin.start()
        self._appear()

    def resume_motion(self) -> None:
        """Go on scanning after animations were held back (:meth:`show_running` during a rebuild)."""
        if self._mode == "running" and not reduced_motion():
            self._spin.start()

    def set_progress(self, fraction: float, detail: str, stage: str = "") -> None:
        """Glide the progress bar to ``fraction`` (0–1) and show the current stage."""
        self._detail, self._stage = detail, stage or self._stage
        self.setAccessibleDescription(detail)
        self._progress.stop()
        if reduced_motion():
            self._fraction = max(self._fraction, min(1.0, fraction))
            self.update()
            return
        self._progress.setStartValue(self._fraction)
        self._progress.setEndValue(max(self._fraction, min(1.0, fraction)))
        self._progress.start()
        self.update()

    def show_done(self, title: str, detail: str) -> None:
        """Fill the bar, draw a check mark, then fade out."""
        self._spin.stop()
        self._progress.stop()
        self._mode, self._title, self._detail, self._fraction = "done", title, detail, 1.0
        self.cancel_button.hide()
        self.background_button.hide()
        self._appear()
        if reduced_motion():
            self._check = 1.0
        else:
            self._check_anim.start()
        self._hide_timer.start(CHECK_MS + DONE_HOLD_MS)

    def dismiss(self) -> None:
        """Hide at once (failure or cancel)."""
        for animation in (self._spin, self._progress, self._check_anim, self._fade_anim):
            animation.stop()
        self._hide_timer.stop()
        self._mode = "hidden"
        self.hide()

    def _appear(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        self.setAccessibleName(self._title)
        if not self.isVisible():
            self._fade.setOpacity(1.0 if reduced_motion() else 0.0)
            self.show()
        if reduced_motion():
            self._fade_anim.stop()
            self._fade.setOpacity(1.0)
        elif self._fade.opacity() < 1.0:     # hidden, or caught in the middle of a fade-out
            self._fade_anim.stop()
            self._fade_anim.setStartValue(self._fade.opacity())
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        self.raise_()
        self.setFocus()
        self._place_button()
        self.update()

    def _fade_out(self) -> None:
        if reduced_motion():
            self.dismiss()
            return
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._fade.opacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _after_fade(self) -> None:
        if self._mode == "done" and self._fade.opacity() <= 0.01:   # end of the fade-out, not the fade-in
            self.dismiss()

    # ------------------------------------------------------------------ animation slots
    def _on_spin(self, value: float) -> None:
        self._sweep = float(value)
        now = self._clock.elapsed()
        if now >= self._next_hit:
            self._next_hit = now + HIT_MS
            self._hits = {cell: hit for cell, hit in self._hits.items() if hit[1] > now}
            self._hits[self._random.randrange(COLUMNS * ROWS)] = (self._random.random() < SUSPICIOUS, now + HIT_STAY_MS)
        self.update(self._grid().toAlignedRect())             # not the whole window
        bar = self._bar()
        self.update(bar.adjusted(0, 0, 0, 12 + (len(self._stages) + 1) // 2 * STAGE_PX).toAlignedRect())

    def _on_progress(self, value: float) -> None:
        self._fraction = float(value)
        self.update(self._bar().adjusted(-4, -26, 4, 4).toAlignedRect())

    def _on_check(self, value: float) -> None:
        self._check = float(value)
        self.update(self._grid().toAlignedRect())

    # ------------------------------------------------------------------ geometry / painting
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
            self.setGeometry(obj.rect())
            self._place_button()
        return False

    def _card(self) -> QRectF:
        height = CARD_PAD * 2 + 30 + GRID_PX + 52 + (len(self._stages) + 1) // 2 * STAGE_PX + 58
        center = self.rect().center()
        return QRectF(center.x() - CARD_W / 2, center.y() - height / 2, CARD_W, height)

    def _grid(self) -> QRectF:
        card = self._card()
        return QRectF(card.left() + CARD_PAD, card.top() + CARD_PAD + 34, CARD_W - 2 * CARD_PAD, GRID_PX)

    def _bar(self) -> QRectF:
        grid = self._grid()
        return QRectF(grid.left(), grid.bottom() + 34, grid.width(), BAR_PX)

    def _place_button(self) -> None:
        """Center the visible buttons side by side at the bottom of the card."""
        buttons = [self.cancel_button] + ([self.background_button] if self._has_background else [])
        for button in buttons:
            button.adjustSize()
        total = sum(b.width() for b in buttons) + BUTTON_SPACING_PX * (len(buttons) - 1)
        card = self._card()
        x = card.center().x() - total / 2
        for button in buttons:
            button.move(int(x), int(card.bottom() - CARD_PAD - button.height() + 6))
            x += button.width() + BUTTON_SPACING_PX

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        palette = self.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(event.rect(), QColor(palette.backdrop))
        card, grid = self._card(), self._grid()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.panel))
        painter.drawRoundedRect(card, CARD_RADIUS, CARD_RADIUS)
        self._text(painter, QRectF(grid.left(), card.top() + CARD_PAD - 4, grid.width(), 26), self._title, 17, palette.text,
                   QFont.Weight.Bold)
        self._draw_grid(painter, grid)
        if self._mode == "done":
            self._draw_check(painter, grid)
        self._draw_progress(painter)
        self._draw_stages(painter)
        painter.end()

    def _draw_grid(self, painter: QPainter, grid: QRectF) -> None:
        palette = self.palette
        clip = QPainterPath()
        clip.addRoundedRect(grid, 14, 14)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(grid, QColor(palette.accent_bg))
        width = (grid.width() - 2 * GRID_PAD - (COLUMNS - 1) * GRID_GAP) / COLUMNS
        height = (grid.height() - 2 * GRID_PAD - (ROWS - 1) * GRID_GAP) / ROWS
        now = self._clock.elapsed()
        painter.setPen(Qt.PenStyle.NoPen)
        for cell in range(COLUMNS * ROWS):
            suspicious, until = self._hits.get(cell, (False, 0.0))
            lit = until > now or self._mode == "done"
            painter.setOpacity((1.0 if suspicious else 0.9) if lit else 0.55)
            painter.setBrush(QColor((palette.amber if suspicious and self._mode != "done" else palette.accent) if lit
                                    else palette.panel))
            painter.drawRoundedRect(QRectF(grid.left() + GRID_PAD + (cell % COLUMNS) * (width + GRID_GAP),
                                           grid.top() + GRID_PAD + (cell // COLUMNS) * (height + GRID_GAP), width, height), 6, 6)
        painter.setOpacity(1.0)
        if self._mode == "running" and not reduced_motion():
            left = grid.left() - BAND_PX + self._sweep * (grid.width() + BAND_PX)
            band = QLinearGradient(left, 0, left + BAND_PX, 0)
            clear, middle = QColor(palette.accent), QColor(palette.accent)
            clear.setAlpha(0)
            middle.setAlphaF(0.55)
            band.setColorAt(0, clear)
            band.setColorAt(0.5, middle)
            band.setColorAt(1, clear)
            painter.fillRect(QRectF(left, grid.top(), BAND_PX, grid.height()), band)
            painter.fillRect(QRectF(left + BAND_PX - 2, grid.top(), 2, grid.height()), QColor(palette.accent))
        painter.restore()

    def _draw_progress(self, painter: QPainter) -> None:
        palette, bar = self.palette, self._bar()
        line = QRectF(bar.left(), bar.top() - 24, bar.width(), 20)
        self._text(painter, line, self._percent(int(round(self._fraction * 100))), 13, palette.text, QFont.Weight.Bold,
                   Qt.AlignmentFlag.AlignRight)
        self._text(painter, line.adjusted(0, 0, -56, 0), self._detail, 13, palette.muted)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.track))
        painter.drawRoundedRect(bar, BAR_PX / 2, BAR_PX / 2)
        if self._fraction > 0:
            painter.setBrush(QColor(palette.accent))
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), max(BAR_PX, bar.width() * self._fraction), BAR_PX),
                                    BAR_PX / 2, BAR_PX / 2)

    def _draw_stages(self, painter: QPainter) -> None:
        """The stages in two columns: done (filled dot), running (ring) and still to come."""
        palette, bar = self.palette, self._bar()
        keys = [key for key, _ in self._stages]
        current = len(keys) if self._mode == "done" else keys.index(self._stage) if self._stage in keys else -1
        half = (len(keys) + 1) // 2
        for index, (_, name) in enumerate(self._stages):
            left = bar.left() + (index // half) * bar.width() / 2
            top = bar.bottom() + 12 + (index % half) * STAGE_PX
            dot = QRectF(left + 1, top + STAGE_PX / 2 - 5, 10, 10)
            painter.setPen(QPen(QColor(palette.accent if index <= current else palette.border), 2))
            painter.setBrush(QColor(palette.accent) if index < current else Qt.BrushStyle.NoBrush)
            if index == current:                             # an open ring that turns
                painter.drawArc(dot, round(-self._sweep * 2 * 360 * 16), 270 * 16)
            else:
                painter.drawEllipse(dot)
            self._text(painter, QRectF(left + 20, top, bar.width() / 2 - 26, STAGE_PX), name, 12,
                       palette.text if index <= current else palette.muted,
                       QFont.Weight.Bold if index == current else QFont.Weight.Normal)

    def _draw_check(self, painter: QPainter, grid: QRectF) -> None:
        if self._check <= 0:
            return
        c, r = grid.center(), 46.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.palette.panel))
        painter.drawEllipse(c, r + 8, r + 8)
        path = QPainterPath()
        path.moveTo(c.x() - r * 0.42, c.y() + r * 0.04)
        path.lineTo(c.x() - r * 0.1, c.y() + r * 0.36)
        path.lineTo(c.x() + r * 0.46, c.y() - r * 0.3)
        length = path.length()
        pen = QPen(QColor(self.palette.accent), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen.setDashPattern([max(0.01, self._check * length / 9), length])
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def _text(self, painter: QPainter, rect: QRectF, text: str, size: int, color: str,
              weight: QFont.Weight = QFont.Weight.Normal, align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft) -> None:
        font = QFont(self.font())
        font.setPixelSize(size)
        font.setWeight(weight)
        painter.setFont(font)
        painter.setPen(QColor(color))
        painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter,
                         painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, int(rect.width())))

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.key_pressed(event.key() == Qt.Key.Key_Escape)
        event.accept()   # never passed on to the window behind

    def key_pressed(self, escape: bool) -> None:
        """Esc cancels a running analysis; any key skips the rest of the "done" pause."""
        if escape and self._mode == "running":
            self.cancel_requested.emit()
        elif self._mode == "done":
            self._hide_timer.stop()
            self._fade_out()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.accept()   # the window behind stays untouched while the overlay is shown
        if self._mode == "done":
            self._hide_timer.stop()
            self._fade_out()     # a click skips the rest of the "done" pause
