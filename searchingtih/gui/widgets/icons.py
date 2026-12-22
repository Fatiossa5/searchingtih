"""Line icons drawn on a 24 × 24 grid (no image files, colored by the caller's pen)."""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def _dots(painter: QPainter, points: tuple[tuple[float, float], ...], radius: float = 1.6) -> None:
    painter.save()
    painter.setBrush(painter.pen().color())
    painter.setPen(Qt.PenStyle.NoPen)
    for x, y in points:
        painter.drawEllipse(QPointF(x, y), radius, radius)
    painter.restore()


def _lines(painter: QPainter, *points: tuple[float, float]) -> None:
    for (x1, y1), (x2, y2) in zip(points[::2], points[1::2]):
        painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))


def _curve(painter: QPainter, *points: tuple[float, float]) -> None:
    """One cubic Bézier piece per three points after the first."""
    path = QPainterPath(QPointF(*points[0]))
    for i in range(1, len(points), 3):
        path.cubicTo(*(QPointF(*p) for p in points[i:i + 3]))
    painter.drawPath(path)


def _kmeans(p: QPainter) -> None:
    for x, y, r in ((8, 8, 4.5), (17, 9, 3.2), (12, 17.5, 3.8)):
        p.drawEllipse(QPointF(x, y), r, r)
    _dots(p, ((8, 8), (17, 9), (12, 17.5)), 1.3)


def _density(p: QPainter) -> None:
    _dots(p, ((9, 10), (12, 8.5), (12.5, 12), (9.5, 13.5), (15, 10.5)))
    _curve(p, (4, 11), (4, 3), (20, 2), (19.5, 11), (19, 19), (4, 20), (4, 11))
    _dots(p, ((21, 20),), 1.2)


def _isolation_forest(p: QPainter) -> None:
    _lines(p, (12, 4), (6.5, 11), (12, 4), (17.5, 11), (6.5, 11), (4, 19), (6.5, 11), (10, 19), (17.5, 11), (17.5, 19))
    _dots(p, ((12, 4), (6.5, 11), (17.5, 11), (4, 19), (10, 19), (17.5, 19)))


def _lof(p: QPainter) -> None:
    _dots(p, ((6, 15), (9, 18), (10, 14), (6.5, 19.5), (12.5, 17)))
    p.drawEllipse(QPointF(18, 6), 3.4, 3.4)
    _dots(p, ((18, 6),), 1.3)


def _pca(p: QPainter) -> None:
    _lines(p, (4, 20), (20, 20), (4, 20), (4, 4), (6, 18), (18, 7), (18, 7), (14, 7), (18, 7), (17.5, 11))


def _tsne(p: QPainter) -> None:
    _dots(p, ((6, 7), (8.5, 5), (5, 10), (17, 6), (19, 9), (15.5, 9), (11, 17), (14, 18.5), (12.5, 20.5)))


def _umap(p: QPainter) -> None:
    _curve(p, (3.5, 15), (7, 5), (10, 20), (13, 11), (15, 5), (18, 6), (20.5, 12))
    _dots(p, ((3.5, 15), (13, 11), (20.5, 12)))


def _gmm(p: QPainter) -> None:
    _curve(p, (2.5, 19), (6, 19), (6, 6), (9, 6), (12, 6), (12, 19), (15.5, 19))
    _curve(p, (9, 19), (12.5, 19), (13, 11), (15.5, 11), (18, 11), (18, 19), (21.5, 19))


def _folder(p: QPainter) -> None:
    path = QPainterPath(QPointF(3, 7))
    for point in ((3, 19), (21, 19), (21, 8), (12, 8), (10, 5), (3, 5), (3, 7)):
        path.lineTo(*point)
    p.drawPath(path)


def _play(p: QPainter) -> None:
    path = QPainterPath(QPointF(8, 5))
    path.lineTo(19, 12)
    path.lineTo(8, 19)
    path.closeSubpath()
    p.drawPath(path)


def _chart(p: QPainter) -> None:
    _lines(p, (4, 20), (20, 20), (7, 20), (7, 12), (12, 20), (12, 5), (17, 20), (17, 9))


def _shape(p: QPainter, *points: tuple[float, float]) -> None:
    """Closed outline."""
    path = QPainterPath(QPointF(*points[0]))
    for point in points[1:]:
        path.lineTo(*point)
    path.closeSubpath()
    p.drawPath(path)


def _idea(p: QPainter) -> None:
    _curve(p, (9, 15.5), (9, 13), (6, 12.5), (6, 9), (6, 5.5), (8.7, 3), (12, 3),
           (15.3, 3), (18, 5.5), (18, 9), (18, 12.5), (15, 13), (15, 15.5))
    _lines(p, (9, 15.5), (15, 15.5), (9, 18.3), (15, 18.3), (10.3, 21), (13.7, 21))


def _bug(p: QPainter) -> None:
    _shape(p, (12, 3.5), (21.5, 20.5), (2.5, 20.5))
    _lines(p, (12, 9.5), (12, 14))
    _dots(p, ((12, 17.2),), 1.1)


def _like(p: QPainter) -> None:
    _shape(p, (3.5, 11), (7, 11), (7, 20), (3.5, 20))
    _curve(p, (7, 11), (8.5, 8.5), (10, 6), (11, 3), (13, 3), (13.5, 5), (13, 9), (15, 9), (17, 9), (18.5, 9),
           (20.5, 9), (20.7, 10), (20.4, 11.5), (20, 14), (19.7, 16), (19.2, 18), (18.8, 19.4), (18, 20), (17, 20),
           (14, 20), (10, 20), (7, 20))


def _question(p: QPainter) -> None:
    p.drawEllipse(QPointF(12, 12), 9, 9)
    _curve(p, (9.4, 9.6), (9.4, 6.2), (14.8, 6.4), (14.6, 9.8), (14.5, 11.8), (12, 11.8), (12, 13.8))
    _dots(p, ((12, 17),), 1.1)


def _clip(p: QPainter) -> None:
    _curve(p, (20.5, 11.5), (17.5, 14.5), (14.5, 17.5), (12, 20), (7.5, 24), (0.5, 17.5), (4.7, 12.6),
           (7.5, 9.6), (10.5, 6.6), (13.2, 3.9), (16.5, 1), (21.2, 5.6), (18.3, 9),
           (15.5, 12), (12.5, 15), (10, 17.4), (8.2, 18.8), (5.9, 16.6), (7.4, 14.8), (10, 12.2), (12.5, 9.7), (15, 7.2))


def _file(p: QPainter) -> None:
    _shape(p, (5, 3), (14, 3), (19, 8), (19, 21), (5, 21))
    _lines(p, (14, 3), (14, 8), (14, 8), (19, 8))


def _send(p: QPainter) -> None:
    _shape(p, (22, 2), (15, 22), (11, 13), (2, 9))
    _lines(p, (22, 2), (11, 13))


def _chat(p: QPainter) -> None:
    _shape(p, (3.5, 4.5), (20.5, 4.5), (20.5, 16.5), (11.5, 16.5), (7, 20.5), (7, 16.5), (3.5, 16.5))
    _lines(p, (8, 9), (16, 9), (8, 12.3), (13, 12.3))


def _gear(p: QPainter) -> None:
    p.drawEllipse(QPointF(12, 12), 3.1, 3.1)
    outline = []
    for tooth in range(8):
        for offset, radius in ((-15.0, 7.0), (-9.5, 9.6), (9.5, 9.6), (15.0, 7.0)):
            angle = math.radians(45 * tooth + offset)
            outline.append((12 + radius * math.cos(angle), 12 + radius * math.sin(angle)))
    _shape(p, *outline)


def _mail(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(3, 5, 18, 14), 2, 2)
    _lines(p, (3.6, 6), (12, 13), (12, 13), (20.4, 6))


def _lock(p: QPainter) -> None:
    p.drawRoundedRect(QRectF(5, 11, 14, 9), 2, 2)
    _curve(p, (8, 11), (8, 10), (8, 9), (8, 8), (8, 2.7), (16, 2.7), (16, 8), (16, 9), (16, 10), (16, 11))


def _person(p: QPainter) -> None:
    p.drawEllipse(QPointF(12, 8), 4, 4)
    _curve(p, (4, 21), (4.6, 10.5), (19.4, 10.5), (20, 21))


def _check(p: QPainter) -> None:
    _lines(p, (5, 12), (10, 17), (10, 17), (19, 7))


ICONS: dict[str, Callable[[QPainter], None]] = {
    "kmeans": _kmeans, "density": _density, "isolation_forest": _isolation_forest, "lof": _lof, "pca": _pca,
    "tsne": _tsne, "umap": _umap, "gmm": _gmm, "folder": _folder, "play": _play, "chart": _chart,
    "idea": _idea, "bug": _bug, "like": _like, "question": _question, "clip": _clip, "file": _file, "send": _send,
    "chat": _chat, "gear": _gear, "mail": _mail, "lock": _lock, "person": _person, "check": _check}


def draw_icon(painter: QPainter, name: str, box: QRectF, color: str, width: float = 1.8) -> None:
    """Draw icon ``name`` (a plain chart for unknown names, e.g. a new algorithm) into ``box``."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(box.topLeft())
    painter.scale(box.width() / 24, box.height() / 24)
    painter.setPen(QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    ICONS.get(name, _chart)(painter)
    painter.restore()


def icon(name: str, color: str, checked: str | None = None, size: int = 20, gap: int = 0) -> QIcon:
    """Icon ``name`` for a button, in ``color`` (and in ``checked`` while the button is checked); ``gap``: extra
    room before the button's text."""
    result = QIcon()
    for state, tint in ((QIcon.State.Off, color), (QIcon.State.On, checked or color)):
        pixmap = QPixmap((size + gap) * 3, size * 3)           # sharp on scaled screens
        pixmap.setDevicePixelRatio(3)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        draw_icon(painter, name, QRectF(0, 0, size, size), tint)
        painter.end()
        result.addPixmap(pixmap, QIcon.Mode.Normal, state)
    return result
