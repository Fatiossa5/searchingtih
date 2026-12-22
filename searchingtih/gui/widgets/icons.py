"""Line icons drawn on a 24 × 24 grid (no image files, colored by the caller's pen)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen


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


ICONS: dict[str, Callable[[QPainter], None]] = {
    "kmeans": _kmeans, "density": _density, "isolation_forest": _isolation_forest, "lof": _lof, "pca": _pca,
    "tsne": _tsne, "umap": _umap, "gmm": _gmm, "folder": _folder, "play": _play, "chart": _chart}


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
