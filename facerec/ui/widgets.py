"""Общие виджеты: показ кадра с рамками лиц (подписи рисуются через Qt — поддерживают кириллицу)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

COLORS = {
    "ok": QColor(46, 204, 113),        # распознан
    "unknown": QColor(231, 76, 60),    # неизвестный
    "neutral": QColor(149, 165, 166),  # служебная рамка / слишком маленькое лицо
}


@dataclass
class Overlay:
    box: tuple[int, int, int, int]
    text: str
    kind: str = "neutral"


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


class VideoWidget(QWidget):
    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self._image: QImage | None = None
        self._overlays: list[Overlay] = []
        self._placeholder = placeholder
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, image: QImage, overlays: list[Overlay]) -> None:
        self._image, self._overlays = image, overlays
        self.update()

    def clear(self, placeholder: str | None = None) -> None:
        self._image, self._overlays = None, []
        if placeholder is not None:
            self._placeholder = placeholder
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 28))
        if self._image is None:
            p.setPen(QColor(150, 150, 160))
            p.setFont(QFont(self.font().family(), 12))
            p.drawText(self.rect().adjusted(20, 20, -20, -20),
                       int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                       self._placeholder)
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        iw, ih = self._image.width(), self._image.height()
        s = min(self.width() / iw, self.height() / ih)
        dw, dh = iw * s, ih * s
        ox, oy = (self.width() - dw) / 2, (self.height() - dh) / 2
        p.drawImage(QRectF(ox, oy, dw, dh), self._image)

        font = QFont(self.font().family(), 11, QFont.Weight.DemiBold)
        p.setFont(font)
        fm = p.fontMetrics()
        for o in self._overlays:
            x, y, w, h = o.box
            color = COLORS.get(o.kind, COLORS["neutral"])
            rect = QRectF(ox + x * s, oy + y * s, w * s, h * s)
            p.setPen(QPen(color, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(rect)
            if o.text:
                tw, th = fm.horizontalAdvance(o.text) + 12, fm.height() + 6
                ty = rect.top() - th if rect.top() - th >= oy else rect.bottom()
                label = QRectF(rect.left(), ty, tw, th)
                p.fillRect(label, color)
                p.setPen(QColor(255, 255, 255))
                p.drawText(label, int(Qt.AlignmentFlag.AlignCenter), o.text)
