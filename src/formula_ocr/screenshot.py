"""支持多显示器与高 DPI 缩放的屏幕框选截图组件。"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QScreen,
)
from PySide6.QtWidgets import QWidget


class _ScreenOverlay(QWidget):
    """覆盖单个屏幕的冻结画布与框选交互层。"""

    captured = Signal(QPixmap)
    cancelled = Signal()

    def __init__(self, screen: QScreen, snapshot: QPixmap) -> None:
        super().__init__(None)
        self._screen = screen
        self._snapshot = snapshot
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self._dragging = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setGeometry(screen.geometry())

    def _selection_rect(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # 绘制冻结原屏
        painter.drawPixmap(self.rect(), self._snapshot)

        # 绘制半透明暗色遮罩
        mask_color = QColor(0, 0, 0, 105)
        sel = self._selection_rect()
        if sel.isNull() or sel.width() < 2 or sel.height() < 2:
            painter.fillRect(self.rect(), mask_color)
            self._draw_hint(painter)
            return

        # 在选区四周填充遮罩，选区内部保持原亮度
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, sel.top(), mask_color)
        painter.fillRect(0, sel.bottom() + 1, w, h - sel.bottom() - 1, mask_color)
        painter.fillRect(0, sel.top(), sel.left(), sel.height(), mask_color)
        painter.fillRect(
            sel.right() + 1,
            sel.top(),
            w - sel.right() - 1,
            sel.height(),
            mask_color,
        )

        # 选区高亮边框
        pen = QPen(QColor(56, 189, 248), 2)
        painter.setPen(pen)
        painter.drawRect(sel)

        # 实时像素尺寸标签
        dpr = self._snapshot.devicePixelRatio() or self.devicePixelRatioF() or 1.0
        phys_w = max(1, int(round(sel.width() * dpr)))
        phys_h = max(1, int(round(sel.height() * dpr)))
        label = f"{phys_w} × {phys_h} px"
        font = QFont("Segoe UI", 9)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label) + 12
        th = fm.height() + 6
        tx = sel.left()
        ty = sel.top() - th - 6
        if ty < 6:
            ty = sel.top() + 6
        if tx + tw > w - 6:
            tx = w - tw - 6
        painter.fillRect(tx, ty, tw, th, QColor(15, 23, 42, 220))
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(tx + 6, ty + fm.ascent() + 3, label)

    def _draw_hint(self, painter: QPainter) -> None:
        hint = "拖拽框选公式区域 · 右键或 Esc 取消"
        font = QFont("Microsoft YaHei UI", 10)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(hint) + 24
        th = fm.height() + 12
        tx = (self.width() - tw) // 2
        ty = 24
        painter.fillRect(tx, ty, tw, th, QColor(15, 23, 42, 215))
        painter.setPen(QColor(241, 245, 249))
        painter.drawText(tx + 12, ty + fm.ascent() + 6, hint)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if self._dragging:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        self._current = event.position().toPoint()
        sel = self._selection_rect()
        if sel.width() < 8 or sel.height() < 8:
            # 误触极小选区时允许重新框选
            self._origin = None
            self._current = None
            self.update()
            return

        # 按当前截图自身的物理像素比精确裁剪，避免高 DPI 偏移或发糊
        dpr = self._snapshot.devicePixelRatio() or self.devicePixelRatioF() or 1.0
        phys_rect = QRect(
            int(round(sel.x() * dpr)),
            int(round(sel.y() * dpr)),
            int(round(sel.width() * dpr)),
            int(round(sel.height() * dpr)),
        )
        # 边界保护
        max_rect = QRect(0, 0, self._snapshot.width(), self._snapshot.height())
        phys_rect = phys_rect.intersected(max_rect)
        if phys_rect.width() < 4 or phys_rect.height() < 4:
            self.cancelled.emit()
            return

        cropped = self._snapshot.copy(phys_rect)
        cropped.setDevicePixelRatio(1.0)
        self.captured.emit(cropped)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()


class MultiScreenCaptureController(QWidget):
    """协调所有显示器的全屏冻结截图。"""

    captured = Signal(QPixmap)
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._overlays: list[_ScreenOverlay] = []
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self) -> None:
        if self._active:
            return
        screens = QGuiApplication.screens()
        if not screens:
            self.cancelled.emit()
            return

        self._active = True
        self._overlays = []
        cursor_pos = QCursor.pos()
        focus_overlay: _ScreenOverlay | None = None

        for screen in screens:
            snap = screen.grabWindow(0)
            overlay = _ScreenOverlay(screen, snap)
            overlay.captured.connect(self._on_captured)
            overlay.cancelled.connect(self._on_cancelled)
            self._overlays.append(overlay)
            if screen.geometry().contains(cursor_pos):
                focus_overlay = overlay

        for overlay in self._overlays:
            overlay.show()
            overlay.raise_()

        target = focus_overlay or self._overlays[0]
        target.activateWindow()
        target.setFocus()

    def _close_all(self) -> None:
        self._active = False
        for overlay in self._overlays:
            overlay.hide()
            overlay.deleteLater()
        self._overlays.clear()

    def _on_captured(self, pixmap: QPixmap) -> None:
        self._close_all()
        self.captured.emit(pixmap)

    def _on_cancelled(self) -> None:
        self._close_all()
        self.cancelled.emit()
