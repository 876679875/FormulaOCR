"""桌面客户端主窗口、托盘与设置弹窗。"""

from __future__ import annotations

import html
import io
import re
import threading
import time
import weakref
from pathlib import Path
from typing import Callable

from PIL import Image
from PySide6.QtCore import QBuffer, QEvent, QIODevice, QRect, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QStyle,
    QStyledItemDelegate,
    QSystemTrayIcon,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import __display_version__, __version__
from .hotkey import GlobalHotkeyManager, parse_hotkey
from .ocr_engine import FormulaOCREngine, RecognizeResult, StaleModelLoadError
from .online_ocr import (
    ONLINE_API_PRESETS,
    REASONING_EFFORT_OPTIONS,
    OnlineFormulaOCR,
    OnlineOCRError,
    detect_preset_id,
    fetch_available_models,
    get_preset_by_id,
    infer_default_model,
    test_online_connection,
    validate_online_base_url,
)
from .preview import LatexPreviewWidget
from .screenshot import MultiScreenCaptureController
from .storage import (
    AppConfig,
    CopyFormat,
    HistoryRecord,
    HistoryStore,
    OcrMode,
    format_latex,
    get_default_data_dir,
    get_resource_roots,
)
from .updater import (
    UpdateCheckResult,
    UpdateInfo,
    can_auto_install,
    check_for_updates,
    download_update_asset,
    is_trusted_release_url,
    launch_installer_after_exit,
)

# 所有工作线程在启动前登记，弹窗销毁不影响线程的生命周期。
_ACTIVE_WORKERS: set[QThread] = set()


def _start_worker(worker: QThread) -> None:
    ref = weakref.ref(worker)

    def _release() -> None:
        thread = ref()
        if thread is not None:
            thread.wait()
            _ACTIVE_WORKERS.discard(thread)

    _ACTIVE_WORKERS.add(worker)
    worker.finished.connect(_release, Qt.ConnectionType.QueuedConnection)
    try:
        worker.start()
    except Exception:
        _ACTIVE_WORKERS.discard(worker)
        raise


def cancel_and_wait_for_workers() -> None:
    workers = tuple(_ACTIVE_WORKERS)
    for worker in workers:
        worker.requestInterruption()
        cancel_fn = getattr(worker, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
    for worker in workers:
        worker.wait()
        _ACTIVE_WORKERS.discard(worker)


def create_app_icon() -> QIcon:
    """加载矢量几何 ∑ 图标，若文件缺失则用纯几何多边形绘制兜底。"""
    for root in get_resource_roots():
        for rel in ("assets/app_icon.png", "assets/app.ico"):
            icon_file = root / rel
            if icon_file.exists():
                icon = QIcon(str(icon_file))
                if not icon.isNull():
                    return icon

    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPolygonF

    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor("#2563eb"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(3, 3, size - 6, size - 6, 14, 14)

    s = float(size)
    poly = QPolygonF(
        [
            QPointF(0.76 * s, 0.21 * s),
            QPointF(0.24 * s, 0.21 * s),
            QPointF(0.24 * s, 0.30 * s),
            QPointF(0.49 * s, 0.50 * s),
            QPointF(0.24 * s, 0.70 * s),
            QPointF(0.24 * s, 0.79 * s),
            QPointF(0.76 * s, 0.79 * s),
            QPointF(0.76 * s, 0.65 * s),
            QPointF(0.66 * s, 0.65 * s),
            QPointF(0.66 * s, 0.69 * s),
            QPointF(0.40 * s, 0.69 * s),
            QPointF(0.62 * s, 0.50 * s),
            QPointF(0.40 * s, 0.31 * s),
            QPointF(0.66 * s, 0.31 * s),
            QPointF(0.66 * s, 0.35 * s),
            QPointF(0.76 * s, 0.35 * s),
        ]
    )
    painter.setBrush(QColor("#ffffff"))
    painter.drawPolygon(poly)
    painter.end()
    return QIcon(pixmap)


def qpixmap_to_pil(pixmap: QPixmap) -> tuple[Image.Image, bytes]:
    """将 QPixmap 无损转换为 PIL Image 与 PNG 字节流。"""
    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    qimg.save(buf, "PNG")
    png_bytes = bytes(buf.data())
    buf.close()
    pil_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    return pil_img, png_bytes


def pil_to_png_bytes(img: Image.Image) -> bytes:
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()


class _ModelLoadWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(self, engine: FormulaOCREngine) -> None:
        super().__init__()
        self._engine = engine

    def run(self) -> None:
        try:
            device = self._engine.load(progress_cb=self.progress.emit)
            self.finished_ok.emit(device, self._engine.fallback_reason)
        except StaleModelLoadError:
            return
        except Exception as exc:
            self.failed.emit(str(exc))


class _RecognizeWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(int, object, object, bytes, object, str)
    failed = Signal(int, str)

    def __init__(
        self,
        job_id: int,
        engine: FormulaOCREngine,
        image: Image.Image,
        png_bytes: bytes,
        display_pixmap: QPixmap,
        *,
        ocr_mode: OcrMode = "local",
        strip_bold: bool = True,
        online_client: OnlineFormulaOCR | None = None,
    ) -> None:
        super().__init__()
        self._job_id = job_id
        self._engine = engine
        self._image = image
        self._png_bytes = png_bytes
        self._display_pixmap = display_pixmap
        self._ocr_mode = ocr_mode
        self._strip_bold = strip_bold
        self._online_client = online_client

    def run(self) -> None:
        fallback_note = ""
        if self._ocr_mode == "online":
            if self._online_client is not None and self._online_client.is_configured:
                try:
                    res = self._online_client.recognize(
                        self._image,
                        progress_cb=self.progress.emit,
                        strip_bold=self._strip_bold,
                    )
                    self.finished_ok.emit(
                        self._job_id,
                        res,
                        self._image,
                        self._png_bytes,
                        self._display_pixmap,
                        "",
                    )
                    return
                except Exception as exc:
                    fallback_note = f"在线识别失败：{exc} 本次已自动回退本地离线模型完成识别。"
                    self.progress.emit("在线识别失败，正在自动切换到本地离线模型...")
            else:
                fallback_note = "尚未配置在线 API Key，本次已自动使用本地离线模型完成识别。"

        if self.isInterruptionRequested():
            return
        try:
            res = self._engine.recognize(
                self._image,
                progress_cb=self.progress.emit,
                strip_bold=self._strip_bold,
            )
            self.finished_ok.emit(
                self._job_id,
                res,
                self._image,
                self._png_bytes,
                self._display_pixmap,
                fallback_note,
            )
        except Exception as exc:
            self.failed.emit(self._job_id, str(exc))


class ImageDropLabel(QLabel):
    """支持自适应缩放显示与拖入图片的原图预览框。"""

    file_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_pixmap: QPixmap | None = None
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(130)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText("按全局快捷键截图、Ctrl+V 粘贴图片，或直接拖入公式图片")
        self.setWordWrap(True)
        self.setStyleSheet(
            """
            QLabel {
                background: #f8fafc;
                color: #64748b;
                border: 1px dashed #cbd5e1;
                border-radius: 8px;
                padding: 12px;
                font-size: 13px;
            }
            """
        )

    def set_source_pixmap(self, pixmap: QPixmap | None) -> None:
        self._source_pixmap = pixmap
        if pixmap is None or pixmap.isNull():
            self.setPixmap(QPixmap())
            self.setText("按全局快捷键截图、Ctrl+V 粘贴图片，或直接拖入公式图片")
            return
        self._refresh_scaled()

    def _refresh_scaled(self) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        target_size = QSize(max(40, self.width() - 24), max(40, self.height() - 24))
        scaled = self._source_pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._refresh_scaled()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # type: ignore[override]
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.file_dropped.emit(url.toLocalFile())
                event.acceptProposedAction()
                return


class _ProviderWorker(QThread):
    def __init__(self, base_url: str, api_key: str, provider_id: str, generation: int) -> None:
        super().__init__()
        self._base_url = base_url
        self._api_key = api_key
        self.provider_id = provider_id
        self.request_generation = generation


class _FetchModelsWorker(_ProviderWorker):
    finished_ok = Signal(list)
    failed = Signal(str)

    def run(self) -> None:
        try:
            models = fetch_available_models(self._base_url, self._api_key)
            self.finished_ok.emit(models)
        except Exception as exc:
            self.failed.emit(str(exc))


class _TestConnectionWorker(_ProviderWorker):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self, base_url: str, api_key: str, provider_id: str, generation: int, model: str, timeout: int
    ) -> None:
        super().__init__(base_url, api_key, provider_id, generation)
        self._model = model
        self._timeout = timeout

    def run(self) -> None:
        try:
            msg = test_online_connection(
                self._base_url,
                self._api_key,
                self._model,
                timeout=self._timeout,
            )
            self.finished_ok.emit(msg)
        except Exception as exc:
            self.failed.emit(str(exc))


class HistoryItemDelegate(QStyledItemDelegate):
    """自定义历史记录缩略图卡片渲染器：高度与缩略图随面板宽度同步等比缩放。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap_cache: dict[str, QPixmap] = {}

    def clear_cache(self) -> None:
        self._pixmap_cache.clear()

    def _get_pixmap(self, image_path: str) -> QPixmap | None:
        if not image_path:
            return None
        cached = self._pixmap_cache.get(image_path)
        if cached is not None:
            return cached if not cached.isNull() else None
        p = Path(image_path)
        pm = QPixmap(str(p)) if p.is_file() else QPixmap()
        if len(self._pixmap_cache) > 200:
            self._pixmap_cache.clear()
        self._pixmap_cache[image_path] = pm
        return pm if not pm.isNull() else None

    @staticmethod
    def _calc_thumb_height(item_width: int) -> int:
        # 随历史列表宽度动态放大缩略图高度（窄窗 50px，拉宽最高 112px）
        usable_w = max(160, item_width - 22)
        return max(50, min(112, int(usable_w * 0.25)))

    def sizeHint(self, option, index) -> QSize:  # type: ignore[override]
        view = option.widget
        if view is not None and hasattr(view, "viewport") and view.viewport() is not None:
            width = max(180, view.viewport().width() - 4)
        else:
            width = max(180, option.rect.width())
        thumb_h = self._calc_thumb_height(width)
        return QSize(width, thumb_h + 40)

    def paint(self, painter: QPainter, option, index) -> None:  # type: ignore[override]
        rec: HistoryRecord | None = index.data(Qt.ItemDataRole.UserRole)
        if rec is None:
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        card_rect = option.rect.adjusted(3, 3, -3, -3)
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        if is_selected:
            bg_color = QColor("#eff6ff")
            border_color = QColor("#2563eb")
            border_width = 1.5
        elif is_hovered:
            bg_color = QColor("#f8fafc")
            border_color = QColor("#93c5fd")
            border_width = 1.0
        else:
            bg_color = QColor("#ffffff")
            border_color = QColor("#e2e8f0")
            border_width = 1.0

        painter.setBrush(bg_color)
        painter.setPen(QPen(border_color, border_width))
        painter.drawRoundedRect(card_rect, 8, 8)

        # 上半区：白色公式原图缩略图框（高度随面板宽度自适应放大）
        thumb_h = max(44, card_rect.height() - 34)
        thumb_box = QRect(
            card_rect.left() + 8,
            card_rect.top() + 7,
            max(40, card_rect.width() - 16),
            thumb_h,
        )
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QPen(QColor("#f1f5f9"), 1.0))
        painter.drawRoundedRect(thumb_box, 5, 5)

        pm = self._get_pixmap(rec.image_path)
        if pm is not None and not pm.isNull():
            inner_rect = thumb_box.adjusted(4, 3, -4, -3)
            max_w = min(inner_rect.width(), max(1, pm.width() * 2))
            max_h = min(inner_rect.height(), max(1, pm.height() * 2))
            scaled = pm.scaled(
                QSize(max_w, max_h),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            dx = inner_rect.left() + (inner_rect.width() - scaled.width()) // 2
            dy = inner_rect.top() + (inner_rect.height() - scaled.height()) // 2
            painter.drawPixmap(dx, dy, scaled)
        else:
            # 截图文件缺失时按当前卡片宽度动态省略显示 LaTeX
            mono_font = QFont("Consolas", 9)
            painter.setFont(mono_font)
            painter.setPen(QColor("#475569"))
            fm = QFontMetrics(mono_font)
            single = rec.latex.replace("\n", " ")
            elided = fm.elidedText(single, Qt.TextElideMode.ElideRight, max(20, thumb_box.width() - 12))
            painter.drawText(
                thumb_box.adjusted(6, 0, -6, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                elided,
            )

        # 下半区：时间 + 模式徽章 + 耗时
        meta_rect = QRect(
            card_rect.left() + 8,
            card_rect.bottom() - 22,
            max(40, card_rect.width() - 16),
            18,
        )
        meta_font = QFont(option.font)
        meta_font.setPointSize(8)
        painter.setFont(meta_font)
        fm_meta = QFontMetrics(meta_font)

        is_online = rec.device.startswith("online:")
        badge_text = "在线" if is_online else "离线"
        ms_text = f"{rec.elapsed_ms}ms"
        ms_w = fm_meta.horizontalAdvance(ms_text)
        badge_w = fm_meta.horizontalAdvance(badge_text) + 12

        # 右侧耗时
        ms_rect = QRect(meta_rect.right() - ms_w, meta_rect.top(), ms_w, meta_rect.height())
        painter.setPen(QColor("#64748b"))
        painter.drawText(ms_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, ms_text)

        # 右侧模式徽章
        badge_rect = QRect(
            ms_rect.left() - badge_w - 6,
            meta_rect.top() + 1,
            badge_w,
            meta_rect.height() - 2,
        )
        painter.setBrush(QColor("#dbeafe" if is_online else "#f1f5f9"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(badge_rect, 4, 4)
        painter.setPen(QColor("#1d4ed8" if is_online else "#475569"))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        # 左侧时间
        time_max_w = max(20, badge_rect.left() - meta_rect.left() - 6)
        time_text = fm_meta.elidedText(rec.created_at[5:16], Qt.TextElideMode.ElideRight, time_max_w)
        painter.setPen(QColor("#64748b"))
        painter.drawText(
            QRect(meta_rect.left(), meta_rect.top(), time_max_w, meta_rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            time_text,
        )

        painter.restore()


class HistoryListWidget(QListWidget):
    """宽度变化时实时重新布局缩略图卡片，支持 Ctrl/Shift 多选与 Delete 快捷删除。"""

    delete_requested = Signal()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.scheduleDelayedItemsLayout()

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.selectedItems():
            self.delete_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _UpdateCheckWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, github_mirror: str = "") -> None:
        super().__init__()
        self._github_mirror = github_mirror
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res = check_for_updates(
                github_mirror=self._github_mirror,
                cancel_event=self._cancel_event,
            )
            if not self._cancel_event.is_set():
                self.finished_ok.emit(res)
        except Exception as exc:
            if not self._cancel_event.is_set():
                self.failed.emit(str(exc))


class _UpdateDownloadWorker(QThread):
    progress = Signal(object, object, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, info: UpdateInfo, github_mirror: str = "") -> None:
        super().__init__()
        self._info = info
        self._github_mirror = github_mirror
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            path = download_update_asset(
                self._info.selected_asset,
                version=self._info.version,
                github_mirror=self._github_mirror,
                progress_cb=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
                cancel_event=self._cancel_event,
            )
            if not self._cancel_event.is_set():
                self.finished_ok.emit(str(path))
        except Exception as exc:
            self.failed.emit(str(exc))


def _format_size(num_bytes: int, *, zero_as_unknown: bool = True) -> str:
    if num_bytes < 0 or (num_bytes == 0 and zero_as_unknown):
        return "未知大小"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*")


def _format_inline_markdown(text: str) -> str:
    """将单行文本安全转义后，把 `code` 与 **bold** 转为干净的 Qt 富文本标签。"""
    escaped = html.escape(text, quote=True)
    code_tokens: list[str] = []

    def _hold_code(match: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(
            "<span style='font-family:Consolas,\"Cascadia Mono\",monospace;"
            "background:#e2e8f0;color:#0f172a;font-size:12px;'>"
            f"&nbsp;{match.group(1)}&nbsp;</span>"
        )
        return f"\x00CODE{idx}\x00"

    held = _INLINE_CODE_RE.sub(_hold_code, escaped)
    held = _INLINE_BOLD_RE.sub(r"<b style='color:#0f172a;'>\1</b>", held)
    for idx, token_html in enumerate(code_tokens):
        held = held.replace(f"\x00CODE{idx}\x00", token_html)
    return held


def render_release_notes_html(raw_notes: str) -> str:
    """将 Markdown 风格的更新日志渲染为结构清晰、紧凑易读的只读富文本 HTML。"""
    text = (raw_notes or "").strip() or "常规功能优化与问题修复。"
    parts: list[str] = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        m_head = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m_head:
            parts.append(
                "<div style='font-size:13.5px;font-weight:600;color:#0f172a;"
                "margin:10px 0 4px 0;'>"
                f"{_format_inline_markdown(m_head.group(2).strip())}</div>"
            )
            continue

        m_bullet = re.match(r"^(\s*)[-*•]\s+(.+)$", raw_line)
        if m_bullet:
            indent = len(m_bullet.group(1).expandtabs(2))
            item_body = _format_inline_markdown(m_bullet.group(2).strip())
            if indent >= 2:
                parts.append(
                    "<div style='margin:2px 0 3px 16px;color:#475569;font-size:12.5px;'>"
                    "<span style='color:#94a3b8;'>▪</span>&nbsp;&nbsp;"
                    f"{item_body}</div>"
                )
            else:
                top_margin = "8px" if parts else "0px"
                parts.append(
                    f"<div style='margin:{top_margin} 0 3px 0;color:#1e293b;font-size:13px;'>"
                    "<span style='color:#2563eb;font-weight:700;'>●</span>&nbsp;&nbsp;"
                    f"{item_body}</div>"
                )
            continue

        parts.append(
            f"<div style='margin:4px 0;color:#334155;font-size:13px;'>{_format_inline_markdown(stripped)}</div>"
        )

    body = "".join(parts)
    return (
        "<html><body style='margin:0;padding:0;font-family:\"Microsoft YaHei UI\","
        "\"Segoe UI\",sans-serif;font-size:13px;line-height:1.48;color:#334155;'>"
        f"{body}</body></html>"
    )


class UpdateDialog(QDialog):
    """发现新版本弹窗：展示更新日志、下载安装包并拉起静默升级。"""

    skip_requested = Signal(str)
    install_ready = Signal()

    def __init__(
        self,
        info: UpdateInfo,
        github_mirror: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._info = info
        self._github_mirror = github_mirror
        self._dl_worker: _UpdateDownloadWorker | None = None
        self._cancelled = False
        self._speed_sample_time = 0.0
        self._speed_sample_bytes = 0
        self._speed_text = ""

        self.setWindowTitle(f"发现新版本 v{info.version}")
        self.setMinimumWidth(540)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        asset = info.selected_asset
        pkg_label = "轻量增量安装包" if asset.kind == "patch" else "完整安装包"
        title = QLabel(
            f"FormulaOCR 已有新版本：v{__version__}  →  v{info.version}",
            self,
        )
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setStyleSheet("font-size: 15px; font-weight: 600; color: #0f172a;")
        layout.addWidget(title)

        sub = QLabel(
            f"更新包：{asset.name}（{pkg_label}，{_format_size(asset.size)}）· 升级会自动保留本地配置与历史记录",
            self,
        )
        sub.setTextFormat(Qt.TextFormat.PlainText)
        sub.setStyleSheet("color: #475569; font-size: 12px;")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        self.notes_box = QTextBrowser(self)
        self.notes_box.setReadOnly(True)
        self.notes_box.setOpenLinks(False)
        self.notes_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.notes_box.setMinimumHeight(200)
        self.notes_box.document().setDocumentMargin(10)
        self.notes_box.setStyleSheet(
            "QTextBrowser {"
            "  background: #f8fafc;"
            "  border: 1px solid #e2e8f0;"
            "  border-radius: 8px;"
            "  color: #334155;"
            "}"
        )
        self.notes_box.setHtml(render_release_notes_html(info.notes))
        layout.addWidget(self.notes_box)

        self.status_label = QLabel("", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setStyleSheet("color: #2563eb; font-size: 12px;")
        self.status_label.setVisible(False)
        layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.skip_btn = QPushButton("跳过此版本", self)
        self.skip_btn.clicked.connect(self._on_skip)
        btn_row.addWidget(self.skip_btn)

        self.open_page_btn = QPushButton("打开 Release 页", self)
        self.open_page_btn.clicked.connect(self._on_open_release_page)
        btn_row.addWidget(self.open_page_btn)

        btn_row.addStretch(1)

        self.later_btn = QPushButton("稍后再说", self)
        self.later_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.later_btn)

        self.action_btn = QPushButton("立即下载并安装", self)
        self.action_btn.setObjectName("primaryBtn")
        self.action_btn.clicked.connect(self._on_primary_clicked)
        btn_row.addWidget(self.action_btn)

        layout.addLayout(btn_row)

    def _on_open_release_page(self) -> None:
        if is_trusted_release_url(self._info.release_url):
            QDesktopServices.openUrl(QUrl(self._info.release_url))

    def _cancel_active_download(self) -> None:
        self._cancelled = True
        worker = self._dl_worker
        if worker is not None:
            worker.cancel()
            try:
                worker.progress.disconnect()
                worker.finished_ok.disconnect()
                worker.failed.disconnect()
            except Exception:
                pass
            self._dl_worker = None

    def _on_skip(self) -> None:
        self.skip_requested.emit(self._info.version)
        self.reject()

    def _on_primary_clicked(self) -> None:
        if self._dl_worker is not None:
            # 即便线程已退出，成功信号仍可能在 GUI 事件队列里。
            self._cancelled = True
            self._dl_worker.cancel()
            self.action_btn.setEnabled(False)
            self.status_label.setText("正在取消下载...")
            if not self._dl_worker.isRunning():
                self._finish_cancellation()
            return

        self._cancelled = False
        self._speed_sample_time = time.monotonic()
        self._speed_sample_bytes = 0
        self._speed_text = ""
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.status_label.setVisible(True)
        self.status_label.setStyleSheet("color: #2563eb; font-size: 12px;")
        self.status_label.setText("正在准备下载安装包...")
        self.action_btn.setText("取消下载")
        self.skip_btn.setEnabled(False)
        self.later_btn.setEnabled(False)

        worker = _UpdateDownloadWorker(self._info, self._github_mirror)
        self._dl_worker = worker
        worker.progress.connect(self._download_progress)
        worker.finished_ok.connect(self._download_done)
        worker.failed.connect(self._download_failed)
        worker.finished.connect(self._finish_cancellation)
        _start_worker(worker)

    def _finish_cancellation(self) -> None:
        if self._cancelled and self._dl_worker is not None and not self._dl_worker.isRunning():
            self._dl_worker = None
            self._reset_after_error("已取消下载")

    def _download_progress(self, current: int, total: int, message: str) -> None:
        self._on_download_progress(self.sender(), current, total, message)

    def _download_done(self, path: str) -> None:
        self._on_download_done(self.sender(), path)

    def _download_failed(self, err: str) -> None:
        self._on_download_failed(self.sender(), err)

    def _on_download_progress(
        self,
        worker: _UpdateDownloadWorker,
        current: int,
        total: int,
        message: str,
    ) -> None:
        if self._cancelled or worker is not self._dl_worker:
            return
        now = time.monotonic()
        if current < self._speed_sample_bytes:
            self._speed_sample_time = now
            self._speed_sample_bytes = current
            self._speed_text = ""
        else:
            dt = now - self._speed_sample_time
            if dt >= 0.45:
                delta = current - self._speed_sample_bytes
                bps = delta / dt if dt > 0 else 0.0
                if bps >= 1024 * 1024:
                    self._speed_text = f" · {bps / (1024 * 1024):.1f} MB/s"
                elif bps > 0:
                    self._speed_text = f" · {bps / 1024:.0f} KB/s"
                self._speed_sample_time = now
                self._speed_sample_bytes = current

        speed_suffix = self._speed_text if current > 0 and (total <= 0 or current < total) else ""
        if total > 0:
            self.progress_bar.setRange(0, 100)
            pct = max(0, min(100, int(current * 100 / total)))
            self.progress_bar.setValue(pct)
            self.status_label.setText(
                f"{message} {_format_size(current, zero_as_unknown=False)} / {_format_size(total)} ({pct}%){speed_suffix}"
            )
        else:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(
                f"{message} 已下载 {_format_size(current, zero_as_unknown=False)}{speed_suffix}"
            )

    def _on_download_done(self, worker: _UpdateDownloadWorker, file_path_str: str) -> None:
        if (self._cancelled or worker is not self._dl_worker
                or worker._cancel_event.is_set() or not self.isVisible()):
            return
        self._dl_worker = None
        installer_path = Path(file_path_str)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_label.setStyleSheet("color: #15803d; font-size: 12px;")

        if can_auto_install():
            try:
                self.status_label.setText("校验通过，正在退出并启动静默安装...")
                launch_installer_after_exit(
                    installer_path,
                    expected_sha256=self._info.selected_asset.sha256,
                )
                self.accept()
                self.install_ready.emit()
                return
            except Exception as exc:
                self._reset_after_error(f"启动安装程序失败：{exc}")
                return

        # 源码开发模式不覆盖源码目录，改为提示所在目录
        self.status_label.setText(f"已下载并校验完成：{installer_path}")
        self.action_btn.setText("立即下载并安装")
        self.action_btn.setEnabled(True)
        self.skip_btn.setEnabled(True)
        self.later_btn.setEnabled(True)
        QMessageBox.information(
            self,
            "安装包已下载",
            f"当前为源码开发模式，已将安装包下载并校验至：\n{installer_path}\n\n可手动双击运行安装。",
        )

    def _on_download_failed(self, worker: _UpdateDownloadWorker, err: str) -> None:
        if self._cancelled or worker is not self._dl_worker:
            return
        self._dl_worker = None
        self._reset_after_error(err)

    def _reset_after_error(self, err: str) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")
        self.status_label.setText(f"更新未完成：{err}")
        self.action_btn.setText("重试下载")
        self.action_btn.setEnabled(True)
        self.skip_btn.setEnabled(True)
        self.later_btn.setEnabled(True)

    def reject(self) -> None:  # type: ignore[override]
        # 统一拦截 Esc、点「稍后再说」与窗口关闭，防止取消后仍触发自动安装
        self._cancel_active_download()
        super().reject()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._cancel_active_download()
        super().closeEvent(event)


class SettingsDialog(QDialog):
    """设置弹窗：全局快捷键、导出格式、在线高精度 API 预设与连通性测试。"""

    def __init__(
        self,
        config: AppConfig,
        parent: QWidget | None = None,
        *,
        focus_api_key: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"设置 · FormulaOCR v{__display_version__}")
        self.setMinimumWidth(560)
        self._config = config
        self._fetch_worker: _FetchModelsWorker | None = None
        self._test_worker: _TestConnectionWorker | None = None
        self._request_generation = 0
        self._updating_preset = False

        # 深拷贝各服务商独立配置，切换服务商时互不覆盖 API Key / 模型 / 思考强度
        self._profiles: dict[str, dict[str, str]] = {
            pid: dict(pdata) for pid, pdata in (config.online_profiles or {}).items()
        }
        initial_preset = (
            config.online_provider
            if get_preset_by_id(config.online_provider) is not None
            else detect_preset_id(config.online_base_url)
        )
        self._active_preset_id = initial_preset
        if initial_preset not in self._profiles or config.online_api_key:
            self._profiles[initial_preset] = {
                "base_url": config.online_base_url,
                "api_key": config.online_api_key,
                "model": config.online_model,
                "reasoning_effort": config.online_reasoning_effort,
            }

        form = QFormLayout(self)
        form.setSpacing(10)

        self.hotkey_edit = QLineEdit(config.hotkey, self)
        self.hotkey_edit.setPlaceholderText("例如：Ctrl+Alt+Q 或 Alt+F1")
        form.addRow("全局截图快捷键：", self.hotkey_edit)

        self.copy_combo = QComboBox(self)
        self.copy_combo.addItem("不自动复制", "none")
        self.copy_combo.addItem("自动复制纯 LaTeX", "raw")
        self.copy_combo.addItem("自动复制行内公式 $...$", "inline")
        self.copy_combo.addItem("自动复制行间公式 $$...$$", "block")
        self.copy_combo.addItem("自动复制 equation 环境", "equation")
        c_idx = self.copy_combo.findData(config.auto_copy_format)
        if c_idx >= 0:
            self.copy_combo.setCurrentIndex(c_idx)
        form.addRow("识别后自动复制：", self.copy_combo)

        self.strip_bold_check = QCheckBox("自动去除粗体标记（\\mathbf / \\bf）", self)
        self.strip_bold_check.setChecked(config.strip_bold)
        form.addRow("", self.strip_bold_check)

        self.tray_check = QCheckBox("关闭窗口时最小化到系统托盘", self)
        self.tray_check.setChecked(config.minimize_to_tray)
        form.addRow("", self.tray_check)

        online_sep = QLabel("在线高精度识别（各服务商独立保存 API Key 与模型，可选）", self)
        online_sep.setStyleSheet("font-weight: 600; color: #0f172a; padding-top: 6px;")
        form.addRow(online_sep)

        self.preset_combo = QComboBox(self)
        for preset in ONLINE_API_PRESETS:
            self.preset_combo.addItem(self._format_preset_label(preset.id), preset.id)
        p_idx = self.preset_combo.findData(initial_preset)
        if p_idx >= 0:
            self.preset_combo.setCurrentIndex(p_idx)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("API 服务商：", self.preset_combo)

        self.online_url_edit = QLineEdit(config.online_base_url, self)
        self.online_url_edit.setPlaceholderText(
            "例如：https://api.deepseek.com 或自定义兼容接口地址"
        )
        form.addRow("API Base URL：", self.online_url_edit)

        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        self.online_key_edit = QLineEdit(config.online_api_key, self)
        self.online_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.online_key_edit.setPlaceholderText("填写当前服务商独立的 API Key（留空则走本地离线）")
        self.online_key_edit.textEdited.connect(self._on_api_key_edited)
        key_row.addWidget(self.online_key_edit, 1)
        show_key_check = QCheckBox("显示", self)
        show_key_check.toggled.connect(
            lambda checked: self.online_key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        key_row.addWidget(show_key_check)
        form.addRow("API Key：", key_row)

        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        self.online_model_combo = QComboBox(self)
        self.online_model_combo.setEditable(True)
        self.online_model_combo.lineEdit().setPlaceholderText(
            "默认最新快速视觉模型，可下拉切换、手填或点「自动获取」"
        )
        model_row.addWidget(self.online_model_combo, 1)

        self.fetch_models_btn = QPushButton("自动获取", self)
        self.fetch_models_btn.clicked.connect(self._fetch_models)
        model_row.addWidget(self.fetch_models_btn)

        self.test_conn_btn = QPushButton("测试连接", self)
        self.test_conn_btn.clicked.connect(self._test_connection)
        model_row.addWidget(self.test_conn_btn)
        form.addRow("视觉模型名称：", model_row)

        self.reasoning_combo = QComboBox(self)
        for code, label in REASONING_EFFORT_OPTIONS:
            self.reasoning_combo.addItem(label, code)
        form.addRow("思考强度：", self.reasoning_combo)

        timeout_row = QHBoxLayout()
        timeout_row.setContentsMargins(0, 0, 0, 0)
        self.timeout_spin = QSpinBox(self)
        self.timeout_spin.setRange(5, 120)
        self.timeout_spin.setValue(max(5, min(120, int(config.online_timeout))))
        self.timeout_spin.setSuffix(" 秒")
        timeout_row.addWidget(self.timeout_spin)
        timeout_hint = QLabel("超时、欠费或接口报错时会自动回退本地离线模型", self)
        timeout_hint.setStyleSheet("color: #64748b; font-size: 12px;")
        timeout_row.addWidget(timeout_hint, 1)
        form.addRow("在线请求超时：", timeout_row)

        self.model_fetch_hint = QLabel(
            "按服务商独立保存 Key、模型与思考强度，切换互不覆盖；不支持思考参数的模型会自动兼容回退。",
            self,
        )
        self.model_fetch_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.model_fetch_hint.setStyleSheet("color: #64748b; font-size: 12px;")
        self.model_fetch_hint.setWordWrap(True)
        form.addRow("", self.model_fetch_hint)

        self._load_profile_into_fields(initial_preset)

        self.hf_edit = QLineEdit(config.hf_endpoint, self)
        self.hf_edit.setPlaceholderText("留空则使用官方 Hugging Face")
        form.addRow("模型下载镜像源：", self.hf_edit)

        self.model_dir_edit = QLineEdit(config.model_dir, self)
        self.model_dir_edit.setPlaceholderText("留空使用项目内置 models/mfr-1.5-onnx 目录")
        form.addRow("自定义模型目录：", self.model_dir_edit)

        update_sep = QLabel("在线更新（GitHub Releases）", self)
        update_sep.setStyleSheet("font-weight: 600; color: #1e293b; padding-top: 6px;")
        form.addRow(update_sep)

        self.auto_update_check = QCheckBox("启动时后台静默检查新版本", self)
        self.auto_update_check.setChecked(config.auto_check_update)
        form.addRow("", self.auto_update_check)

        self.github_mirror_edit = QLineEdit(config.github_mirror, self)
        self.github_mirror_edit.setPlaceholderText(
            "留空自动测速择优内置国内加速节点并回退直连（如 https://edgeone.gh-proxy.org/）"
        )
        form.addRow("更新下载镜像源：", self.github_mirror_edit)

        data_hint = QLabel(
            f"当前版本：v{__version__}  ·  本地数据目录：{get_default_data_dir()}",
            self,
        )
        data_hint.setTextFormat(Qt.TextFormat.PlainText)
        data_hint.setStyleSheet("color: #64748b; font-size: 12px;")
        data_hint.setWordWrap(True)
        form.addRow("", data_hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        if focus_api_key:
            QTimer.singleShot(0, self.online_key_edit.setFocus)

    def _format_preset_label(self, preset_id: str) -> str:
        preset = get_preset_by_id(preset_id)
        base_label = preset.label if preset is not None else preset_id
        prof = self._profiles.get(preset_id) or {}
        if (prof.get("api_key") or "").strip():
            return f"{base_label}  ✓ 已配 Key"
        return base_label

    def _refresh_preset_combo_labels(self) -> None:
        for i in range(self.preset_combo.count()):
            pid = str(self.preset_combo.itemData(i) or "")
            if pid:
                self.preset_combo.setItemText(i, self._format_preset_label(pid))

    def _save_current_fields_to_profile(self) -> None:
        pid = self._active_preset_id
        if not pid:
            return
        self._profiles[pid] = {
            "base_url": self.online_url_edit.text().strip(),
            "api_key": self.online_key_edit.text().strip(),
            "model": self.online_model_combo.currentText().strip(),
            "reasoning_effort": str(self.reasoning_combo.currentData() or "default"),
        }

    def _load_profile_into_fields(self, preset_id: str) -> None:
        preset = get_preset_by_id(preset_id)
        saved = self._profiles.get(preset_id) or {}

        base_url = saved.get("base_url") or (preset.base_url if preset is not None else "")
        api_key = saved.get("api_key") or ""
        model = saved.get("model") or (preset.default_model if preset is not None else "")
        effort = saved.get("reasoning_effort") or "default"

        self._updating_preset = True
        try:
            self.online_url_edit.setText(base_url)
            self.online_key_edit.setText(api_key)

            self.online_model_combo.clear()
            choices: list[str] = []
            if model:
                choices.append(model)
            if preset is not None:
                for rec in preset.recommended_models:
                    if rec not in choices:
                        choices.append(rec)
            if choices:
                self.online_model_combo.addItems(choices)
            self.online_model_combo.setCurrentText(model)

            r_idx = self.reasoning_combo.findData(effort)
            self.reasoning_combo.setCurrentIndex(r_idx if r_idx >= 0 else 0)
        finally:
            self._updating_preset = False

    def _on_api_key_edited(self, _text: str) -> None:
        if self._updating_preset:
            return
        self._save_current_fields_to_profile()
        self._refresh_preset_combo_labels()

    def _on_preset_changed(self) -> None:
        if self._updating_preset:
            return
        new_pid = str(self.preset_combo.currentData() or "")
        if not new_pid or new_pid == self._active_preset_id:
            return
        self._save_current_fields_to_profile()
        self._invalidate_requests()
        self.test_conn_btn.setEnabled(True)
        self.test_conn_btn.setText("测试连接")
        self.fetch_models_btn.setEnabled(True)
        self.fetch_models_btn.setText("自动获取")
        self.model_fetch_hint.clear()
        self._active_preset_id = new_pid
        self._load_profile_into_fields(new_pid)
        self._refresh_preset_combo_labels()

    def _invalidate_requests(self) -> None:
        self._request_generation += 1
        self._fetch_worker = None
        self._test_worker = None

    def _is_current_request(self, worker: _ProviderWorker | None) -> bool:
        return (
            worker is not None
            and self.sender() is worker
            and worker.request_generation == self._request_generation
            and worker.provider_id == self._active_preset_id
        )

    def _test_connection(self) -> None:
        base_url = self.online_url_edit.text().strip()
        api_key = self.online_key_edit.text().strip()
        model = self.online_model_combo.currentText().strip()
        if not base_url or not api_key:
            self.model_fetch_hint.setStyleSheet("color: #b91c1c; font-size: 12px;")
            self.model_fetch_hint.setText("请先填写 API Base URL 和 API Key，再测试连接。")
            return
        if self._test_worker is not None and self._test_worker.isRunning():
            return
        self.test_conn_btn.setEnabled(False)
        self.test_conn_btn.setText("测试中...")
        self.model_fetch_hint.setStyleSheet("color: #2563eb; font-size: 12px;")
        self.model_fetch_hint.setText("正在验证 API Key、余额与模型连通性...")
        self._test_worker = _TestConnectionWorker(
            base_url, api_key, self._active_preset_id, self._request_generation,
            model, timeout=min(self.timeout_spin.value(), 20),
        )
        self._test_worker.finished_ok.connect(self._on_test_conn_ok)
        self._test_worker.failed.connect(self._on_test_conn_failed)
        _start_worker(self._test_worker)

    def _on_test_conn_ok(self, msg: str) -> None:
        if not self._is_current_request(self._test_worker):
            return
        self.test_conn_btn.setEnabled(True)
        self.test_conn_btn.setText("测试连接")
        self.model_fetch_hint.setStyleSheet("color: #15803d; font-size: 12px;")
        self.model_fetch_hint.setText(msg)

    def _on_test_conn_failed(self, err: str) -> None:
        if not self._is_current_request(self._test_worker):
            return
        self.test_conn_btn.setEnabled(True)
        self.test_conn_btn.setText("测试连接")
        self.model_fetch_hint.setStyleSheet("color: #b91c1c; font-size: 12px;")
        self.model_fetch_hint.setText(f"测试失败：{err}")

    def _fetch_models(self) -> None:
        base_url = self.online_url_edit.text().strip()
        api_key = self.online_key_edit.text().strip()
        if not base_url or not api_key:
            self.model_fetch_hint.setStyleSheet("color: #b91c1c; font-size: 12px;")
            self.model_fetch_hint.setText("请先填写 API Base URL 和 API Key，再点击「自动获取」。")
            return
        if self._fetch_worker is not None and self._fetch_worker.isRunning():
            return
        self.fetch_models_btn.setEnabled(False)
        self.fetch_models_btn.setText("获取中...")
        self.model_fetch_hint.setStyleSheet("color: #2563eb; font-size: 12px;")
        self.model_fetch_hint.setText("正在向接口拉取可用模型列表...")
        self._fetch_worker = _FetchModelsWorker(
            base_url, api_key, self._active_preset_id, self._request_generation
        )
        self._fetch_worker.finished_ok.connect(self._on_models_fetched)
        self._fetch_worker.failed.connect(self._on_models_fetch_failed)
        _start_worker(self._fetch_worker)

    def _on_models_fetched(self, models: list[str]) -> None:
        if not self._is_current_request(self._fetch_worker):
            return
        self.fetch_models_btn.setEnabled(True)
        self.fetch_models_btn.setText("自动获取")
        self.online_model_combo.clear()
        self.online_model_combo.addItems(models)
        if models:
            self.online_model_combo.setCurrentIndex(0)
            self.model_fetch_hint.setStyleSheet("color: #15803d; font-size: 12px;")
            self.model_fetch_hint.setText(
                f"已获取 {len(models)} 个模型，已优先选中：{models[0]}（可下拉切换）"
            )

    def _on_models_fetch_failed(self, err: str) -> None:
        if not self._is_current_request(self._fetch_worker):
            return
        self.fetch_models_btn.setEnabled(True)
        self.fetch_models_btn.setText("自动获取")
        inferred = infer_default_model(self.online_url_edit.text().strip())
        if inferred and not self.online_model_combo.currentText().strip():
            self.online_model_combo.setCurrentText(inferred)
            self.model_fetch_hint.setStyleSheet("color: #b45309; font-size: 12px;")
            self.model_fetch_hint.setText(
                f"拉取模型列表失败（{err}），已按地址自动填入推荐视觉模型：{inferred}"
            )
        else:
            self.model_fetch_hint.setStyleSheet("color: #b91c1c; font-size: 12px;")
            self.model_fetch_hint.setText(f"拉取模型列表失败：{err}")

    def _validate_and_accept(self) -> None:
        hotkey = self.hotkey_edit.text().strip()
        try:
            parse_hotkey(hotkey)
        except ValueError as exc:
            QMessageBox.warning(self, "快捷键格式无效", str(exc))
            return
        base_url = self.online_url_edit.text().strip()
        api_key = self.online_key_edit.text().strip()
        if base_url or api_key:
            try:
                validate_online_base_url(base_url)
            except OnlineOCRError as exc:
                QMessageBox.warning(self, "在线接口地址无效", str(exc))
                self.online_url_edit.setFocus()
                return
        self.accept()

    def done(self, result: int) -> None:
        self._invalidate_requests()
        super().done(result)

    def build_config(self) -> AppConfig:
        self._save_current_fields_to_profile()
        active_pid = self._active_preset_id or detect_preset_id(self.online_url_edit.text().strip())
        base_url = self.online_url_edit.text().strip()
        api_key = self.online_key_edit.text().strip()
        model_text = self.online_model_combo.currentText().strip()
        if not model_text:
            model_text = infer_default_model(base_url)
        effort = str(self.reasoning_combo.currentData() or "default")
        self._profiles[active_pid] = {
            "base_url": base_url,
            "api_key": api_key,
            "model": model_text,
            "reasoning_effort": effort,
        }
        cleaned_profiles = {
            pid: dict(pdata)
            for pid, pdata in self._profiles.items()
            if pid == active_pid
            or (pdata.get("api_key") or "").strip()
            or (pdata.get("base_url") or "").strip()
            or (pdata.get("model") or "").strip()
        }
        return AppConfig(
            hotkey=self.hotkey_edit.text().strip(),
            device_mode="cpu",
            auto_copy_format=self.copy_combo.currentData(),
            minimize_to_tray=self.tray_check.isChecked(),
            hf_endpoint=self.hf_edit.text().strip(),
            model_dir=self.model_dir_edit.text().strip(),
            ocr_mode=self._config.ocr_mode,
            strip_bold=self.strip_bold_check.isChecked(),
            online_provider=active_pid,
            online_base_url=base_url,
            online_api_key=api_key,
            online_model=model_text,
            online_reasoning_effort=effort,  # type: ignore[arg-type]
            online_profiles=cleaned_profiles,
            online_timeout=self.timeout_spin.value(),
            auto_check_update=self.auto_update_check.isChecked(),
            github_mirror=self.github_mirror_edit.text().strip(),
            skipped_version=self._config.skipped_version,
        )


class MainWindow(QMainWindow):
    """FormulaOCR 主窗口。"""

    def __init__(
        self,
        app: QApplication,
        config: AppConfig | None = None,
        store: HistoryStore | None = None,
        engine: FormulaOCREngine | None = None,
        auto_preload: bool = True,
    ) -> None:
        super().__init__()
        self._app = app
        self._config = config or AppConfig.load()
        self._store = store or HistoryStore()
        self._engine = engine or FormulaOCREngine(
            device_mode="cpu",
            hf_endpoint=self._config.hf_endpoint,
            model_dir=self._config.model_dir,
        )
        self._current_record_id: int | None = None
        self._last_image: Image.Image | None = None
        self._last_png_bytes: bytes | None = None
        self._last_pixmap: QPixmap | None = None
        self._load_worker: _ModelLoadWorker | None = None
        self._reload_pending = False
        self._ocr_worker: _RecognizeWorker | None = None
        self._update_worker: _UpdateCheckWorker | None = None
        self._update_check_silent = True
        self._update_dialog_open = False
        self._ocr_job_seq = 0
        self._active_ocr_job_id = 0
        self._force_quit = False
        self._shutting_down = False
        self._before_quit_hook: Callable[[], None] | None = None
        self._was_visible_before_capture = True

        self._icon = create_app_icon()
        self.setWindowIcon(self._icon)
        self.setWindowTitle(f"FormulaOCR v{__display_version__} · 公式识别")
        self.resize(1160, 740)
        self.setMinimumSize(920, 600)

        self._capture_pending = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setSingleShot(True)
        self._capture_timer.setInterval(200)
        self._capture_timer.timeout.connect(self._begin_capture)
        self._capture_ctrl = MultiScreenCaptureController()
        self._capture_ctrl.captured.connect(self._on_screenshot_captured)
        self._capture_ctrl.cancelled.connect(self._on_screenshot_cancelled)

        self._hotkey_mgr = GlobalHotkeyManager(app, parent=self)
        self._hotkey_mgr.triggered.connect(self._on_global_hotkey)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._update_preview_now)

        self._build_ui()
        self._setup_tray()
        self._apply_hotkey(self._config.hotkey)
        self._reload_history()

        if auto_preload:
            QTimer.singleShot(250, self._preload_model)
            if self._config.auto_check_update:
                QTimer.singleShot(3500, lambda: self.check_updates(silent=True))

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QDialog {
                background: #f4f6fa;
                color: #0f172a;
            }
            QLabel, QCheckBox {
                color: #1e293b;
            }
            QFrame#card, QFrame#topCard {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
            }
            QFrame#alertBanner {
                background: #fffbeb;
                border: 1px solid #fcd34d;
                border-radius: 8px;
            }
            QSplitter::handle {
                background: transparent;
            }
            QSplitter::handle:horizontal {
                width: 8px;
            }
            QSplitter::handle:vertical {
                height: 8px;
            }
            QSplitter::handle:hover {
                background: #cbd5e1;
                border-radius: 3px;
            }
            QStatusBar {
                background: #ffffff;
                color: #475569;
                border-top: 1px solid #e2e8f0;
            }
            QMenu {
                background: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 14px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background: #eff6ff;
                color: #1d4ed8;
            }
            QPushButton {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 7px;
                padding: 5px 11px;
                color: #1e293b;
                font-size: 13px;
            }
            QPushButton:hover {
                background: #f8fafc;
                border-color: #94a3b8;
            }
            QPushButton:pressed {
                background: #f1f5f9;
            }
            QPushButton:disabled {
                color: #94a3b8;
                background: #f8fafc;
                border-color: #e2e8f0;
            }
            QPushButton#primaryBtn {
                background: #2563eb;
                color: #ffffff;
                border: 1px solid #1d4ed8;
                font-weight: 600;
                padding: 6px 14px;
            }
            QPushButton#primaryBtn:hover {
                background: #1d4ed8;
            }
            QPushButton#ghostBtn {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                color: #334155;
                padding: 4px 10px;
                font-size: 12px;
            }
            QPushButton#ghostBtn:hover {
                background: #eff6ff;
                border-color: #93c5fd;
                color: #1d4ed8;
            }
            QPushButton#bannerBtn {
                background: #ffffff;
                border: 1px solid #f59e0b;
                color: #92400e;
                padding: 3px 9px;
                font-size: 12px;
                border-radius: 6px;
            }
            QPushButton#bannerBtn:hover {
                background: #fef3c7;
            }
            QPlainTextEdit, QLineEdit, QSpinBox {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 7px;
                padding: 5px 8px;
                color: #0f172a;
            }
            QPlainTextEdit:focus, QLineEdit:focus, QSpinBox:focus {
                border-color: #2563eb;
            }
            QListWidget#historyList {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                outline: none;
                padding: 2px;
            }
            QComboBox {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 7px;
                padding: 5px 10px;
                color: #0f172a;
                font-size: 13px;
            }
            QComboBox:hover {
                border-color: #94a3b8;
            }
            QComboBox QAbstractItemView {
                background: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                selection-background-color: #eff6ff;
                selection-color: #1d4ed8;
            }
            """
        )

        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(10)

        # 顶部工具栏卡片（紧凑排版，窄窗不裁字）
        top_card = QFrame(self)
        top_card.setObjectName("topCard")
        top_bar = QHBoxLayout(top_card)
        top_bar.setContentsMargins(10, 8, 10, 8)
        top_bar.setSpacing(7)

        self.capture_btn = QPushButton(f"截图识别 ({self._config.hotkey})", self)
        self.capture_btn.setObjectName("primaryBtn")
        self.capture_btn.clicked.connect(self.start_screenshot)
        top_bar.addWidget(self.capture_btn)

        self.paste_btn = QPushButton("粘贴 (Ctrl+V)", self)
        self.paste_btn.clicked.connect(self.recognize_from_clipboard)
        top_bar.addWidget(self.paste_btn)

        self.open_btn = QPushButton("打开图片", self)
        self.open_btn.clicked.connect(self.open_image_file)
        top_bar.addWidget(self.open_btn)

        self.retry_btn = QPushButton("重新识别", self)
        self.retry_btn.setEnabled(False)
        self.retry_btn.setToolTip("使用当前模式与去粗体选项重新识别上方原图")
        self.retry_btn.clicked.connect(self.re_recognize_current)
        top_bar.addWidget(self.retry_btn)

        top_bar.addStretch(1)

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("本地离线", "local")
        self.mode_combo.addItem("在线高精度", "online")
        m_idx = self.mode_combo.findData(self._config.ocr_mode)
        if m_idx >= 0:
            self.mode_combo.setCurrentIndex(m_idx)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top_bar.addWidget(self.mode_combo)

        self.strip_bold_check = QCheckBox("去粗体", self)
        self.strip_bold_check.setChecked(self._config.strip_bold)
        self.strip_bold_check.setToolTip("自动移除 \\mathbf / \\bf 等粗体标记（识别矩阵或向量时可取消）")
        self.strip_bold_check.toggled.connect(self._on_strip_bold_changed)
        top_bar.addWidget(self.strip_bold_check)

        self.history_toggle_btn = QPushButton("隐藏历史", self)
        self.history_toggle_btn.clicked.connect(self._toggle_history_panel)
        top_bar.addWidget(self.history_toggle_btn)

        self.update_btn = QPushButton("更新", self)
        self.update_btn.setToolTip("检查 GitHub Releases 最新版本并支持一键下载安装")
        self.update_btn.clicked.connect(lambda: self.check_updates(silent=False))
        top_bar.addWidget(self.update_btn)

        self.settings_btn = QPushButton("设置", self)
        self.settings_btn.clicked.connect(lambda: self.open_settings(focus_api_key=False))
        top_bar.addWidget(self.settings_btn)

        root.addWidget(top_card)

        # 在线识别故障/回退非阻塞提示横幅（默认隐藏）
        self.alert_banner = QFrame(self)
        self.alert_banner.setObjectName("alertBanner")
        self.alert_banner.setVisible(False)
        ab_layout = QHBoxLayout(self.alert_banner)
        ab_layout.setContentsMargins(12, 7, 10, 7)
        ab_layout.setSpacing(8)
        self.alert_label = QLabel("", self)
        self.alert_label.setTextFormat(Qt.TextFormat.PlainText)
        self.alert_label.setWordWrap(True)
        self.alert_label.setStyleSheet("color: #92400e; font-size: 12.5px;")
        ab_layout.addWidget(self.alert_label, 1)

        alert_cfg_btn = QPushButton("检查 API 设置", self)
        alert_cfg_btn.setObjectName("bannerBtn")
        alert_cfg_btn.clicked.connect(lambda: self.open_settings(focus_api_key=True))
        ab_layout.addWidget(alert_cfg_btn)

        alert_local_btn = QPushButton("切回本地离线", self)
        alert_local_btn.setObjectName("bannerBtn")
        alert_local_btn.clicked.connect(self._switch_to_local_mode)
        ab_layout.addWidget(alert_local_btn)

        alert_close_btn = QPushButton("×", self)
        alert_close_btn.setFixedSize(24, 24)
        alert_close_btn.setStyleSheet(
            "QPushButton { border: none; background: transparent; color: #92400e; font-size: 15px; font-weight: 700; padding: 0; }"
            "QPushButton:hover { background: #fde68a; border-radius: 4px; }"
        )
        alert_close_btn.clicked.connect(lambda: self.alert_banner.setVisible(False))
        ab_layout.addWidget(alert_close_btn)
        root.addWidget(self.alert_banner)

        # 主分割区：左侧历史卡片 + 右侧主工作区
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(self.main_splitter, 1)

        # 左侧历史面板（宽度自由拖动，搜索框与缩略图卡片自动跟随宽度）
        self.history_panel = QFrame(self)
        self.history_panel.setObjectName("card")
        self.history_panel.setMinimumWidth(235)
        self.history_panel.setMaximumWidth(480)
        h_layout = QVBoxLayout(self.history_panel)
        h_layout.setContentsMargins(10, 10, 10, 10)
        h_layout.setSpacing(8)

        h_head = QHBoxLayout()
        h_title = QLabel("识别历史", self)
        h_title.setStyleSheet("font-weight: 600; color: #0f172a; font-size: 13.5px;")
        h_head.addWidget(h_title)
        self.history_count_label = QLabel("0", self)
        self.history_count_label.setTextFormat(Qt.TextFormat.PlainText)
        self.history_count_label.setStyleSheet(
            "background: #f1f5f9; color: #475569; border-radius: 9px; padding: 1px 7px; font-size: 11px;"
        )
        h_head.addWidget(self.history_count_label)
        h_head.addStretch(1)
        self.delete_selected_btn = QPushButton("删除选中", self)
        self.delete_selected_btn.setObjectName("ghostBtn")
        self.delete_selected_btn.setFixedHeight(25)
        self.delete_selected_btn.setVisible(False)
        self.delete_selected_btn.clicked.connect(
            lambda _checked=False: self._delete_selected_history(confirm=True)
        )
        h_head.addWidget(self.delete_selected_btn)

        clear_btn = QPushButton("清空", self)
        clear_btn.setObjectName("ghostBtn")
        clear_btn.setFixedHeight(25)
        clear_btn.clicked.connect(self._clear_history)
        h_head.addWidget(clear_btn)
        h_layout.addLayout(h_head)

        self.history_search = QLineEdit(self)
        self.history_search.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.history_search.setClearButtonEnabled(True)
        self.history_search.setPlaceholderText("搜索公式 LaTeX 关键词...")
        self.history_search.textChanged.connect(self._reload_history)
        h_layout.addWidget(self.history_search)

        self.history_list = HistoryListWidget(self)
        self.history_list.setObjectName("historyList")
        self.history_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.history_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_list.setUniformItemSizes(False)
        self.history_list.setMouseTracking(True)
        self.history_list.setSpacing(2)
        self._history_delegate = HistoryItemDelegate(self.history_list)
        self.history_list.setItemDelegate(self._history_delegate)
        self.history_list.itemClicked.connect(self._on_history_selected)
        self.history_list.itemSelectionChanged.connect(self._on_history_selection_changed)
        self.history_list.delete_requested.connect(self._delete_selected_history)
        self.history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self._show_history_menu)
        h_layout.addWidget(self.history_list, 1)

        self.main_splitter.addWidget(self.history_panel)

        # 右侧工作区：三段独立白底圆角卡片
        work_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.main_splitter.addWidget(work_splitter)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([275, 860])

        # 1. 原图卡片
        img_box = QFrame(self)
        img_box.setObjectName("card")
        img_layout = QVBoxLayout(img_box)
        img_layout.setContentsMargins(12, 10, 12, 10)
        img_layout.setSpacing(6)
        img_head = QHBoxLayout()
        lbl_img = QLabel("输入公式原图", self)
        lbl_img.setStyleSheet("font-weight: 600; color: #0f172a; font-size: 13.5px;")
        img_head.addWidget(lbl_img)
        img_head.addStretch(1)
        self.meta_label = QLabel("", self)
        self.meta_label.setTextFormat(Qt.TextFormat.PlainText)
        self.meta_label.setStyleSheet("color: #64748b; font-size: 12px;")
        img_head.addWidget(self.meta_label)
        img_layout.addLayout(img_head)

        self.image_view = ImageDropLabel(self)
        self.image_view.file_dropped.connect(self.recognize_file)
        img_layout.addWidget(self.image_view, 1)
        work_splitter.addWidget(img_box)

        # 2. 原生矢量渲染预览卡片
        preview_box = QFrame(self)
        preview_box.setObjectName("card")
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(12, 10, 12, 10)
        preview_layout.setSpacing(6)
        p_head = QHBoxLayout()
        lbl_prev = QLabel("实时公式渲染预览（离线矢量渲染）", self)
        lbl_prev.setStyleSheet("font-weight: 600; color: #0f172a; font-size: 13.5px;")
        p_head.addWidget(lbl_prev)
        p_head.addStretch(1)
        self.display_mode_check = QCheckBox("行间显示模式", self)
        self.display_mode_check.setChecked(True)
        self.display_mode_check.toggled.connect(self._update_preview_now)
        p_head.addWidget(self.display_mode_check)
        preview_layout.addLayout(p_head)

        preview_frame = QFrame(self)
        preview_frame.setStyleSheet(
            "QFrame { border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff; }"
        )
        pf_layout = QVBoxLayout(preview_frame)
        pf_layout.setContentsMargins(2, 2, 2, 2)
        self.preview_widget = LatexPreviewWidget(preview_frame)
        self.preview_widget.setMinimumHeight(90)
        pf_layout.addWidget(self.preview_widget)
        preview_layout.addWidget(preview_frame, 1)
        work_splitter.addWidget(preview_box)

        # 3. LaTeX 源码与导出卡片
        editor_box = QFrame(self)
        editor_box.setObjectName("card")
        editor_layout = QVBoxLayout(editor_box)
        editor_layout.setContentsMargins(12, 10, 12, 10)
        editor_layout.setSpacing(8)

        e_head = QHBoxLayout()
        lbl_edit = QLabel("LaTeX 代码（可直接修改纠错）", self)
        lbl_edit.setStyleSheet("font-weight: 600; color: #0f172a; font-size: 13.5px;")
        e_head.addWidget(lbl_edit)
        e_head.addStretch(1)
        self.save_edit_btn = QPushButton("保存修改到历史", self)
        self.save_edit_btn.setObjectName("ghostBtn")
        self.save_edit_btn.setFixedHeight(26)
        self.save_edit_btn.setEnabled(False)
        self.save_edit_btn.clicked.connect(self._save_current_edit)
        e_head.addWidget(self.save_edit_btn)
        editor_layout.addLayout(e_head)

        self.latex_edit = QPlainTextEdit(self)
        self.latex_edit.setFont(QFont("Consolas", 11))
        self.latex_edit.setPlaceholderText("识别后的 LaTeX 公式代码将显示在这里...")
        self.latex_edit.textChanged.connect(self._on_latex_text_changed)
        editor_layout.addWidget(self.latex_edit, 1)

        export_bar = QHBoxLayout()
        export_bar.setSpacing(6)
        for text, mode in (
            ("复制纯 LaTeX", "raw"),
            ("复制 $...$", "inline"),
            ("复制 $$...$$", "block"),
            ("复制 equation", "equation"),
        ):
            btn = QPushButton(text, self)
            btn.setObjectName("ghostBtn")
            btn.clicked.connect(lambda _checked=False, m=mode: self.copy_current_latex(m))
            export_bar.addWidget(btn)

        export_bar.addStretch(1)
        self.auto_copy_combo = QComboBox(self)
        self.auto_copy_combo.addItem("识别后：不自动复制", "none")
        self.auto_copy_combo.addItem("识别后：自动复制纯 LaTeX", "raw")
        self.auto_copy_combo.addItem("识别后：自动复制 $...$", "inline")
        self.auto_copy_combo.addItem("识别后：自动复制 $$...$$", "block")
        self.auto_copy_combo.addItem("识别后：自动复制 equation", "equation")
        ac_idx = self.auto_copy_combo.findData(self._config.auto_copy_format)
        if ac_idx >= 0:
            self.auto_copy_combo.setCurrentIndex(ac_idx)
        self.auto_copy_combo.currentIndexChanged.connect(self._on_auto_copy_changed)
        export_bar.addWidget(self.auto_copy_combo)
        editor_layout.addLayout(export_bar)

        work_splitter.addWidget(editor_box)
        work_splitter.setCollapsible(1, False)
        work_splitter.setSizes([190, 230, 220])

        # 状态栏
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.hw_badge = QLabel("本地离线 · CPU", self)
        self.hw_badge.setTextFormat(Qt.TextFormat.PlainText)
        self.hw_badge.setStyleSheet("color: #475569; padding-right: 8px;")
        self.status_bar.addPermanentWidget(self.hw_badge)
        self.status_bar.showMessage("就绪")

        # 窗口内快捷键 Ctrl+V 粘贴识别
        self.history_search.installEventFilter(self)
        self.latex_edit.installEventFilter(self)
        paste_sc = QShortcut(QKeySequence.StandardKey.Paste, self)
        paste_sc.activated.connect(self._handle_ctrl_v)

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(self._icon, self)
        self._tray.setToolTip(f"FormulaOCR v{__display_version__}（快捷键 {self._config.hotkey}）")

        menu = QMenu(self)
        self._tray_capture_action = QAction(f"截图识别 ({self._config.hotkey})", self)
        self._tray_capture_action.triggered.connect(self.start_screenshot)
        menu.addAction(self._tray_capture_action)

        act_show = QAction("打开主界面", self)
        act_show.triggered.connect(self.show_and_raise)
        menu.addAction(act_show)

        act_update = QAction("检查更新", self)
        act_update.triggered.connect(lambda: self.check_updates(silent=False))
        menu.addAction(act_update)

        menu.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.triggered.connect(self.quit_application)
        menu.addAction(act_quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_and_raise()

    def show_and_raise(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self.preview_widget.check_health_after_restore()

    @property
    def is_shutting_down(self) -> bool:
        return self._shutting_down

    def set_before_quit_hook(self, hook: Callable[[], None]) -> None:
        self._before_quit_hook = hook

    def quit_application(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._force_quit = True
        self._capture_pending = False
        self._capture_timer.stop()
        self._capture_ctrl._close_all()
        self._preview_timer.stop()
        self.preview_widget.cleanup()
        self._hotkey_mgr.cleanup()
        self._tray.hide()
        for dlg in self.findChildren(UpdateDialog):
            dlg._cancel_active_download()
        cancel_and_wait_for_workers()
        if self._before_quit_hook is not None:
            try:
                self._before_quit_hook()
            except Exception:
                pass
        self.close()
        self._app.quit()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if not self._force_quit and self._config.minimize_to_tray and self._tray.isVisible():
            event.ignore()
            self.hide()
            return
        if not self._shutting_down:
            # 未开启最小化到托盘时，关闭主窗口应完整退出应用而非残留托盘僵尸进程
            event.accept()
            self.quit_application()
            return
        self._hotkey_mgr.cleanup()
        super().closeEvent(event)

    def _apply_hotkey(self, shortcut: str) -> bool:
        ok, msg = self._hotkey_mgr.register(shortcut)
        self.status_bar.showMessage(msg, 4000 if ok else 6000)
        if ok:
            label = f"截图识别 ({shortcut})"
            self.capture_btn.setText(label)
            self._tray_capture_action.setText(label)
            self._tray.setToolTip(f"FormulaOCR v{__display_version__}（快捷键 {shortcut}）")
        return ok

    def _preload_model(self, *, reload: bool = False) -> None:
        if self._shutting_down:
            return
        if reload:
            self.hw_badge.setText("正在重新加载本地模型")
        if self._load_worker is not None:
            self._reload_pending |= reload
            return
        self._load_worker = _ModelLoadWorker(self._engine)
        self._load_worker.progress.connect(self._on_model_progress)
        self._load_worker.finished_ok.connect(self._on_model_loaded)
        self._load_worker.failed.connect(self._on_model_load_failed)
        self._load_worker.finished.connect(self._on_load_finished)
        _start_worker(self._load_worker)

    def _on_load_finished(self) -> None:
        self._load_worker = None
        if self._reload_pending:
            self._reload_pending = False
            self._preload_model()

    def _on_model_progress(self, message: str) -> None:
        if not self._shutting_down and not self._reload_pending:
            self.status_bar.showMessage(message)

    def _on_model_loaded(self, device: str, fallback_reason: str) -> None:
        if self._shutting_down or self._reload_pending or not self._engine.is_loaded:
            return
        self.hw_badge.setText("模型已就绪 · 本地离线")
        self.status_bar.showMessage("本地公式模型加载完成", 4000)

    def _on_model_load_failed(self, err: str) -> None:
        if self._shutting_down or self._reload_pending:
            return
        self.hw_badge.setText("模型未加载")
        self.status_bar.showMessage(f"模型加载失败：{err}", 8000)

    def _on_auto_copy_changed(self) -> None:
        fmt: CopyFormat = self.auto_copy_combo.currentData()
        self._config.auto_copy_format = fmt
        self._config.save()

    def _switch_to_local_mode(self) -> None:
        self.mode_combo.blockSignals(True)
        idx = self.mode_combo.findData("local")
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.mode_combo.blockSignals(False)
        self._config.ocr_mode = "local"
        self._config.save()
        self.alert_banner.setVisible(False)
        self.status_bar.showMessage("已切换回本地离线模式", 3000)

    def _show_online_alert(self, message: str) -> None:
        self.alert_label.setText(message)
        self.alert_banner.setVisible(True)

    def _on_mode_changed(self) -> None:
        mode: OcrMode = self.mode_combo.currentData()
        if mode == "online" and not self._config.online_api_key.strip():
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle("尚未配置在线高精度 API")
            box.setText("使用「在线高精度」模式需要先填写 API Key。")
            box.setInformativeText(
                "默认首选推荐 DeepSeek（deepseek-flash），也支持通义千问、智谱、OpenAI 或自定义兼容接口。\n\n是否现在打开「设置」进行配置？"
            )
            btn_cfg = box.addButton("去设置配置", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("暂用本地离线", QMessageBox.ButtonRole.RejectRole)
            box.exec()

            if box.clickedButton() == btn_cfg:
                self.open_settings(focus_api_key=True)
                if self._config.online_api_key.strip():
                    self._config.ocr_mode = "online"
                    self._config.save()
                    self.alert_banner.setVisible(False)
                    self.status_bar.showMessage(
                        f"已切换在线高精度模式（{self._config.online_model or '自动识别'}）",
                        4000,
                    )
                    return

            # 用户未填写 Key，自动恢复到本地离线，避免界面显示误导
            self._switch_to_local_mode()
            return

        self._config.ocr_mode = mode
        self._config.save()
        if mode == "online":
            self.alert_banner.setVisible(False)
            self.status_bar.showMessage(
                f"已切换在线高精度模式（{self._config.online_model or '自动识别'}）", 4000
            )
        else:
            self.alert_banner.setVisible(False)
            self.status_bar.showMessage("已切换本地离线模式", 3000)

    def _on_strip_bold_changed(self, checked: bool) -> None:
        self._config.strip_bold = bool(checked)
        self._config.save()
        self.status_bar.showMessage(
            "已开启自动去除粗体" if checked else "已关闭自动去除粗体（保留矩阵/向量粗体）",
            3000,
        )

    def re_recognize_current(self) -> None:
        if self._last_image is None or self._last_png_bytes is None or self._last_pixmap is None:
            self.status_bar.showMessage("当前没有可重新识别的图片", 2500)
            return
        self._start_recognize_pil(self._last_image, self._last_png_bytes, self._last_pixmap)

    def _toggle_history_panel(self) -> None:
        visible = not self.history_panel.isVisible()
        self.history_panel.setVisible(visible)
        self.history_toggle_btn.setText("隐藏历史" if visible else "显示历史")

    def _on_global_hotkey(self) -> None:
        self.start_screenshot()

    def start_screenshot(self) -> None:
        if self._shutting_down or self._capture_pending or self._capture_ctrl.is_active:
            return
        self._was_visible_before_capture = self.isVisible() and not self.isMinimized()
        if self._was_visible_before_capture:
            self.hide()
            self._capture_pending = True
            self._capture_timer.start()
        else:
            self._begin_capture()

    def _begin_capture(self) -> None:
        self._capture_pending = False
        if not self._shutting_down:
            self._capture_ctrl.start()

    def _on_screenshot_captured(self, pixmap: QPixmap) -> None:
        self.show_and_raise()
        self._start_recognize_pixmap(pixmap)

    def _on_screenshot_cancelled(self) -> None:
        if self._was_visible_before_capture:
            self.show_and_raise()
        self.status_bar.showMessage("已取消截图", 2000)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.KeyPress and event.matches(QKeySequence.StandardKey.Paste):
            mime = QApplication.clipboard().mimeData()
            if mime is not None and mime.hasImage():
                self.recognize_from_clipboard()
                return True
        return super().eventFilter(watched, event)

    def _handle_ctrl_v(self) -> None:
        # 焦点在文本输入框且剪贴板有图片时仍优先允许粘贴公式图，无图片时走正常文本粘贴
        clipboard = QApplication.clipboard()
        mime = clipboard.mimeData()
        if mime is not None and mime.hasImage():
            self.recognize_from_clipboard()
            return
        focus_widget = QApplication.focusWidget()
        if isinstance(focus_widget, (QPlainTextEdit, QLineEdit)):
            focus_widget.paste()
        else:
            self.recognize_from_clipboard()

    def recognize_from_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        pixmap = clipboard.pixmap()
        if not pixmap.isNull():
            self._start_recognize_pixmap(pixmap)
            return
        mime = clipboard.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    self.recognize_file(url.toLocalFile())
                    return
        self.status_bar.showMessage("剪贴板中没有图片", 3000)

    def open_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择公式图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*.*)",
        )
        if path:
            self.recognize_file(path)

    def recognize_file(self, file_path: str) -> None:
        path = Path(file_path)
        if not path.exists():
            self.status_bar.showMessage(f"文件不存在：{file_path}", 4000)
            return
        try:
            pil_img = Image.open(path).convert("RGBA")
            png_bytes = pil_to_png_bytes(pil_img)
        except Exception as exc:
            QMessageBox.warning(self, "无法读取图片", f"读取失败：{exc}")
            return

        pixmap = QPixmap()
        pixmap.loadFromData(png_bytes, "PNG")
        self._start_recognize_pil(pil_img, png_bytes, pixmap)

    def _start_recognize_pixmap(self, pixmap: QPixmap) -> None:
        pil_img, png_bytes = qpixmap_to_pil(pixmap)
        self._start_recognize_pil(pil_img, png_bytes, pixmap)

    def _start_recognize_pil(
        self,
        pil_img: Image.Image,
        png_bytes: bytes,
        display_pixmap: QPixmap,
    ) -> None:
        if self._shutting_down:
            return
        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            self.status_bar.showMessage("上一张公式仍在识别中，请稍候...", 3000)
            return

        self._ocr_job_seq += 1
        job_id = self._ocr_job_seq
        self._active_ocr_job_id = job_id

        self._last_image = pil_img
        self._last_png_bytes = png_bytes
        self._last_pixmap = display_pixmap
        self.image_view.set_source_pixmap(display_pixmap)
        self._current_record_id = None
        self.save_edit_btn.setEnabled(False)
        self._preview_timer.stop()
        self.history_list.clearSelection()

        # 立即清空旧的 LaTeX 源码与渲染预览，防止识别期间仍显示上一张公式导致误解或误复制
        self.latex_edit.blockSignals(True)
        self.latex_edit.clear()
        self.latex_edit.setPlaceholderText("正在识别新公式，请稍候...")
        self.latex_edit.blockSignals(False)
        if self._config.ocr_mode == "online" and self._config.online_api_key.strip():
            model_hint = self._config.online_model.strip() or "在线模型"
            self.preview_widget.show_loading(f"正在调用 {model_hint} 识别公式...")
        else:
            self.preview_widget.show_loading("正在本地离线识别公式...")

        self.meta_label.setText(f"{pil_img.width} × {pil_img.height} px · 识别中...")
        self.capture_btn.setEnabled(False)
        self.paste_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.retry_btn.setEnabled(False)

        try:
            online_client = OnlineFormulaOCR(
                base_url=self._config.online_base_url,
                api_key=self._config.online_api_key,
                model=self._config.online_model,
                timeout=self._config.online_timeout,
                reasoning_effort=self._config.online_reasoning_effort,
            )
            self._ocr_worker = _RecognizeWorker(
                job_id,
                self._engine,
                pil_img,
                png_bytes,
                display_pixmap,
                ocr_mode=self._config.ocr_mode,
                strip_bold=self._config.strip_bold,
                online_client=online_client,
            )
            self._ocr_worker.progress.connect(lambda m: self.status_bar.showMessage(m))
            self._ocr_worker.finished_ok.connect(self._on_recognize_done)
            self._ocr_worker.failed.connect(self._on_recognize_failed)
            _start_worker(self._ocr_worker)
        except Exception as exc:
            self._on_recognize_failed(job_id, str(exc))

    def _on_recognize_done(
        self,
        job_id: int,
        result: RecognizeResult,
        pil_img: Image.Image,
        png_bytes: bytes,
        display_pixmap: QPixmap,
        fallback_note: str,
    ) -> None:
        if self._shutting_down or job_id != self._active_ocr_job_id:
            return

        # 统一恢复本次任务的原图上下文，避免识别期间浏览历史造成图文错位
        self._last_image = pil_img
        self._last_png_bytes = png_bytes
        self._last_pixmap = display_pixmap
        self.image_view.set_source_pixmap(display_pixmap)

        self.capture_btn.setEnabled(True)
        self.paste_btn.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.retry_btn.setEnabled(True)
        if result.device.startswith("online:"):
            self.hw_badge.setText(f"在线高精度 · {result.device.split(':', 1)[1]}")
        elif self._engine.is_loaded and not self._reload_pending:
            self.hw_badge.setText("模型已就绪 · 本地离线")

        self.latex_edit.blockSignals(True)
        self.latex_edit.setPlaceholderText("识别后的 LaTeX 公式代码将显示在这里...")
        self.latex_edit.setPlainText(result.latex)
        self.latex_edit.blockSignals(False)
        self._update_preview_now()

        copied_suffix = ""
        if self._config.auto_copy_format != "none" and result.latex:
            formatted = format_latex(result.latex, self._config.auto_copy_format)
            QApplication.clipboard().setText(formatted)
            copied_suffix = "，已自动复制到剪贴板"

        history_err = ""
        try:
            record = self._store.add_record(
                latex=result.latex,
                image_png_bytes=png_bytes,
                device=result.device,
                elapsed_ms=result.elapsed_ms,
            )
            self._current_record_id = record.id
            self.save_edit_btn.setEnabled(False)
            self._reload_history(select_id=record.id)
        except Exception as exc:
            self._current_record_id = None
            self.save_edit_btn.setEnabled(False)
            history_err = f"（历史保存失败：{exc}）"

        inv_tip = " · 已自动反色" if result.inverted else ""
        tag = result.device if result.device.startswith("online:") else result.device.upper()
        self.meta_label.setText(f"{tag} · {result.elapsed_ms} ms{inv_tip}")

        if fallback_note:
            self._show_online_alert(fallback_note)
            self.status_bar.showMessage(f"{fallback_note}{copied_suffix}{history_err}", 7000)
        else:
            if result.device.startswith("online:"):
                self.alert_banner.setVisible(False)
            self.status_bar.showMessage(
                f"识别完成（{result.elapsed_ms} ms）{copied_suffix}{history_err}", 5000
            )

    def _on_recognize_failed(self, job_id: int, err: str) -> None:
        if self._shutting_down or job_id != self._active_ocr_job_id:
            return
        self.capture_btn.setEnabled(True)
        self.paste_btn.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.retry_btn.setEnabled(self._last_image is not None)
        self.meta_label.setText("识别失败")
        self.latex_edit.setPlaceholderText("识别后的 LaTeX 公式代码将显示在这里...")
        self.preview_widget.set_latex("", display_mode=self.display_mode_check.isChecked())
        self.status_bar.showMessage(f"识别失败：{err}", 8000)
        QMessageBox.critical(
            self,
            "识别失败",
            f"公式识别出错：\n{err}\n\n若首次下载模型超时，可在设置中检查镜像源或网络连接。",
        )

    def _on_latex_text_changed(self) -> None:
        if self._current_record_id is not None:
            self.save_edit_btn.setEnabled(True)
        self._preview_timer.start()

    def _update_preview_now(self) -> None:
        self.preview_widget.set_latex(
            self.latex_edit.toPlainText().strip(),
            display_mode=self.display_mode_check.isChecked(),
        )

    def _save_current_edit(self) -> None:
        if self._current_record_id is None:
            return
        new_tex = self.latex_edit.toPlainText().strip()
        self._store.update_latex(self._current_record_id, new_tex)
        self.save_edit_btn.setEnabled(False)
        self._reload_history(select_id=self._current_record_id)
        self.status_bar.showMessage("已更新历史记录中的 LaTeX", 3000)

    def copy_current_latex(self, mode: CopyFormat) -> None:
        raw = self.latex_edit.toPlainText().strip()
        if not raw:
            self.status_bar.showMessage("当前没有可复制的 LaTeX 内容", 2500)
            return
        text = format_latex(raw, mode)
        QApplication.clipboard().setText(text)
        labels = {
            "raw": "纯 LaTeX",
            "inline": "行内公式 $...$",
            "block": "行间公式 $$...$$",
            "equation": "equation 环境",
        }
        self.status_bar.showMessage(f"已复制 {labels.get(mode, mode)}", 3000)

    def _reload_history(self, select_id: int | None = None) -> None:
        keyword = self.history_search.text() if hasattr(self, "history_search") else ""
        records = self._store.list_records(limit=120, keyword=keyword)
        self.history_list.clear()
        for rec in records:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, rec)
            item.setToolTip(f"{rec.created_at} · {rec.device} ({rec.elapsed_ms}ms)\n{rec.latex}")
            self.history_list.addItem(item)
            if select_id is not None and rec.id == select_id:
                self.history_list.setCurrentItem(item)
        self._on_history_selection_changed()

    def _get_selected_history_records(self) -> list[HistoryRecord]:
        """按列表显示顺序返回当前选中的所有历史记录。"""
        selected_rows = sorted(
            (self.history_list.row(it), it) for it in self.history_list.selectedItems()
        )
        records: list[HistoryRecord] = []
        for _row, it in selected_rows:
            rec = it.data(Qt.ItemDataRole.UserRole)
            if isinstance(rec, HistoryRecord):
                records.append(rec)
        return records

    def _on_history_selection_changed(self) -> None:
        total = self.history_list.count()
        sel_count = len(self.history_list.selectedItems())
        if hasattr(self, "history_count_label"):
            if sel_count >= 2:
                self.history_count_label.setText(f"已选 {sel_count} / {total}")
            else:
                self.history_count_label.setText(str(total))
        if hasattr(self, "delete_selected_btn"):
            self.delete_selected_btn.setVisible(sel_count >= 2)
            if sel_count >= 2:
                self.delete_selected_btn.setText(f"删除({sel_count})")

    def _delete_selected_history(self, *, confirm: bool = True) -> None:
        ids = tuple(r.id for r in self._get_selected_history_records())
        self._delete_history_ids(ids, confirm=confirm)

    def _delete_history_ids(self, del_ids: tuple[int, ...], *, confirm: bool) -> None:
        if not del_ids:
            return
        if confirm and len(del_ids) >= 2:
            reply = QMessageBox.question(
                self,
                "批量删除历史记录",
                f"确定要删除选中的 {len(del_ids)} 条识别历史及缓存截图吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._store.delete_records(list(del_ids))
        if self._current_record_id in del_ids:
            self._current_record_id = None
            self.save_edit_btn.setEnabled(False)
        self._reload_history()
        self.status_bar.showMessage(f"已删除 {len(del_ids)} 条历史记录", 3000)

    def _copy_history_records(self, records: list[HistoryRecord], mode: CopyFormat) -> None:
        if not records:
            return
        sep = "\n\n" if mode in ("block", "equation") else "\n"
        formatted = sep.join(format_latex(r.latex, mode) for r in records if r.latex.strip())
        if not formatted:
            return
        QApplication.clipboard().setText(formatted)
        if len(records) == 1:
            self.status_bar.showMessage("已复制该条公式到剪贴板", 2500)
        else:
            self.status_bar.showMessage(f"已批量复制 {len(records)} 条公式到剪贴板", 3000)

    def _on_history_selected(self, item: QListWidgetItem) -> None:
        rec: HistoryRecord = item.data(Qt.ItemDataRole.UserRole)
        self._current_record_id = rec.id
        self.latex_edit.blockSignals(True)
        self.latex_edit.setPlainText(rec.latex)
        self.latex_edit.blockSignals(False)
        self.save_edit_btn.setEnabled(False)
        self._update_preview_now()
        self.meta_label.setText(f"{rec.device.upper()} · {rec.elapsed_ms} ms · {rec.created_at}")

        img_path = Path(rec.image_path)
        if rec.image_path and img_path.is_file():
            pm = QPixmap(str(img_path))
            self.image_view.set_source_pixmap(pm)
            try:
                raw_bytes = img_path.read_bytes()
                self._last_image = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
                self._last_png_bytes = raw_bytes
                self._last_pixmap = pm
                self.retry_btn.setEnabled(True)
            except Exception:
                self._last_image = None
                self.retry_btn.setEnabled(False)
        else:
            self.image_view.set_source_pixmap(None)
            self._last_image = None
            self.retry_btn.setEnabled(False)

    def _show_history_menu(self, pos) -> None:
        item = self.history_list.itemAt(pos)
        if item is None:
            return
        # 若右键点击的项不在当前多选集合内，则切为仅选中该项；否则保留多选集合
        if not item.isSelected():
            self.history_list.clearSelection()
            item.setSelected(True)
            self.history_list.setCurrentItem(item)

        records = self._get_selected_history_records()
        if not records:
            return

        ids = tuple(r.id for r in records)
        multi = len(ids) > 1
        suffix = f"（{len(records)} 条）" if multi else ""
        prefix = "批量复制" if multi else "复制"

        menu = QMenu(self)
        act_copy = menu.addAction(f"{prefix}纯 LaTeX{suffix}")
        act_copy_inline = menu.addAction(f"{prefix} $...${suffix}")
        act_copy_block = menu.addAction(f"{prefix} $$...$${suffix}")
        act_copy_eq = menu.addAction(f"{prefix} equation{suffix}")
        menu.addSeparator()
        act_select_all = menu.addAction("全选历史记录")
        act_del = menu.addAction(f"删除选中的 {len(records)} 条记录" if multi else "删除此条记录")

        chosen = menu.exec(self.history_list.mapToGlobal(pos))
        if chosen == act_copy:
            self._copy_history_records(records, "raw")
        elif chosen == act_copy_inline:
            self._copy_history_records(records, "inline")
        elif chosen == act_copy_block:
            self._copy_history_records(records, "block")
        elif chosen == act_copy_eq:
            self._copy_history_records(records, "equation")
        elif chosen == act_select_all:
            self.history_list.selectAll()
        elif chosen == act_del:
            self._delete_history_ids(ids, confirm=multi)

    def _clear_history(self) -> None:
        reply = QMessageBox.question(
            self,
            "清空历史记录",
            "确定要删除全部本地识别历史和缓存截图吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._store.clear()
            self._history_delegate.clear_cache()
            self._current_record_id = None
            self._reload_history()
            self.status_bar.showMessage("已清空历史记录", 3000)

    def open_settings(self, focus_api_key: bool = False) -> None:
        dlg = SettingsDialog(self._config, self, focus_api_key=focus_api_key)
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted or self._shutting_down:
                return
            new_cfg = dlg.build_config()
        finally:
            dlg.deleteLater()

        if new_cfg.online_base_url.strip() or new_cfg.online_api_key.strip():
            try:
                validate_online_base_url(new_cfg.online_base_url)
            except OnlineOCRError as exc:
                QMessageBox.warning(self, "在线接口地址无效", str(exc))
                return
        if new_cfg.hotkey != self._config.hotkey and not self._apply_hotkey(new_cfg.hotkey):
            QMessageBox.warning(self, "快捷键注册失败", "新快捷键无法注册，已保留原快捷键配置。")
            new_cfg.hotkey = self._config.hotkey
        self._config = new_cfg
        self._config.save()

        if new_cfg.online_api_key.strip():
            self.alert_banner.setVisible(False)

        # 同步界面下拉框与开关
        self.auto_copy_combo.blockSignals(True)
        a_idx = self.auto_copy_combo.findData(new_cfg.auto_copy_format)
        if a_idx >= 0:
            self.auto_copy_combo.setCurrentIndex(a_idx)
        self.auto_copy_combo.blockSignals(False)

        self.strip_bold_check.blockSignals(True)
        self.strip_bold_check.setChecked(new_cfg.strip_bold)
        self.strip_bold_check.blockSignals(False)

        need_reload = self._engine.configure(
            device_mode="cpu",
            hf_endpoint=new_cfg.hf_endpoint,
            model_dir=new_cfg.model_dir,
        )
        if need_reload:
            self._preload_model(reload=True)
        else:
            self.status_bar.showMessage("设置已保存", 3000)

    def check_updates(self, silent: bool = False) -> None:
        """检查 GitHub Releases 最新版本。"""
        if self._shutting_down or self._update_dialog_open:
            return
        if self._update_worker is not None and self._update_worker.isRunning():
            if not silent:
                self.status_bar.showMessage("正在检查更新，请稍候...", 3000)
            return
        self._update_check_silent = silent
        if not silent:
            self.update_btn.setEnabled(False)
            self.update_btn.setText("检查中...")
            self.status_bar.showMessage("正在检查在线更新...")
        self._update_worker = _UpdateCheckWorker(github_mirror=self._config.github_mirror)
        self._update_worker.finished_ok.connect(self._on_update_checked)
        self._update_worker.failed.connect(self._on_update_check_failed)
        _start_worker(self._update_worker)

    def _on_update_checked(self, result: UpdateCheckResult) -> None:
        if self._shutting_down:
            return
        self.update_btn.setEnabled(True)
        self.update_btn.setText("更新")
        silent = self._update_check_silent

        if not result.has_update or result.latest is None:
            if not silent:
                self.status_bar.showMessage(f"当前已是最新版本 v{__version__}", 4000)
                QMessageBox.information(
                    self,
                    "检查更新",
                    f"当前 FormulaOCR v{__version__} 已是最新版本。",
                )
            return

        info = result.latest
        if silent and self._config.skipped_version == info.version:
            return

        if self._update_dialog_open:
            return

        self.status_bar.showMessage(f"发现新版本 v{info.version}", 6000)
        self._show_update_dialog(info)

    def _show_update_dialog(self, info: UpdateInfo) -> None:
        dlg = UpdateDialog(info, github_mirror=self._config.github_mirror, parent=self)
        self._update_dialog_open = True
        try:
            dlg.skip_requested.connect(self._on_skip_update_version)
            dlg.install_ready.connect(self.quit_application)
            dlg.exec()
        finally:
            self._update_dialog_open = False
            dlg.deleteLater()

    def _on_skip_update_version(self, version: str) -> None:
        self._config.skipped_version = version
        self._config.save()
        self.status_bar.showMessage(f"已跳过版本 v{version} 提醒（仍可随时手动检查更新）", 4000)

    def _on_update_check_failed(self, err: str) -> None:
        if self._shutting_down:
            return
        self.update_btn.setEnabled(True)
        self.update_btn.setText("更新")
        if self._update_check_silent:
            return
        self.status_bar.showMessage(f"检查更新失败：{err}", 6000)
        QMessageBox.warning(
            self,
            "检查更新失败",
            f"无法获取最新版本信息：\n{err}\n\n可检查网络连接，或在「设置」中填写可用的 GitHub 下载镜像源后重试。",
        )
