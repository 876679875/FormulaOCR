"""桌面客户端主窗口、托盘与设置弹窗。"""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Callable

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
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
    QSplitter,
    QStatusBar,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from . import __display_version__, __version__
from .hotkey import GlobalHotkeyManager, parse_hotkey
from .ocr_engine import FormulaOCREngine, RecognizeResult
from .online_ocr import OnlineFormulaOCR, fetch_available_models, infer_default_model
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

# 保持正在收尾的后台 QThread 强引用直至 finished，防止弹窗关闭后销毁运行中线程触发 Qt 崩溃
_RETAINED_THREADS: set[QThread] = set()


def _retain_thread_until_finished(worker: QThread | None) -> None:
    if worker is None or not worker.isRunning():
        return
    _RETAINED_THREADS.add(worker)

    def _release() -> None:
        _RETAINED_THREADS.discard(worker)

    worker.finished.connect(_release)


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
                    fallback_note = f"在线识别失败（{exc}），已自动回退本地离线模型"
                    self.progress.emit("在线识别失败，正在自动切换到本地离线模型...")
            else:
                fallback_note = "未配置在线 API Key，已使用本地离线模型识别"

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


class _FetchModelsWorker(QThread):
    finished_ok = Signal(list)
    failed = Signal(str)

    def __init__(self, base_url: str, api_key: str) -> None:
        super().__init__()
        self._base_url = base_url
        self._api_key = api_key

    def run(self) -> None:
        try:
            models = fetch_available_models(self._base_url, self._api_key)
            self.finished_ok.emit(models)
        except Exception as exc:
            self.failed.emit(str(exc))


class _UpdateCheckWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, github_mirror: str = "") -> None:
        super().__init__()
        self._github_mirror = github_mirror

    def run(self) -> None:
        try:
            res = check_for_updates(github_mirror=self._github_mirror)
            self.finished_ok.emit(res)
        except Exception as exc:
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
            self.finished_ok.emit(str(path))
        except Exception as exc:
            self.failed.emit(str(exc))


def _format_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "未知大小"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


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

        self.setWindowTitle(f"发现新版本 v{info.version}")
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        asset = info.selected_asset
        pkg_label = "轻量增量安装包" if asset.kind == "patch" else "完整安装包"
        title = QLabel(
            f"FormulaOCR 已有新版本：v{__version__}  →  v{info.version}",
            self,
        )
        title.setStyleSheet("font-size: 15px; font-weight: 600; color: #0f172a;")
        layout.addWidget(title)

        sub = QLabel(
            f"更新包：{asset.name}（{pkg_label}，{_format_size(asset.size)}）· 升级会自动保留本地配置与历史记录",
            self,
        )
        sub.setStyleSheet("color: #475569; font-size: 12px;")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        notes_box = QPlainTextEdit(self)
        notes_box.setReadOnly(True)
        notes_box.setMinimumHeight(130)
        notes_box.setPlainText(info.notes or "常规功能优化与问题修复。")
        layout.addWidget(notes_box)

        self.status_label = QLabel("", self)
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
            _retain_thread_until_finished(worker)
            self._dl_worker = None

    def _on_skip(self) -> None:
        self.skip_requested.emit(self._info.version)
        self.reject()

    def _on_primary_clicked(self) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            self.action_btn.setEnabled(False)
            self.status_label.setText("正在取消下载...")
            return

        self._cancelled = False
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
        worker.progress.connect(
            lambda cur, tot, msg, w=worker: self._on_download_progress(w, cur, tot, msg)
        )
        worker.finished_ok.connect(
            lambda p, w=worker: self._on_download_done(w, p)
        )
        worker.failed.connect(
            lambda err, w=worker: self._on_download_failed(w, err)
        )
        worker.start()

    def _on_download_progress(
        self,
        worker: _UpdateDownloadWorker,
        current: int,
        total: int,
        message: str,
    ) -> None:
        if self._cancelled or worker is not self._dl_worker:
            return
        if total > 0:
            self.progress_bar.setRange(0, 100)
            pct = max(0, min(100, int(current * 100 / total)))
            self.progress_bar.setValue(pct)
            self.status_label.setText(
                f"{message} {_format_size(current)} / {_format_size(total)} ({pct}%)"
            )
        else:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(f"{message} 已下载 {_format_size(current)}")

    def _on_download_done(self, worker: _UpdateDownloadWorker, file_path_str: str) -> None:
        if self._cancelled or worker is not self._dl_worker or not self.isVisible():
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
    """设置弹窗：全局快捷键、导出格式、在线高精度 API 与本地路径。"""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"设置 · FormulaOCR v{__display_version__}")
        self.setMinimumWidth(520)
        self._config = config
        self._fetch_worker: _FetchModelsWorker | None = None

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

        online_sep = QLabel("在线高精度识别（OpenAI 视觉兼容接口，可选）", self)
        online_sep.setStyleSheet("font-weight: 600; color: #1e293b; padding-top: 6px;")
        form.addRow(online_sep)

        self.online_url_edit = QLineEdit(config.online_base_url, self)
        self.online_url_edit.setPlaceholderText(
            "例如：https://api.deepseek.com 或 https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        form.addRow("API Base URL：", self.online_url_edit)

        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        self.online_key_edit = QLineEdit(config.online_api_key, self)
        self.online_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.online_key_edit.setPlaceholderText("填写自己的 API Key（留空则始终本地离线）")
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
            "可留空自动识别，或点右侧「自动获取」（如 deepseek-flash）"
        )
        if config.online_model:
            self.online_model_combo.addItem(config.online_model)
            self.online_model_combo.setCurrentText(config.online_model)
        model_row.addWidget(self.online_model_combo, 1)

        self.fetch_models_btn = QPushButton("自动获取", self)
        self.fetch_models_btn.clicked.connect(self._fetch_models)
        model_row.addWidget(self.fetch_models_btn)
        form.addRow("视觉模型名称：", model_row)

        self.model_fetch_hint = QLabel(
            "支持 DeepSeek（deepseek-flash）、通义千问 Qwen-VL、智谱 GLM-4V、OpenAI 等；留空或点「自动获取」可自动拉取可用模型。",
            self,
        )
        self.model_fetch_hint.setStyleSheet("color: #64748b; font-size: 12px;")
        self.model_fetch_hint.setWordWrap(True)
        form.addRow("", self.model_fetch_hint)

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
            "留空自动尝试内置国内加速节点并回退直连（如 https://gh-proxy.com/）"
        )
        form.addRow("更新下载镜像源：", self.github_mirror_edit)

        data_hint = QLabel(
            f"当前版本：v{__version__}  ·  本地数据目录：{get_default_data_dir()}",
            self,
        )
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
        self._fetch_worker = _FetchModelsWorker(base_url, api_key)
        self._fetch_worker.finished_ok.connect(self._on_models_fetched)
        self._fetch_worker.failed.connect(self._on_models_fetch_failed)
        self._fetch_worker.start()

    def _on_models_fetched(self, models: list[str]) -> None:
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
        self.accept()

    def reject(self) -> None:  # type: ignore[override]
        _retain_thread_until_finished(self._fetch_worker)
        super().reject()

    def accept(self) -> None:  # type: ignore[override]
        _retain_thread_until_finished(self._fetch_worker)
        super().accept()

    def build_config(self) -> AppConfig:
        model_text = self.online_model_combo.currentText().strip()
        if not model_text:
            model_text = infer_default_model(self.online_url_edit.text().strip())
        return AppConfig(
            hotkey=self.hotkey_edit.text().strip(),
            device_mode="cpu",
            auto_copy_format=self.copy_combo.currentData(),
            minimize_to_tray=self.tray_check.isChecked(),
            hf_endpoint=self.hf_edit.text().strip(),
            model_dir=self.model_dir_edit.text().strip(),
            ocr_mode=self._config.ocr_mode,
            strip_bold=self.strip_bold_check.isChecked(),
            online_base_url=self.online_url_edit.text().strip(),
            online_api_key=self.online_key_edit.text().strip(),
            online_model=model_text,
            online_timeout=self._config.online_timeout,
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
        self.setWindowTitle(f"FormulaOCR v{__display_version__} · 本地公式识别")
        self.resize(1120, 720)
        self.setMinimumSize(860, 580)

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
                background: #f1f5f9;
                color: #0f172a;
            }
            QLabel, QCheckBox {
                color: #1e293b;
            }
            QSplitter::handle {
                background: #e2e8f0;
            }
            QSplitter::handle:horizontal {
                width: 4px;
            }
            QSplitter::handle:vertical {
                height: 4px;
            }
            QSplitter::handle:hover {
                background: #94a3b8;
            }
            QStatusBar {
                background: #f1f5f9;
                color: #475569;
                border-top: 1px solid #e2e8f0;
            }
            QMenu {
                background: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
            }
            QMenu::item:selected {
                background: #eff6ff;
                color: #1d4ed8;
            }
            QPushButton {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 6px 12px;
                color: #0f172a;
                font-size: 13px;
            }
            QPushButton:hover {
                background: #f8fafc;
                border-color: #94a3b8;
            }
            QPushButton#primaryBtn {
                background: #2563eb;
                color: #ffffff;
                border-color: #1d4ed8;
                font-weight: 600;
            }
            QPushButton#primaryBtn:hover {
                background: #1d4ed8;
            }
            QPlainTextEdit, QLineEdit, QListWidget {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                color: #0f172a;
            }
            QComboBox {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 5px 10px;
                color: #0f172a;
            }
            QComboBox QAbstractItemView {
                background: #ffffff;
                color: #0f172a;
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

        # 顶部工具栏
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.capture_btn = QPushButton(f"截图识别 ({self._config.hotkey})", self)
        self.capture_btn.setObjectName("primaryBtn")
        self.capture_btn.clicked.connect(self.start_screenshot)
        top_bar.addWidget(self.capture_btn)

        self.paste_btn = QPushButton("粘贴图片 (Ctrl+V)", self)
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

        self.strip_bold_check = QCheckBox("去除粗体", self)
        self.strip_bold_check.setChecked(self._config.strip_bold)
        self.strip_bold_check.setToolTip("自动移除 \\mathbf / \\bf 等粗体标记（识别矩阵或向量时可取消）")
        self.strip_bold_check.toggled.connect(self._on_strip_bold_changed)
        top_bar.addWidget(self.strip_bold_check)

        self.history_toggle_btn = QPushButton("隐藏历史", self)
        self.history_toggle_btn.clicked.connect(self._toggle_history_panel)
        top_bar.addWidget(self.history_toggle_btn)

        self.update_btn = QPushButton("检查更新", self)
        self.update_btn.setToolTip("检查 GitHub Releases 最新版本并支持一键下载安装")
        self.update_btn.clicked.connect(lambda: self.check_updates(silent=False))
        top_bar.addWidget(self.update_btn)

        self.settings_btn = QPushButton("设置", self)
        self.settings_btn.clicked.connect(self.open_settings)
        top_bar.addWidget(self.settings_btn)

        root.addLayout(top_bar)

        # 主分割区：左侧历史 + 右侧主工作区
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(self.main_splitter, 1)

        # 左侧历史面板
        self.history_panel = QFrame(self)
        self.history_panel.setMinimumWidth(220)
        self.history_panel.setMaximumWidth(360)
        h_layout = QVBoxLayout(self.history_panel)
        h_layout.setContentsMargins(0, 0, 4, 0)
        h_layout.setSpacing(6)

        h_head = QHBoxLayout()
        h_title = QLabel("识别历史", self)
        h_title.setStyleSheet("font-weight: 600; color: #1e293b; font-size: 13px;")
        h_head.addWidget(h_title)
        h_head.addStretch(1)
        clear_btn = QPushButton("清空", self)
        clear_btn.setFixedHeight(26)
        clear_btn.clicked.connect(self._clear_history)
        h_head.addWidget(clear_btn)
        h_layout.addLayout(h_head)

        self.history_search = QLineEdit(self)
        self.history_search.setPlaceholderText("搜索 LaTeX 关键词...")
        self.history_search.textChanged.connect(self._reload_history)
        h_layout.addWidget(self.history_search)

        self.history_list = QListWidget(self)
        self.history_list.setSpacing(2)
        self.history_list.itemClicked.connect(self._on_history_selected)
        self.history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self._show_history_menu)
        h_layout.addWidget(self.history_list, 1)

        self.main_splitter.addWidget(self.history_panel)

        # 右侧工作区：上方原图 + 中间预览 + 下方 LaTeX 源码与导出
        work_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.main_splitter.addWidget(work_splitter)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([250, 840])

        # 1. 原图区
        img_box = QWidget(self)
        img_layout = QVBoxLayout(img_box)
        img_layout.setContentsMargins(4, 0, 0, 4)
        img_layout.setSpacing(4)
        img_head = QHBoxLayout()
        lbl_img = QLabel("输入公式原图", self)
        lbl_img.setStyleSheet("font-weight: 600; color: #1e293b; font-size: 13px;")
        img_head.addWidget(lbl_img)
        img_head.addStretch(1)
        self.meta_label = QLabel("", self)
        self.meta_label.setStyleSheet("color: #64748b; font-size: 12px;")
        img_head.addWidget(self.meta_label)
        img_layout.addLayout(img_head)

        self.image_view = ImageDropLabel(self)
        self.image_view.file_dropped.connect(self.recognize_file)
        img_layout.addWidget(self.image_view, 1)
        work_splitter.addWidget(img_box)

        # 2. KaTeX 渲染预览区
        preview_box = QWidget(self)
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(4, 4, 0, 4)
        preview_layout.setSpacing(4)
        p_head = QHBoxLayout()
        lbl_prev = QLabel("实时公式渲染预览（离线 KaTeX）", self)
        lbl_prev.setStyleSheet("font-weight: 600; color: #1e293b; font-size: 13px;")
        p_head.addWidget(lbl_prev)
        p_head.addStretch(1)
        self.display_mode_check = QCheckBox("行间显示模式", self)
        self.display_mode_check.setChecked(True)
        self.display_mode_check.toggled.connect(self._update_preview_now)
        p_head.addWidget(self.display_mode_check)
        preview_layout.addLayout(p_head)

        preview_frame = QFrame(self)
        preview_frame.setStyleSheet(
            "QFrame { border: 1px solid #cbd5e1; border-radius: 8px; background: #ffffff; }"
        )
        pf_layout = QVBoxLayout(preview_frame)
        pf_layout.setContentsMargins(2, 2, 2, 2)
        self.preview_widget = LatexPreviewWidget(self)
        pf_layout.addWidget(self.preview_widget)
        preview_layout.addWidget(preview_frame, 1)
        work_splitter.addWidget(preview_box)

        # 3. LaTeX 源码与复制区
        editor_box = QWidget(self)
        editor_layout = QVBoxLayout(editor_box)
        editor_layout.setContentsMargins(4, 4, 0, 0)
        editor_layout.setSpacing(6)

        e_head = QHBoxLayout()
        lbl_edit = QLabel("LaTeX 代码（可直接修改纠错）", self)
        lbl_edit.setStyleSheet("font-weight: 600; color: #1e293b; font-size: 13px;")
        e_head.addWidget(lbl_edit)
        e_head.addStretch(1)
        self.save_edit_btn = QPushButton("保存修改到历史", self)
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
        export_bar.setSpacing(8)
        for text, mode in (
            ("复制纯 LaTeX", "raw"),
            ("复制 $...$", "inline"),
            ("复制 $$...$$", "block"),
            ("复制 equation", "equation"),
        ):
            btn = QPushButton(text, self)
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
        work_splitter.setSizes([185, 225, 210])

        # 状态栏
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.hw_badge = QLabel("本地离线 · CPU", self)
        self.hw_badge.setStyleSheet("color: #475569; padding-right: 8px;")
        self.status_bar.addPermanentWidget(self.hw_badge)
        self.status_bar.showMessage("就绪")

        # 窗口内快捷键 Ctrl+V 粘贴识别
        paste_sc = QShortcut(QKeySequence.StandardKey.Paste, self)
        paste_sc.activated.connect(self._handle_ctrl_v)

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(self._icon, self)
        self._tray.setToolTip(f"FormulaOCR v{__display_version__}（快捷键 {self._config.hotkey}）")

        menu = QMenu(self)
        act_cap = QAction(f"截图识别 ({self._config.hotkey})", self)
        act_cap.triggered.connect(self.start_screenshot)
        menu.addAction(act_cap)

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
        self._preview_timer.stop()
        self.preview_widget.cleanup()
        self._hotkey_mgr.cleanup()
        self._tray.hide()
        if self._before_quit_hook is not None:
            try:
                self._before_quit_hook()
            except Exception:
                pass
        # 收拢后台线程，避免销毁运行中 QThread 导致崩溃
        for worker in (self._update_worker, self._ocr_worker, self._load_worker):
            if worker is not None and worker.isRunning():
                if not worker.wait(1500):
                    _retain_thread_until_finished(worker)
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

    def _apply_hotkey(self, shortcut: str) -> None:
        ok, msg = self._hotkey_mgr.register(shortcut)
        self.capture_btn.setText(f"截图识别 ({self._hotkey_mgr.current_shortcut or shortcut})")
        self._tray.setToolTip(
            f"FormulaOCR v{__display_version__}（快捷键 {self._hotkey_mgr.current_shortcut or shortcut}）"
        )
        if ok:
            self.status_bar.showMessage(msg, 4000)
        else:
            self.status_bar.showMessage(msg, 6000)

    def _preload_model(self) -> None:
        if self._load_worker is not None and self._load_worker.isRunning():
            return
        self._load_worker = _ModelLoadWorker(self._engine)
        self._load_worker.progress.connect(lambda m: self.status_bar.showMessage(m))
        self._load_worker.finished_ok.connect(self._on_model_loaded)
        self._load_worker.failed.connect(self._on_model_load_failed)
        self._load_worker.start()

    def _on_model_loaded(self, device: str, fallback_reason: str) -> None:
        self.hw_badge.setText("模型已就绪 · 本地离线")
        self.status_bar.showMessage("本地公式模型加载完成", 4000)

    def _on_model_load_failed(self, err: str) -> None:
        self.hw_badge.setText("模型未加载")
        self.status_bar.showMessage(f"模型加载失败：{err}", 8000)

    def _on_auto_copy_changed(self) -> None:
        fmt: CopyFormat = self.auto_copy_combo.currentData()
        self._config.auto_copy_format = fmt
        self._config.save()

    def _on_mode_changed(self) -> None:
        mode: OcrMode = self.mode_combo.currentData()
        self._config.ocr_mode = mode
        self._config.save()
        if mode == "online" and not self._config.online_api_key.strip():
            self.status_bar.showMessage("已切换在线模式：请先点右上角「设置」填写 API Key，未配置时将自动回退本地离线", 6000)
        elif mode == "online":
            self.status_bar.showMessage(f"已切换在线高精度模式（{self._config.online_model}）", 4000)
        else:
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
        if self._capture_ctrl.is_active:
            return
        self._was_visible_before_capture = self.isVisible() and not self.isMinimized()
        if self._was_visible_before_capture:
            self.hide()
            QTimer.singleShot(200, self._capture_ctrl.start)
        else:
            self._capture_ctrl.start()

    def _on_screenshot_captured(self, pixmap: QPixmap) -> None:
        self.show_and_raise()
        self._start_recognize_pixmap(pixmap)

    def _on_screenshot_cancelled(self) -> None:
        if self._was_visible_before_capture:
            self.show_and_raise()
        self.status_bar.showMessage("已取消截图", 2000)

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
            self._ocr_worker.start()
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
        else:
            self.hw_badge.setText("模型已就绪 · 本地离线")

        self.latex_edit.blockSignals(True)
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
            self.status_bar.showMessage(f"{fallback_note}{copied_suffix}{history_err}", 7000)
        else:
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
            preview_line = rec.latex.replace("\n", " ")
            if len(preview_line) > 42:
                preview_line = preview_line[:42] + "..."
            item = QListWidgetItem(f"{rec.created_at[5:16]}  ({rec.elapsed_ms}ms)\n{preview_line}")
            item.setData(Qt.ItemDataRole.UserRole, rec)
            self.history_list.addItem(item)
            if select_id is not None and rec.id == select_id:
                self.history_list.setCurrentItem(item)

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
        if img_path.exists():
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
        rec: HistoryRecord = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        act_copy = menu.addAction("复制纯 LaTeX")
        act_copy_inline = menu.addAction("复制 $...$")
        act_copy_block = menu.addAction("复制 $$...$$")
        menu.addSeparator()
        act_del = menu.addAction("删除此条记录")
        chosen = menu.exec(self.history_list.mapToGlobal(pos))
        if chosen == act_copy:
            QApplication.clipboard().setText(format_latex(rec.latex, "raw"))
        elif chosen == act_copy_inline:
            QApplication.clipboard().setText(format_latex(rec.latex, "inline"))
        elif chosen == act_copy_block:
            QApplication.clipboard().setText(format_latex(rec.latex, "block"))
        elif chosen == act_del:
            self._store.delete_record(rec.id)
            if self._current_record_id == rec.id:
                self._current_record_id = None
            self._reload_history()

    def _clear_history(self) -> None:
        reply = QMessageBox.question(
            self,
            "清空历史记录",
            "确定要删除全部本地识别历史和缓存截图吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._store.clear()
            self._current_record_id = None
            self._reload_history()
            self.status_bar.showMessage("已清空历史记录", 3000)

    def open_settings(self) -> None:
        dlg = SettingsDialog(self._config, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        new_cfg = dlg.build_config()
        hotkey_changed = new_cfg.hotkey != self._config.hotkey
        self._config = new_cfg
        self._config.save()

        # 同步界面下拉框与开关
        self.auto_copy_combo.blockSignals(True)
        a_idx = self.auto_copy_combo.findData(new_cfg.auto_copy_format)
        if a_idx >= 0:
            self.auto_copy_combo.setCurrentIndex(a_idx)
        self.auto_copy_combo.blockSignals(False)

        self.strip_bold_check.blockSignals(True)
        self.strip_bold_check.setChecked(new_cfg.strip_bold)
        self.strip_bold_check.blockSignals(False)

        if hotkey_changed:
            self._apply_hotkey(new_cfg.hotkey)

        need_reload = self._engine.configure(
            device_mode="cpu",
            hf_endpoint=new_cfg.hf_endpoint,
            model_dir=new_cfg.model_dir,
        )
        if need_reload:
            self._preload_model()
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
        self._update_worker.start()

    def _on_update_checked(self, result: UpdateCheckResult) -> None:
        if self._shutting_down:
            return
        self.update_btn.setEnabled(True)
        self.update_btn.setText("检查更新")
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
        self._update_dialog_open = True
        try:
            dlg = UpdateDialog(info, github_mirror=self._config.github_mirror, parent=self)
            dlg.skip_requested.connect(self._on_skip_update_version)
            dlg.install_ready.connect(self.quit_application)
            dlg.exec()
        finally:
            self._update_dialog_open = False

    def _on_skip_update_version(self, version: str) -> None:
        self._config.skipped_version = version
        self._config.save()
        self.status_bar.showMessage(f"已跳过版本 v{version} 提醒（仍可随时手动检查更新）", 4000)

    def _on_update_check_failed(self, err: str) -> None:
        self.update_btn.setEnabled(True)
        self.update_btn.setText("检查更新")
        if self._update_check_silent:
            return
        self.status_bar.showMessage(f"检查更新失败：{err}", 6000)
        QMessageBox.warning(
            self,
            "检查更新失败",
            f"无法获取最新版本信息：\n{err}\n\n可检查网络连接，或在「设置」中填写可用的 GitHub 下载镜像源后重试。",
        )
