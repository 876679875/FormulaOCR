"""FormulaOCR 桌面客户端启动入口（含单实例检测、高 DPI 适配与崩溃日志弹窗）。"""

from __future__ import annotations

import ctypes
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

# 必须在导入 PySide6.QtWebEngineWidgets / 创建 QApplication 之前设置，
# 避免 Windows 环境下 Chromium 子进程沙盒初始化触发 0x80000003 崩溃。
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from .storage import get_default_data_dir
from .ui_main import MainWindow

_SERVER_NAME = "FormulaOCR_SingleInstance_v1"
_WIN_MUTEX_NAME = "Local\\FormulaOCR_SingleInstance_Mutex_v1"
_ERROR_ALREADY_EXISTS = 183


class _SingleInstanceLock:
    """Windows 下使用命名互斥量原子抢占单实例资格，避免并发启动多开。"""

    def __init__(self, name: str = _WIN_MUTEX_NAME) -> None:
        self._name = name
        self._handle: int | None = None

    def acquire(self) -> bool:
        if sys.platform != "win32":
            return True
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        handle = kernel32.CreateMutexW(None, False, self._name)
        if not handle:
            return True
        err = ctypes.get_last_error()
        if err == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._handle = int(handle)
        return True

    def release(self) -> None:
        if self._handle is not None and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _log_and_alert_crash(exc_text: str) -> None:
    """写入崩溃日志并在 Windows 上弹出原生错误对话框，避免 pythonw 静默退出。"""
    log_file: Path | None = None
    try:
        log_dir = get_default_data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "error.log"
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"\n[{stamp}]\n{exc_text}\n")
    except Exception:
        pass

    if sys.platform == "win32":
        detail = exc_text.strip().splitlines()[-1] if exc_text.strip() else "未知错误"
        hint = f"\n\n完整日志：{log_file}" if log_file else ""
        ctypes.windll.user32.MessageBoxW(
            None,
            f"FormulaOCR 启动或运行异常：\n{detail}{hint}",
            "FormulaOCR 错误",
            0x10,  # MB_ICONERROR
        )


def _notify_existing_instance() -> bool:
    """尝试唤醒已有运行中的实例并等待其回复 OK 确认。"""
    socket = QLocalSocket()
    socket.connectToServer(_SERVER_NAME)
    if socket.waitForConnected(300):
        socket.write(b"SHOW")
        socket.flush()
        socket.waitForBytesWritten(250)
        acked = False
        if socket.waitForReadyRead(350):
            acked = bytes(socket.readAll()).strip() == b"OK"
        socket.disconnectFromServer()
        return acked
    return False


def _apply_light_theme(app: QApplication) -> None:
    """锁定统一的 Fusion 浅色调色板，避免 Windows 深色模式下出现黑分割条或白底白字。"""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f1f5f9"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f8fafc"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#f8fafc"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#94a3b8"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Mid, QColor("#cbd5e1"))
    palette.setColor(QPalette.ColorRole.Dark, QColor("#cbd5e1"))
    palette.setColor(QPalette.ColorRole.Light, QColor("#ffffff"))
    app.setPalette(palette)


def main() -> int:
    try:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(sys.argv)
        _apply_light_theme(app)
        app.setApplicationName("FormulaOCR")
        app.setQuitOnLastWindowClosed(False)

        instance_lock = _SingleInstanceLock()
        if not instance_lock.acquire():
            _notify_existing_instance()
            return 0

        # 非 Windows 兜底：若互斥量不可用则退回 IPC 探测
        if sys.platform != "win32" and _notify_existing_instance():
            return 0

        QLocalServer.removeServer(_SERVER_NAME)
        server = QLocalServer(app)
        server.listen(_SERVER_NAME)

        window = MainWindow(app)

        def _release_ipc() -> None:
            try:
                server.close()
            except Exception:
                pass
            instance_lock.release()

        window.set_before_quit_hook(_release_ipc)

        def _on_new_connection() -> None:
            conn = server.nextPendingConnection()
            if conn is None:
                return
            conn.readAll()
            if not window.is_shutting_down:
                conn.write(b"OK")
                conn.flush()
                conn.waitForBytesWritten(150)
                window.show_and_raise()
            conn.close()
            conn.deleteLater()

        server.newConnection.connect(_on_new_connection)
        window.show()
        try:
            return app.exec()
        finally:
            _release_ipc()
    except Exception:
        _log_and_alert_crash(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
