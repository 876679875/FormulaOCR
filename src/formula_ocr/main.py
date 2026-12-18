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
    """若已有运行中的实例，唤醒它并返回 True。"""
    socket = QLocalSocket()
    socket.connectToServer(_SERVER_NAME)
    if socket.waitForConnected(250):
        socket.write(b"SHOW")
        socket.flush()
        socket.waitForBytesWritten(250)
        socket.disconnectFromServer()
        return True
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

        if _notify_existing_instance():
            return 0

        # 清理异常退出残留的同名管道
        QLocalServer.removeServer(_SERVER_NAME)
        server = QLocalServer(app)
        server.listen(_SERVER_NAME)

        window = MainWindow(app)

        def _on_new_connection() -> None:
            conn = server.nextPendingConnection()
            if conn is not None:
                conn.readAll()
                conn.close()
                conn.deleteLater()
            window.show_and_raise()

        server.newConnection.connect(_on_new_connection)
        window.show()
        return app.exec()
    except Exception:
        _log_and_alert_crash(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
