"""基于 Windows 原生 Edge WebView2 + 本地离线 KaTeX 的 LaTeX 实时渲染预览组件。"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from pathlib import Path

from PySide6.QtCore import Q_ARG, QMetaObject, QTimer, QUrl
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

_QTWEBVIEW_IMPORT_ERROR = ""
try:
    from PySide6.QtQuick import QQuickView
    from PySide6.QtWebView import QtWebView

    HAS_QTWEBVIEW = True
except Exception as _exc:
    QQuickView = None  # type: ignore[assignment]
    QtWebView = None  # type: ignore[assignment]
    HAS_QTWEBVIEW = False
    _QTWEBVIEW_IMPORT_ERROR = str(_exc)

from .storage import get_default_data_dir, get_resource_roots

_WEBVIEW2_CLIENT_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
_HTML_CACHE: dict[Path, str] = {}


def resolve_katex_dir() -> Path:
    """定位离线 KaTeX 资源目录（兼容开发模式与 PyInstaller 打包模式）。"""
    candidates = [root / "assets" / "katex" for root in get_resource_roots()]
    for path in candidates:
        if (path / "katex.min.js").exists() and (path / "katex.min.css").exists():
            return path
    return candidates[0]


def resolve_preview_qml() -> Path:
    """定位 QML WebView 宿主文件。"""
    candidates = [root / "assets" / "preview.qml" for root in get_resource_roots()]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def has_edge_webview2_runtime() -> bool:
    """检测本机是否安装了 Microsoft Edge WebView2 Runtime。"""
    if sys.platform != "win32":
        return False
    try:
        import winreg
    except ImportError:
        return False

    reg_paths = (
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_CLIENT_GUID}"),
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_CLIENT_GUID}"),
        (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_CLIENT_GUID}"),
    )
    for hive, subkey in reg_paths:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                ver, _ = winreg.QueryValueEx(key, "pv")
                if ver and str(ver).strip() not in ("", "0.0.0.0"):
                    return True
        except OSError:
            continue
    return False


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>{katex_css}</style>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: #ffffff;
    color: #0f172a;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
    overflow: auto;
  }}
  #wrap {{
    min-height: 100%;
    box-sizing: border-box;
    padding: 18px 22px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  #math {{
    font-size: 1.45em;
    max-width: 100%;
    overflow-x: auto;
    padding: 6px 4px;
  }}
  .placeholder {{
    color: #94a3b8;
    font-size: 14px;
  }}
  .error-box {{
    color: #b91c1c;
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 13px;
    line-height: 1.5;
    max-width: 100%;
    word-break: break-word;
  }}
</style>
<script>{katex_js}</script>
</head>
<body>
  <div id="wrap"><div id="math" class="placeholder">识别结果将在此实时渲染预览</div></div>
  <script>
    window.__renderLatex = function(tex, displayMode) {{
      const el = document.getElementById("math");
      if (!tex || !tex.trim()) {{
        el.className = "placeholder";
        el.textContent = "识别结果将在此实时渲染预览";
        return;
      }}
      if (typeof katex === "undefined") {{
        el.className = "error-box";
        el.textContent = "未加载到本地 KaTeX 资源，请检查 assets/katex 目录。";
        return;
      }}
      try {{
        el.className = "";
        katex.render(tex, el, {{
          displayMode: !!displayMode,
          throwOnError: true,
          strict: "ignore",
          trust: false
        }});
      }} catch (err) {{
        el.className = "error-box";
        el.textContent = "LaTeX 语法错误：" + (err && err.message ? err.message : String(err));
      }}
    }};
  </script>
</body>
</html>
"""


def build_self_contained_katex_html(katex_dir: Path) -> str:
    """将离线 KaTeX CSS、JS 与 woff2 字体内联为单页 HTML（约 630 KB），无需本地 HTTP 端口。"""
    resolved = katex_dir.resolve()
    cached = _HTML_CACHE.get(resolved)
    if cached is not None:
        return cached

    css = (resolved / "katex.min.css").read_text(encoding="utf-8")
    js = (resolved / "katex.min.js").read_text(encoding="utf-8")

    def _inline_font_face(match: re.Match[str]) -> str:
        block = match.group(0)
        m_woff2 = re.search(r"url\((fonts/[^)]+\.woff2)\)", block)
        if not m_woff2:
            return block
        font_file = resolved / m_woff2.group(1)
        if not font_file.is_file():
            return block
        b64 = base64.b64encode(font_file.read_bytes()).decode("ascii")
        return re.sub(
            r"src:[^;}]+",
            f'src:url("data:font/woff2;base64,{b64}") format("woff2")',
            block,
        )

    css_inlined = re.sub(r"@font-face\{[^}]+\}", _inline_font_face, css)
    html = _HTML_TEMPLATE.format(katex_css=css_inlined, katex_js=js)
    _HTML_CACHE[resolved] = html
    return html


class LatexPreviewWidget(QWidget):
    """基于 Edge WebView2 封装的离线 KaTeX 渲染器，支持无闪烁实时更新与优雅降级。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ready = False
        self._pending_tex = ""
        self._pending_display = True
        self._view: QQuickView | None = None
        self._container: QWidget | None = None
        self._root_obj = None
        self._fallback_label: QLabel | None = None
        self._html_loaded = False

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

        katex_dir = resolve_katex_dir()
        qml_path = resolve_preview_qml()
        has_assets = (katex_dir / "katex.min.js").exists() and (katex_dir / "katex.min.css").exists()
        is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

        if (
            HAS_QTWEBVIEW
            and not is_offscreen
            and has_assets
            and qml_path.is_file()
            and has_edge_webview2_runtime()
        ):
            try:
                self._html_content = build_self_contained_katex_html(katex_dir)
                view = QQuickView()
                view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
                view.setSource(QUrl.fromLocalFile(str(qml_path.resolve())))
                if view.status() == QQuickView.Status.Ready and view.rootObject() is not None:
                    self._view = view
                    self._root_obj = view.rootObject()
                    self._root_obj.pageReady.connect(self._on_page_ready)
                    self._root_obj.loadFailed.connect(self._on_load_failed)
                    self._container = QWidget.createWindowContainer(view, self)
                    self._layout.addWidget(self._container)
                    QTimer.singleShot(80, self._load_initial_html)
                    return
                errs = "; ".join(e.toString() for e in view.errors())
                view.deleteLater()
                self._init_fallback(f"Edge WebView2 视图初始化失败（{errs or '未知原因'}）")
                return
            except Exception as exc:
                self._init_fallback(f"Edge WebView2 初始化异常（{exc}）")
                return

        if not has_assets:
            reason = f"缺少离线 KaTeX 文件（{katex_dir}）"
        elif not qml_path.is_file():
            reason = f"缺少预览视图配置（{qml_path}）"
        elif not HAS_QTWEBVIEW:
            detail = f"（{_QTWEBVIEW_IMPORT_ERROR}）" if _QTWEBVIEW_IMPORT_ERROR else ""
            reason = f"QtWebView 模块不可用{detail}"
        elif is_offscreen:
            reason = "当前为无头测试模式，跳过 Edge WebView2 预览"
        else:
            reason = "未检测到系统 Microsoft Edge WebView2 Runtime（可从微软官网安装后恢复预览，不影响公式识别与复制）"
        self._init_fallback(reason)

    def _init_fallback(self, reason: str) -> None:
        self._view = None
        self._root_obj = None
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            try:
                log_dir = get_default_data_dir() / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                with (log_dir / "preview.log").open("a", encoding="utf-8") as fp:
                    fp.write(f"[fallback] {reason}\n")
            except OSError:
                pass
        if self._container is not None:
            self._layout.removeWidget(self._container)
            self._container.deleteLater()
            self._container = None
        if self._fallback_label is None:
            self._fallback_label = QLabel(self)
            self._fallback_label.setWordWrap(True)
            self._fallback_label.setStyleSheet(
                "color: #64748b; padding: 16px; background: #f8fafc; border-radius: 6px;"
            )
            self._layout.addWidget(self._fallback_label)
        self._fallback_label.setText(f"公式预览暂不可用：{reason}")

    def _load_initial_html(self) -> None:
        if self._root_obj is None or self._html_loaded:
            return
        self._html_loaded = True
        QMetaObject.invokeMethod(
            self._root_obj,
            "loadHtmlContent",
            Q_ARG("QVariant", self._html_content),
        )

    def _on_page_ready(self) -> None:
        self._ready = True
        self._run_render(self._pending_tex, self._pending_display)

    def _on_load_failed(self, err: str) -> None:
        self._ready = False
        self._init_fallback(f"Edge WebView2 渲染失败（{err}）")

    def set_latex(self, tex: str, display_mode: bool = True) -> None:
        self._pending_tex = tex or ""
        self._pending_display = display_mode
        if self._root_obj is not None and self._ready:
            self._run_render(self._pending_tex, self._pending_display)

    def _run_render(self, tex: str, display_mode: bool) -> None:
        if self._root_obj is None:
            return
        js = f"window.__renderLatex({json.dumps(tex)}, {'true' if display_mode else 'false'});"
        QMetaObject.invokeMethod(
            self._root_obj,
            "evalJs",
            Q_ARG("QVariant", js),
        )

    def cleanup(self) -> None:
        """退出应用前主动释放 Edge WebView2 视图，避免子进程持有文件句柄。"""
        self._ready = False
        self._root_obj = None
        if self._view is not None:
            try:
                self._view.setSource(QUrl())
                self._view.close()
                self._view.deleteLater()
            except Exception:
                pass
            self._view = None
