"""基于 Windows 原生 Edge WebView2 + 本地离线 KaTeX 的 LaTeX 实时渲染预览组件。

采用两阶段加载架构（轻量探针握手 -> 确认 Controller 已就绪后再 NavigateToString 加载完整 KaTeX），
并配备看门狗超时重试、Qt 底层诊断日志捕获与零白屏降级面板（支持一键系统浏览器离线预览）。
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Q_ARG, QMetaObject, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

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

_WEBVIEW2_CLIENT_GUIDS: tuple[str, ...] = (
    "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",  # Evergreen WebView2 Runtime
    "{56EB18F8-B008-4CBD-B6D2-8C97FE7E9062}",  # Edge Stable 通道
)
_WEBVIEW2_DOWNLOAD_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
_HTML_CACHE: dict[Path, str] = {}

_DIAG_LOCK = threading.Lock()
_RECENT_QT_WARNINGS: list[str] = []

# 极简第一阶段探针文档（<300 字节）：确保即便在冷启动期触发 Qt data: URL 暂存路径也不会超长失败
_PROBE_HTML = (
    "<!DOCTYPE html><html><head><meta charset='utf-8'></head>"
    "<body style='margin:0;background:#ffffff;color:#94a3b8;font:13px \"Segoe UI\",sans-serif;"
    "display:flex;align-items:center;justify-content:center;height:100vh;'>"
    "<div id='probe'>正在初始化公式渲染引擎...</div>"
    "<script>window.__formulaProbe = true;</script></body></html>"
)


def append_preview_log(tag: str, message: str) -> None:
    """线程安全地将预览与 Qt 底层诊断信息写入 preview.log（不记录用户公式或敏感信息）。"""
    clean = (message or "").strip()
    if not clean:
        return
    with _DIAG_LOCK:
        if tag in ("QT_WARN", "QT_CRIT", "QT_FATAL", "ERR", "TIMEOUT"):
            _RECENT_QT_WARNINGS.append(f"[{tag}] {clean}")
            if len(_RECENT_QT_WARNINGS) > 20:
                del _RECENT_QT_WARNINGS[:-20]
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return
        try:
            log_dir = get_default_data_dir() / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with (log_dir / "preview.log").open("a", encoding="utf-8") as fp:
                fp.write(f"[{stamp}] [{tag}] {clean}\n")
        except OSError:
            pass


def get_recent_qt_diagnostics(limit: int = 4) -> list[str]:
    with _DIAG_LOCK:
        return list(_RECENT_QT_WARNINGS[-limit:])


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


def detect_edge_webview2_version() -> str:
    """尝试从注册表读取系统已安装的 Edge WebView2 Runtime 版本（空字符串表示未在常规键值中找到）。"""
    if sys.platform != "win32":
        return ""
    try:
        import winreg
    except ImportError:
        return ""

    for guid in _WEBVIEW2_CLIENT_GUIDS:
        reg_paths = (
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{guid}"),
        )
        for hive, subkey in reg_paths:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    ver, _ = winreg.QueryValueEx(key, "pv")
                    ver_s = str(ver or "").strip()
                    if ver_s and ver_s != "0.0.0.0":
                        return ver_s
            except OSError:
                continue
    return ""


def has_edge_webview2_runtime() -> bool:
    """兼容旧接口：检测常规注册表通道是否安装了 Microsoft Edge WebView2 Runtime。"""
    return bool(detect_edge_webview2_version())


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
    window.__katexHostReady = (typeof katex !== "undefined");
    window.__renderLatex = function(tex, displayMode) {{
      const el = document.getElementById("math");
      if (!tex || !tex.trim()) {{
        el.className = "placeholder";
        el.textContent = "识别结果将在此实时渲染预览";
        return {{ ok: true, empty: true }};
      }}
      if (typeof katex === "undefined") {{
        el.className = "error-box";
        el.textContent = "未加载到本地 KaTeX 资源，请检查 assets/katex 目录。";
        return {{ ok: false, error: "katex undefined" }};
      }}
      try {{
        el.className = "";
        katex.render(tex, el, {{
          displayMode: !!displayMode,
          throwOnError: true,
          strict: "ignore",
          trust: false
        }});
        return {{ ok: true, count: el.querySelectorAll(".katex").length }};
      }} catch (err) {{
        const msg = err && err.message ? err.message : String(err);
        el.className = "error-box";
        el.textContent = "LaTeX 语法错误：" + msg;
        return {{ ok: true, syntaxError: msg }};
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
        m_woff2 = re.search(r"""url\(\s*['"]?(?:\./)?(fonts/[^)'"]+\.woff2)['"]?\s*\)""", block)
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
    utf8_len = len(html.encode("utf-8"))
    if utf8_len >= 1_900_000:
        append_preview_log("ERR", f"Generated KaTeX HTML too large for NavigateToString: {utf8_len} bytes")
    _HTML_CACHE[resolved] = html
    return html


def export_formula_preview_html(
    katex_dir: Path,
    tex: str,
    display_mode: bool = True,
    dest_file: Path | None = None,
) -> Path:
    """生成可供系统默认浏览器直接离线打开的公式预览 HTML（零网络依赖兜底）。"""
    base_html = build_self_contained_katex_html(katex_dir)
    # 转义 < 和 >，防止公式文本中包含 </script> 提前闭合脚本标签导致注入
    safe_tex = json.dumps(tex or "").replace("<", r"\u003c").replace(">", r"\u003e")
    boot_script = (
        f"<script>window.addEventListener('DOMContentLoaded', function() {{"
        f"window.__renderLatex({safe_tex}, {'true' if display_mode else 'false'});"
        f"}});</script></body>"
    )
    full_html = base_html.replace("</body>", boot_script, 1)
    out = dest_file or (get_default_data_dir() / "preview_fallback.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(full_html, encoding="utf-8")
    return out


class LatexPreviewWidget(QWidget):
    """基于 Edge WebView2 两阶段加载封装的离线 KaTeX 渲染器（带看门狗、重试与浏览器兜底）。"""

    _STAGE_INIT = "init"
    _STAGE_PROBE = "probe"
    _STAGE_KATEX = "katex"
    _STAGE_READY = "ready"
    _STAGE_FALLBACK = "fallback"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stage = self._STAGE_INIT
        self._ready = False
        self._pending_tex = ""
        self._pending_display = True
        self._view: QQuickView | None = None
        self._container: QWidget | None = None
        self._root_obj = None
        self._html_content = ""
        self._katex_dir = resolve_katex_dir()
        self._qml_path = resolve_preview_qml()
        self._generation = 0
        self._req_seq = 0
        self._pending_reqs: dict[int, tuple[int, str]] = {}
        self._retry_count = 0
        self._max_retries = 1
        self._boot_scheduled = False
        self._cleaned_up = False

        # 顶层堆叠布局：0 = 初始化状态 / 降级诊断面板；1 = Edge WebView2 原生容器
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)

        self._status_page = QWidget(self)
        sp_layout = QVBoxLayout(self._status_page)
        sp_layout.setContentsMargins(16, 12, 16, 12)
        sp_layout.setSpacing(8)
        sp_layout.addStretch(1)

        self._fallback_label = QLabel("正在初始化公式预览引擎...", self._status_page)
        self._fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._fallback_label.setWordWrap(True)
        self._fallback_label.setStyleSheet("color: #64748b; font-size: 13px; line-height: 1.5;")
        sp_layout.addWidget(self._fallback_label)

        self._action_row = QWidget(self._status_page)
        ar_layout = QHBoxLayout(self._action_row)
        ar_layout.setContentsMargins(0, 4, 0, 0)
        ar_layout.setSpacing(8)
        ar_layout.addStretch(1)

        self._retry_btn = QPushButton("重试内嵌预览", self._action_row)
        self._retry_btn.clicked.connect(self.reload_preview)
        ar_layout.addWidget(self._retry_btn)

        self._browser_btn = QPushButton("用浏览器离线预览", self._action_row)
        self._browser_btn.clicked.connect(self._open_in_external_browser)
        ar_layout.addWidget(self._browser_btn)

        self._download_rt_btn = QPushButton("下载 WebView2 运行时", self._action_row)
        self._download_rt_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(_WEBVIEW2_DOWNLOAD_URL))
        )
        ar_layout.addWidget(self._download_rt_btn)
        ar_layout.addStretch(1)

        self._action_row.setVisible(False)
        sp_layout.addWidget(self._action_row)
        sp_layout.addStretch(1)

        self._stack.addWidget(self._status_page)
        self._stack.setCurrentWidget(self._status_page)

        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.timeout.connect(self._on_watchdog_timeout)

        self._setup_webview()

    def _setup_webview(self) -> None:
        self._generation += 1
        self._ready = False
        self._boot_scheduled = False
        self._pending_reqs.clear()
        self._watchdog.stop()
        self._destroy_webview_only()

        has_assets = (
            (self._katex_dir / "katex.min.js").exists()
            and (self._katex_dir / "katex.min.css").exists()
        )
        is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

        if not has_assets:
            self._enter_fallback(f"缺少离线 KaTeX 文件（{self._katex_dir}）")
            return
        if not self._qml_path.is_file():
            self._enter_fallback(f"缺少预览视图配置（{self._qml_path}）")
            return
        if not HAS_QTWEBVIEW:
            detail = f"（{_QTWEBVIEW_IMPORT_ERROR}）" if _QTWEBVIEW_IMPORT_ERROR else ""
            self._enter_fallback(f"QtWebView 模块不可用{detail}")
            return
        if is_offscreen:
            self._enter_fallback("当前为无头测试模式，跳过 Edge WebView2 预览", log=False)
            return

        rt_ver = detect_edge_webview2_version()
        append_preview_log(
            "INFO",
            f"Init preview gen={self._generation} rt_reg={rt_ver or 'not-found-in-reg'} "
            f"plugin={os.environ.get('QT_WEBVIEW_PLUGIN', '')} "
            f"udf={os.environ.get('WEBVIEW2_USER_DATA_FOLDER', '')}",
        )

        try:
            self._html_content = build_self_contained_katex_html(self._katex_dir)
            view = QQuickView()
            view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
            view.sceneGraphError.connect(self._on_scene_graph_error)
            view.setSource(QUrl.fromLocalFile(str(self._qml_path.resolve())))

            if view.status() != QQuickView.Status.Ready or view.rootObject() is None:
                errs = "; ".join(e.toString() for e in view.errors())
                view.deleteLater()
                self._enter_fallback(f"Edge WebView2 视图初始化失败（{errs or '未知原因'}）")
                return

            self._view = view
            self._root_obj = view.rootObject()
            gen = self._generation
            queued = Qt.ConnectionType.QueuedConnection
            # 必须使用队列连接：避免在 QML 信号处理栈内同步销毁视图触发 Qt Fatal 崩溃
            self._root_obj.pageReady.connect(
                lambda u="", g=gen: self._on_page_ready(u, g), queued
            )
            self._root_obj.loadFailed.connect(
                lambda err="", g=gen: self._on_load_failed(err, g), queued
            )
            self._root_obj.jsResult.connect(self._on_js_result, queued)

            self._container = QWidget.createWindowContainer(view, self)
            self._stack.addWidget(self._container)
            # 先保持 _container 挂载并在当前页显示（触发原生 HWND 创建与几何同步），若超时再切回诊断页
            self._stack.setCurrentWidget(self._container)
            self._stage = self._STAGE_INIT
            if self.isVisible():
                self._schedule_probe_boot()
        except Exception as exc:
            self._enter_fallback(f"Edge WebView2 初始化异常（{exc}）")

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if not self._cleaned_up and self._view is not None and self._stage == self._STAGE_INIT:
            self._schedule_probe_boot()

    def _schedule_probe_boot(self) -> None:
        if self._boot_scheduled or self._root_obj is None:
            return
        self._boot_scheduled = True
        gen = self._generation
        QTimer.singleShot(120, lambda: self._start_probe(gen))

    def _start_probe(self, gen: int) -> None:
        if self._cleaned_up or gen != self._generation or self._root_obj is None:
            return
        self._stage = self._STAGE_PROBE
        append_preview_log(
            "INFO",
            f"Stage 1 probe load gen={gen} widget={self.width()}x{self.height()}",
        )
        try:
            ok = QMetaObject.invokeMethod(
                self._root_obj,
                "loadHtmlContent",
                Q_ARG("QVariant", _PROBE_HTML),
            )
            if not ok:
                self._enter_fallback("无法调用 QML loadHtmlContent（可能是旧版 preview.qml 残留）")
                return
        except Exception as exc:
            self._enter_fallback(f"调用探针页面失败：{exc}")
            return
        # 看门狗：8 秒内若未收到探针就绪回执，自动重试或切入诊断降级（彻底杜绝永久白屏）
        self._watchdog.start(8000)

    def _invoke_js(self, kind: str, code: str) -> bool:
        if self._root_obj is None or self._cleaned_up:
            return False
        self._req_seq += 1
        req_id = self._req_seq
        self._pending_reqs[req_id] = (self._generation, kind)
        try:
            ok = QMetaObject.invokeMethod(
                self._root_obj,
                "evalJs",
                Q_ARG("QVariant", req_id),
                Q_ARG("QVariant", code),
            )
            if not ok:
                self._pending_reqs.pop(req_id, None)
                return False
            return True
        except Exception as exc:
            self._pending_reqs.pop(req_id, None)
            append_preview_log("ERR", f"evalJs invoke error ({kind}): {exc}")
            return False

    def _on_page_ready(self, _url: str, gen: int | None = None) -> None:
        if self._cleaned_up or self._root_obj is None:
            return
        if gen is not None and gen != self._generation:
            return
        if self._stage == self._STAGE_PROBE:
            # 第一阶段页面加载完成，通过 JS 回执验证 WebView2 Controller 与脚本引擎已真正激活
            if not self._invoke_js("probe", "Boolean(window.__formulaProbe)"):
                self._enter_fallback("探针 JS 校验调用失败")
            else:
                self._watchdog.start(4000)
        elif self._stage == self._STAGE_KATEX:
            # 第二阶段完整 KaTeX 文档加载完成，确认 window.katex 与 __renderLatex 就绪
            check_js = (
                "({katex: typeof window.katex !== 'undefined', "
                "render: typeof window.__renderLatex === 'function'})"
            )
            if not self._invoke_js("katex_check", check_js):
                self._enter_fallback("KaTeX 引擎校验调用失败")
            else:
                self._watchdog.start(4000)

    def _on_js_result(self, req_id: int, payload_str: str) -> None:
        entry = self._pending_reqs.pop(req_id, None)
        if entry is None or self._cleaned_up:
            return
        gen, kind = entry
        if gen != self._generation or self._root_obj is None:
            return

        try:
            parsed = json.loads(payload_str)
            ok = bool(parsed.get("ok"))
            value = parsed.get("value")
        except Exception:
            ok = False
            value = None

        if kind == "probe":
            if ok and value is True:
                append_preview_log("INFO", f"Stage 1 probe confirmed gen={gen}; loading KaTeX HTML")
                self._stage = self._STAGE_KATEX
                try:
                    invoked = QMetaObject.invokeMethod(
                        self._root_obj,
                        "loadHtmlContent",
                        Q_ARG("QVariant", self._html_content),
                    )
                    if not invoked:
                        self._enter_fallback("加载完整 KaTeX 页面调用失败")
                        return
                    self._watchdog.start(6000)
                except Exception as exc:
                    self._enter_fallback(f"加载完整 KaTeX 页面异常：{exc}")
            else:
                append_preview_log("ERR", f"Stage 1 probe JS returned unexpected: {payload_str}")
        elif kind == "katex_check":
            if ok and isinstance(value, dict) and value.get("katex") and value.get("render"):
                self._watchdog.stop()
                self._stage = self._STAGE_READY
                self._ready = True
                self._retry_count = 0
                if self._container is not None:
                    self._stack.setCurrentWidget(self._container)
                append_preview_log("INFO", f"Stage 2 KaTeX ready gen={gen}")
                self._run_render(self._pending_tex, self._pending_display)
            else:
                append_preview_log("ERR", f"KaTeX check failed: {payload_str}")
                self._enter_fallback("KaTeX 渲染脚本未正确加载，可点击「重试内嵌预览」或使用浏览器预览。")

    def _on_load_failed(self, err: str, gen: int | None = None) -> None:
        if self._cleaned_up:
            return
        if gen is not None and gen != self._generation:
            return
        append_preview_log("ERR", f"WebView loadFailed stage={self._stage}: {err}")
        self._watchdog.stop()
        self._enter_fallback(f"Edge WebView2 加载失败（{err}）")

    def _on_scene_graph_error(self, _error, message: str) -> None:
        if self._cleaned_up:
            return
        append_preview_log("ERR", f"QtQuick sceneGraphError: {message}")
        self._watchdog.stop()
        self._enter_fallback(f"显卡图形渲染初始化失败（{message}）")

    def _on_watchdog_timeout(self) -> None:
        if self._cleaned_up or self._ready:
            return
        append_preview_log(
            "TIMEOUT",
            f"Watchdog timeout stage={self._stage} retry={self._retry_count} "
            f"visible={self.isVisible()} size={self.width()}x{self.height()}",
        )
        if self._retry_count < self._max_retries:
            self._retry_count += 1
            self._setup_webview()
            return

        rt_ver = detect_edge_webview2_version()
        qt_diags = get_recent_qt_diagnostics(limit=3)
        if not rt_ver:
            hint = "未检测到 Microsoft Edge WebView2 Runtime（或版本不兼容），请点击下方按钮安装微软官方运行时，或直接点击「用浏览器离线预览」。"
        else:
            hint = (
                f"Edge WebView2 预览初始化超时（检测到版本 {rt_ver}，可能是版本过旧、显卡驱动受限或安全软件拦截了 WebView2 子进程）。"
            )
        if qt_diags:
            hint += "\n底层日志：" + " | ".join(qt_diags)
        self._enter_fallback(hint)

    def _enter_fallback(self, reason: str, *, log: bool = True) -> None:
        self._watchdog.stop()
        self._stage = self._STAGE_FALLBACK
        self._ready = False
        if log:
            append_preview_log("FALLBACK", reason)
        self._destroy_webview_only()
        self._fallback_label.setText(f"公式内嵌预览暂不可用：\n{reason}")
        self._action_row.setVisible(
            os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
        )
        self._stack.setCurrentWidget(self._status_page)

    def _destroy_webview_only(self) -> None:
        self._root_obj = None
        if self._view is not None:
            try:
                self._view.close()
                self._view.deleteLater()
            except Exception:
                pass
            self._view = None
        if self._container is not None:
            try:
                self._container.hide()
                self._stack.removeWidget(self._container)
                self._container.deleteLater()
            except Exception:
                pass
            self._container = None

    def reload_preview(self) -> None:
        """手动重试初始化内嵌 Edge WebView2 预览。"""
        if self._cleaned_up:
            return
        self._retry_count = 0
        self._action_row.setVisible(False)
        self._fallback_label.setText("正在重新初始化公式预览引擎...")
        self._stack.setCurrentWidget(self._status_page)
        self._setup_webview()

    def check_health_after_restore(self) -> None:
        """主窗口从截图隐藏或托盘恢复后检查原生容器是否仍正常。"""
        if self._cleaned_up or self._stage == self._STAGE_FALLBACK:
            return
        if self._stage == self._STAGE_INIT and self._view is not None:
            self._schedule_probe_boot()
        elif self._ready and self._pending_tex:
            self._run_render(self._pending_tex, self._pending_display)

    def _open_in_external_browser(self) -> None:
        try:
            html_file = export_formula_preview_html(
                self._katex_dir,
                self._pending_tex,
                display_mode=self._pending_display,
            )
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(html_file.resolve())))
        except Exception as exc:
            append_preview_log("ERR", f"External browser preview failed: {exc}")

    def set_latex(self, tex: str, display_mode: bool = True) -> None:
        self._pending_tex = tex or ""
        self._pending_display = display_mode
        if self._root_obj is not None and self._ready:
            self._run_render(self._pending_tex, self._pending_display)

    def _run_render(self, tex: str, display_mode: bool) -> None:
        if self._root_obj is None:
            return
        js = f"window.__renderLatex({json.dumps(tex)}, {'true' if display_mode else 'false'})"
        self._invoke_js("render", js)

    def cleanup(self) -> None:
        """退出应用前主动取消定时器并释放 Edge WebView2 视图，避免子进程持有文件句柄。"""
        self._cleaned_up = True
        self._ready = False
        self._watchdog.stop()
        self._pending_reqs.clear()
        self._destroy_webview_only()
