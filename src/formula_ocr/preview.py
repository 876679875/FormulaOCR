"""基于本地离线 KaTeX 的 LaTeX 实时渲染预览组件。"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView

    HAS_WEBENGINE = True
except Exception:
    QWebEngineView = None  # type: ignore[assignment]
    HAS_WEBENGINE = False


from .storage import get_resource_roots


def resolve_katex_dir() -> Path:
    """定位离线 KaTeX 资源目录（兼容开发模式与 PyInstaller 打包模式）。"""
    candidates = [root / "assets" / "katex" for root in get_resource_roots()]
    for path in candidates:
        if (path / "katex.min.js").exists() and (path / "katex.min.css").exists():
            return path
    return candidates[0]


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<link rel="stylesheet" href="{katex_css}" />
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
<script src="{katex_js}"></script>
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


class LatexPreviewWidget(QWidget):
    """封装离线 KaTeX 渲染器，支持无闪烁实时更新。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ready = False
        self._pending_tex = ""
        self._pending_display = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        katex_dir = resolve_katex_dir()
        has_assets = (katex_dir / "katex.min.js").exists() and (katex_dir / "katex.min.css").exists()

        if HAS_WEBENGINE and has_assets:
            self._web = QWebEngineView(self)
            self._web.loadFinished.connect(self._on_loaded)
            base_url = QUrl.fromLocalFile(str(katex_dir.resolve()) + "/")
            html = _HTML_TEMPLATE.format(
                katex_css="katex.min.css",
                katex_js="katex.min.js",
            )
            self._web.setHtml(html, base_url)
            layout.addWidget(self._web)
            self._fallback_label = None
        else:
            self._web = None
            reason = "QtWebEngine 不可用" if not HAS_WEBENGINE else f"缺少离线 KaTeX 文件（{katex_dir}）"
            self._fallback_label = QLabel(f"公式预览暂不可用：{reason}", self)
            self._fallback_label.setWordWrap(True)
            self._fallback_label.setStyleSheet(
                "color: #64748b; padding: 16px; background: #f8fafc; border-radius: 6px;"
            )
            layout.addWidget(self._fallback_label)

    def _on_loaded(self, ok: bool) -> None:
        self._ready = bool(ok)
        if self._ready:
            self._run_render(self._pending_tex, self._pending_display)

    def set_latex(self, tex: str, display_mode: bool = True) -> None:
        self._pending_tex = tex or ""
        self._pending_display = display_mode
        if self._web is not None and self._ready:
            self._run_render(self._pending_tex, self._pending_display)

    def _run_render(self, tex: str, display_mode: bool) -> None:
        if self._web is None:
            return
        js = f"window.__renderLatex({json.dumps(tex)}, {'true' if display_mode else 'false'});"
        self._web.page().runJavaScript(js)
