"""基于 Qt 内置 QJSEngine + 离线 MathJax (TeX → SVG) + QtSvg 的纯原生公式渲染预览组件。

完全摆脱 Edge WebView2、浏览器子进程与显卡 D3D/DirectComposition 窗口合成，
在所有 Windows 电脑上均走与普通图片相同的 Qt 原生 2D 矢量绘制管线，彻底根治白屏问题。
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtQml import QJSEngine
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QScrollArea,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from .storage import get_resource_roots

_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')
_WIDTH_ATTR_RE = re.compile(r'width="[^"]+"')
_HEIGHT_ATTR_RE = re.compile(r'height="[^"]+"')
_FONT_FAMILY_SERIF_RE = re.compile(r'font-family="serif"')
_SCALE_RE = re.compile(r"scale\(\s*([-+0-9.eE]+)(?:[\s,]+([-+0-9.eE]+))?\s*\)")
_TRANSLATE_RE = re.compile(r"translate\(\s*([-+0-9.eE]+)(?:[\s,]+([-+0-9.eE]+))?\s*\)")
_PATH_TOKEN_RE = re.compile(
    r"[MLHVQTCSZmlhvqtcsz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
)


def _transform_and_clamp_path(
    d: str,
    *,
    sx: float,
    sy: float,
    vx: float,
    vy: float,
    vw: float,
    vh: float,
    tx: float,
    ty: float,
) -> str:
    """将 MathJax 拉伸符号的 path 坐标按 scale 缩放、裁剪到嵌套 viewBox 并平移到父坐标系。"""
    tokens = _PATH_TOKEN_RE.findall(d or "")
    out: list[str] = []
    i = 0
    cmd = ""
    x_min, x_max = vx, vx + vw
    y_min, y_max = vy, vy + vh

    def _mx(val: float) -> str:
        v = val * sx
        if v < x_min:
            v = x_min
        elif v > x_max:
            v = x_max
        return f"{v + tx:g}"

    def _my(val: float) -> str:
        v = val * sy
        if v < y_min:
            v = y_min
        elif v > y_max:
            v = y_max
        return f"{v + ty:g}"

    try:
        while i < len(tokens):
            tok = tokens[i]
            if tok.isalpha():
                cmd = tok
                i += 1
                if cmd in ("Z", "z"):
                    out.append(cmd)
                continue

            if cmd in ("M", "L", "T"):
                out.append(f"{cmd}{_mx(float(tokens[i]))} {_my(float(tokens[i + 1]))}")
                i += 2
                if cmd == "M":
                    cmd = "L"
            elif cmd == "H":
                out.append(f"H{_mx(float(tokens[i]))}")
                i += 1
            elif cmd == "V":
                out.append(f"V{_my(float(tokens[i]))}")
                i += 1
            elif cmd in ("Q", "S"):
                out.append(
                    f"{cmd}{_mx(float(tokens[i]))} {_my(float(tokens[i + 1]))} "
                    f"{_mx(float(tokens[i + 2]))} {_my(float(tokens[i + 3]))}"
                )
                i += 4
            elif cmd == "C":
                out.append(
                    f"C{_mx(float(tokens[i]))} {_my(float(tokens[i + 1]))} "
                    f"{_mx(float(tokens[i + 2]))} {_my(float(tokens[i + 3]))} "
                    f"{_mx(float(tokens[i + 4]))} {_my(float(tokens[i + 5]))}"
                )
                i += 6
            else:
                return ""
    except (IndexError, ValueError):
        return ""
    return "".join(out)


def _flatten_nested_svgs(svg_str: str) -> str:
    """拍平 MathJax 在高根号/大括号/长箭头等拉伸符号中生成的嵌套 <svg>，兼容 QtSvg Tiny 1.2。"""
    if svg_str.count("<svg") <= 1:
        return svg_str
    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
        root = ET.fromstring(svg_str)
    except ET.ParseError:
        return svg_str

    ns = "{http://www.w3.org/2000/svg}"

    def _walk(parent: ET.Element) -> None:
        for idx, child in enumerate(list(parent)):
            if child.tag in (f"{ns}svg", "svg"):
                try:
                    x = float(child.attrib.get("x", "0") or 0)
                    y = float(child.attrib.get("y", "0") or 0)
                    w = float(child.attrib.get("width", "0") or 0)
                    h = float(child.attrib.get("height", "0") or 0)
                    vb_parts = [float(v) for v in (child.attrib.get("viewBox", "") or "").split()]
                except ValueError:
                    vb_parts = []
                    x = y = w = h = 0.0

                sub_elems = list(child)
                if len(vb_parts) == 4 and vb_parts[2] > 0 and vb_parts[3] > 0 and w > 0 and h > 0:
                    vx, vy, vw, vh = vb_parts
                    sx_vb = w / vw
                    sy_vb = h / vh
                    tx = x - vx * sx_vb
                    ty = y - vy * sy_vb

                    rewritten = ET.Element(f"{ns}g")
                    can_clamp = (
                        len(sub_elems) > 0
                        and abs(sx_vb - 1.0) < 1e-3
                        and abs(sy_vb - 1.0) < 1e-3
                    )
                    if can_clamp:
                        for sub in sub_elems:
                            if sub.tag not in (f"{ns}path", "path"):
                                can_clamp = False
                                break
                            tf = (sub.attrib.get("transform") or "").strip()
                            psx, psy = 1.0, 1.0
                            if tf:
                                m_sc = _SCALE_RE.fullmatch(tf)
                                if not m_sc:
                                    can_clamp = False
                                    break
                                psx = float(m_sc.group(1))
                                psy = float(m_sc.group(2)) if m_sc.group(2) is not None else psx
                            new_d = _transform_and_clamp_path(
                                sub.attrib.get("d", ""),
                                sx=psx,
                                sy=psy,
                                vx=vx,
                                vy=vy,
                                vw=vw,
                                vh=vh,
                                tx=tx,
                                ty=ty,
                            )
                            if not new_d:
                                can_clamp = False
                                break
                            new_attr = {
                                k: v for k, v in sub.attrib.items() if k not in ("d", "transform")
                            }
                            new_attr["d"] = new_d
                            ET.SubElement(rewritten, f"{ns}path", new_attr)

                    if can_clamp:
                        parent[idx] = rewritten
                    else:
                        t_str = f"translate({tx:g},{ty:g})"
                        if abs(sx_vb - 1.0) > 1e-4 or abs(sy_vb - 1.0) > 1e-4:
                            t_str += f" scale({sx_vb:g},{sy_vb:g})"
                        g = ET.Element(f"{ns}g", {"transform": t_str})
                        for sub in sub_elems:
                            g.append(sub)
                        parent[idx] = g
                        _walk(g)
                else:
                    g = ET.Element(f"{ns}g")
                    for sub in sub_elems:
                        g.append(sub)
                    parent[idx] = g
                    _walk(g)
            else:
                _walk(child)

    def _merge_sqrt_bars(node: ET.Element) -> None:
        """将高根号中 E001 拐角与右侧顶梁 <rect> 合并为单一闭合 <path>，消除接缝与上下双线重影。"""
        for g in node.iter(f"{ns}g"):
            if g.attrib.get("data-mml-node") not in ("msqrt", "mroot"):
                continue
            bar_rect = next((c for c in g if c.tag == f"{ns}rect"), None)
            if bar_rect is None:
                continue
            mo_group = None
            e001 = None
            for child in g:
                if child.tag == f"{ns}g" and child.attrib.get("data-mml-node") == "mo":
                    found = next(
                        (p for p in child if p.tag == f"{ns}path" and p.attrib.get("data-c") == "E001"),
                        None,
                    )
                    if found is not None:
                        mo_group = child
                        e001 = found
                        break
            if mo_group is None or e001 is None:
                continue
            try:
                rx = float(bar_rect.attrib.get("x", "0"))
                rw = float(bar_rect.attrib.get("width", "0"))
            except ValueError:
                continue
            if rw <= 0:
                continue
            mo_dx = 0.0
            m_tr = _TRANSLATE_RE.search(mo_group.attrib.get("transform", ""))
            if m_tr:
                try:
                    mo_dx = float(m_tr.group(1))
                except ValueError:
                    mo_dx = 0.0
            right_x = rx + rw - mo_dx
            if right_x <= 750:
                continue
            # 统一拐角与横梁厚度为 45 单位并合并为单一闭合路径（无缝、无重叠）
            e001.attrib["d"] = (
                f"M702 589Q706 601 718 605H{right_x:g}V560H742V0"
                "Q734 -14 724 -14H720Q708 -14 702 0V589Z"
            )
            g.remove(bar_rect)

    _walk(root)
    _merge_sqrt_bars(root)
    return ET.tostring(root, encoding="unicode")


def resolve_mathjax_bundle() -> Path:
    """定位离线单文件 MathJax TeX→SVG 引擎脚本（兼容开发模式与 PyInstaller 打包模式）。"""
    candidates = [root / "assets" / "mathjax" / "tex-svg-lite.js" for root in get_resource_roots()]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def normalize_mathjax_svg(
    svg_str: str,
    *,
    color: str = "#0f172a",
    display_mode: bool = True,
) -> tuple[str, float, float]:
    """规范化 MathJax 输出的 SVG 字符串，使其与 QtSvg 完全兼容并返回逻辑像素宽高。"""
    s = (svg_str or "").replace("currentColor", color)
    if "xlink:href" in s and "xmlns:xlink" not in s:
        s = s.replace("<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)
    # 替换 MathJax 默认兜底 serif 字体，确保 \text{中文} 在 Windows 下清晰渲染
    s = _FONT_FAMILY_SERIF_RE.sub('font-family="Microsoft YaHei UI, SimSun, serif"', s)
    # 拍平高根号/大括号/长箭头等拉伸符号的嵌套 <svg>，彻底修复 QtSvg 断线问题
    s = _flatten_nested_svgs(s)

    # MathJax SVG 坐标单位约 1000 单位 = 1em；换算为舒适清晰的逻辑像素尺寸
    unit_scale = 0.025 if display_mode else 0.022
    px_w = 0.0
    px_h = 0.0
    m_vb = _VIEWBOX_RE.search(s)
    if m_vb:
        parts = m_vb.group(1).split()
        if len(parts) == 4:
            try:
                vb_w = float(parts[2])
                vb_h = float(parts[3])
                if vb_w > 0 and vb_h > 0:
                    px_w = max(1.0, vb_w * unit_scale)
                    px_h = max(1.0, vb_h * unit_scale)
                    s = _WIDTH_ATTR_RE.sub(f'width="{px_w:.2f}px"', s, count=1)
                    s = _HEIGHT_ATTR_RE.sub(f'height="{px_h:.2f}px"', s, count=1)
            except ValueError:
                pass
    return s, px_w, px_h


@dataclass(frozen=True)
class SvgRenderResult:
    ok: bool
    empty: bool = False
    svg: str = ""
    width: float = 0.0
    height: float = 0.0
    error: str = ""


class _MathJaxSvgEngine:
    """进程内复用的轻量离线 MathJax QJSEngine（仅在 Qt 主线程调用）。"""

    def __init__(self, bundle_path: Path | None = None, cache_size: int = 64) -> None:
        self._bundle_path = bundle_path or resolve_mathjax_bundle()
        self._cache_size = max(8, cache_size)
        self._cache: OrderedDict[tuple[str, bool], SvgRenderResult] = OrderedDict()
        self._engine: QJSEngine | None = None
        self._init_error: str = ""

    def ensure_loaded(self) -> bool:
        if self._engine is not None:
            return True
        if self._init_error:
            return False
        if not self._bundle_path.is_file():
            self._init_error = f"缺少离线公式渲染引擎文件（{self._bundle_path}）"
            return False
        try:
            engine = QJSEngine()
            source = self._bundle_path.read_text(encoding="utf-8")
            eval_res = engine.evaluate(source, str(self._bundle_path))
            if eval_res.isError():
                line_no = eval_res.property("lineNumber").toInt()
                self._init_error = f"离线公式渲染引擎脚本加载失败（第 {line_no} 行）：{eval_res.toString()}"
                return False
            if not engine.globalObject().property("__renderTexToSvg").isCallable():
                self._init_error = "离线公式渲染引擎缺少 __renderTexToSvg 入口"
                return False
            self._engine = engine
            return True
        except Exception as exc:
            self._init_error = f"初始化离线公式渲染引擎异常：{exc}"
            return False

    @property
    def init_error(self) -> str:
        return self._init_error

    def render(self, tex: str, display_mode: bool = True) -> SvgRenderResult:
        cleaned = (tex or "").strip()
        if not cleaned:
            return SvgRenderResult(ok=True, empty=True)

        key = (cleaned, bool(display_mode))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        if not self.ensure_loaded() or self._engine is None:
            return SvgRenderResult(ok=False, error=self._init_error or "公式渲染引擎未就绪")

        # 使用 ASCII 转义后的 JSON 字面量调用，彻底规避 Shiboken 传递中文字符串异常
        call_js = (
            f"__renderTexToSvg({json.dumps(cleaned, ensure_ascii=True)}, "
            f"{'true' if display_mode else 'false'})"
        )
        try:
            out = self._engine.evaluate(call_js)
            if out.isError():
                return SvgRenderResult(ok=False, error=f"公式渲染执行错误：{out.toString()}")
            payload = json.loads(out.toString())
        except Exception as exc:
            return SvgRenderResult(ok=False, error=f"公式渲染结果解析失败：{exc}")

        if not isinstance(payload, dict):
            return SvgRenderResult(ok=False, error="公式渲染返回了无效的数据结构")
        if not payload.get("ok"):
            return SvgRenderResult(ok=False, error=str(payload.get("error") or "LaTeX 语法错误"))
        if payload.get("empty"):
            return SvgRenderResult(ok=True, empty=True)

        raw_svg = str(payload.get("svg") or "")
        norm_svg, w, h = normalize_mathjax_svg(raw_svg, display_mode=display_mode)
        result = SvgRenderResult(ok=True, empty=False, svg=norm_svg, width=w, height=h)

        self._cache[key] = result
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result


_SHARED_ENGINE: _MathJaxSvgEngine | None = None


def get_shared_mathjax_engine() -> _MathJaxSvgEngine:
    global _SHARED_ENGINE
    if _SHARED_ENGINE is None:
        _SHARED_ENGINE = _MathJaxSvgEngine()
    return _SHARED_ENGINE


def render_latex_to_svg(tex: str, display_mode: bool = True) -> SvgRenderResult:
    """将 LaTeX 字符串离线渲染为 QtSvg 兼容的 SVG 数据与逻辑尺寸。"""
    return get_shared_mathjax_engine().render(tex, display_mode=display_mode)


class _SvgFormulaCanvas(QWidget):
    """使用 QSvgRenderer 直接进行纯矢量绘制的画布，任意 DPI 下均保持锐利清晰。"""

    _PAD_X = 20
    _PAD_Y = 14
    _MIN_AUTO_SCALE = 0.72

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._renderer = QSvgRenderer(self)
        self._nat_w = 0.0
        self._nat_h = 0.0
        self._has_svg = False
        self._viewport_size = QSize(320, 120)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor("#ffffff"))
        self.setPalette(pal)

    def set_svg(self, svg_text: str, nat_w: float, nat_h: float) -> bool:
        data = QByteArray(svg_text.encode("utf-8"))
        ok = self._renderer.load(data) and self._renderer.isValid()
        self._has_svg = ok
        if ok:
            if nat_w <= 0 or nat_h <= 0:
                ds = self._renderer.defaultSize()
                nat_w = float(max(1, ds.width()))
                nat_h = float(max(1, ds.height()))
            self._nat_w = nat_w
            self._nat_h = nat_h
        else:
            self._nat_w = 0.0
            self._nat_h = 0.0
        self._update_canvas_geometry()
        self.update()
        return ok

    def clear_svg(self) -> None:
        self._has_svg = False
        self._nat_w = 0.0
        self._nat_h = 0.0
        self._update_canvas_geometry()
        self.update()

    def set_viewport_size(self, size: QSize) -> None:
        self._viewport_size = size
        self._update_canvas_geometry()

    def _compute_draw_size(self) -> tuple[float, float]:
        if not self._has_svg or self._nat_w <= 0 or self._nat_h <= 0:
            return 0.0, 0.0
        avail_w = max(120.0, float(self._viewport_size.width() - self._PAD_X * 2))
        avail_h = max(60.0, float(self._viewport_size.height() - self._PAD_Y * 2))

        scale = 1.0
        # 公式略宽于视口时柔和缩小以尽量一屏看全；过长公式下限钳制在 0.72 并交给滚动条浏览
        if self._nat_w > avail_w:
            scale = min(scale, max(self._MIN_AUTO_SCALE, avail_w / self._nat_w))
        if self._nat_h * scale > avail_h:
            scale = min(scale, max(self._MIN_AUTO_SCALE, avail_h / self._nat_h))

        return self._nat_w * scale, self._nat_h * scale

    def _update_canvas_geometry(self) -> None:
        vw = max(120, self._viewport_size.width())
        vh = max(60, self._viewport_size.height())
        if not self._has_svg:
            self.setMinimumSize(vw, vh)
            self.resize(vw, vh)
            return
        draw_w, draw_h = self._compute_draw_size()
        target_w = max(vw, int(round(draw_w)) + self._PAD_X * 2)
        target_h = max(vh, int(round(draw_h)) + self._PAD_Y * 2)
        self.setMinimumSize(target_w, target_h)
        self.resize(target_w, target_h)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#ffffff"))
        if not self._has_svg or not self._renderer.isValid():
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        draw_w, draw_h = self._compute_draw_size()
        if draw_w <= 0 or draw_h <= 0:
            return
        x = max(float(self._PAD_X), (self.width() - draw_w) / 2.0)
        y = max(float(self._PAD_Y), (self.height() - draw_h) / 2.0)
        self._renderer.render(painter, QRectF(x, y, draw_w, draw_h))


class LatexPreviewWidget(QWidget):
    """纯原生 Qt 矢量 LaTeX 公式实时渲染预览组件（无 WebView2、无白屏、零浏览器进程）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pending_tex = ""
        self._pending_display = True
        self._cleaned_up = False

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)

        # 页面 0：空状态提示 / 语法错误卡片
        self._message_page = QWidget(self)
        self._message_page.setStyleSheet("background: #ffffff;")
        msg_layout = QVBoxLayout(self._message_page)
        msg_layout.setContentsMargins(16, 12, 16, 12)
        msg_layout.addStretch(1)

        self._message_label = QLabel("识别结果将在此实时渲染预览", self._message_page)
        self._message_label.setTextFormat(Qt.TextFormat.PlainText)
        self._message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message_label.setWordWrap(True)
        self._message_label.setStyleSheet(
            "color: #94a3b8; font-size: 14px; background: transparent; border: none;"
        )
        msg_layout.addWidget(self._message_label)
        msg_layout.addStretch(1)
        self._stack.addWidget(self._message_page)

        # 页面 1：可滚动的纯矢量 SVG 渲染区
        self._scroll = QScrollArea(self)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(False)
        self._scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._scroll.setStyleSheet("QScrollArea { background: #ffffff; border: none; }")
        self._canvas = _SvgFormulaCanvas(self._scroll)
        self._scroll.setWidget(self._canvas)
        self._stack.addWidget(self._scroll)

        self._stack.setCurrentWidget(self._message_page)

        # 启动后短暂空闲时预热一次 QJSEngine，确保首次截图识别渲染零等待
        QTimer.singleShot(80, self._warmup_engine)

    def _warmup_engine(self) -> None:
        if self._cleaned_up:
            return
        engine = get_shared_mathjax_engine()
        engine.ensure_loaded()
        if self._pending_tex:
            self._render_now()

    def _current_viewport_size(self) -> QSize:
        vp = self._scroll.viewport().size()
        if vp.width() >= 120 and vp.height() >= 60:
            return vp
        return QSize(max(120, self.width() - 4), max(60, self.height() - 4))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._canvas.set_viewport_size(self._current_viewport_size())

    def _show_placeholder(self, text: str = "识别结果将在此实时渲染预览") -> None:
        self._canvas.clear_svg()
        self._message_label.setStyleSheet(
            "color: #94a3b8; font-size: 14px; background: transparent; border: none;"
        )
        self._message_label.setText(text)
        self._stack.setCurrentWidget(self._message_page)

    def _show_error(self, message: str) -> None:
        self._canvas.clear_svg()
        self._message_label.setStyleSheet(
            "color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; "
            "border-radius: 6px; padding: 10px 14px; font-size: 13px;"
        )
        self._message_label.setText(message)
        self._stack.setCurrentWidget(self._message_page)

    def _render_now(self) -> None:
        if self._cleaned_up:
            return
        tex = (self._pending_tex or "").strip()
        if not tex:
            self._show_placeholder()
            return

        result = render_latex_to_svg(tex, display_mode=self._pending_display)
        if not result.ok:
            self._show_error(f"LaTeX 语法或渲染错误：{result.error}")
            return
        if result.empty or not result.svg:
            self._show_placeholder()
            return

        self._canvas.set_viewport_size(self._current_viewport_size())
        if not self._canvas.set_svg(result.svg, result.width, result.height):
            self._show_error("SVG 矢量图加载失败，请检查公式语法。")
            return
        self._stack.setCurrentWidget(self._scroll)

    def show_loading(self, message: str = "正在识别公式，请稍候...") -> None:
        """识别新公式进行中时立即清空旧预览，展示加载中状态，避免新图配旧公式造成误导。"""
        if self._cleaned_up:
            return
        self._pending_tex = ""
        self._canvas.clear_svg()
        self._message_label.setStyleSheet(
            "color: #2563eb; font-size: 14px; font-weight: 500; background: transparent; border: none;"
        )
        self._message_label.setText(message)
        self._stack.setCurrentWidget(self._message_page)

    def set_latex(self, tex: str, display_mode: bool = True) -> None:
        self._pending_tex = tex or ""
        self._pending_display = bool(display_mode)
        self._render_now()

    def check_health_after_restore(self) -> None:
        """兼容主窗口恢复钩子：原生 Qt 矢量控件直接触发重绘即可。"""
        if not self._cleaned_up and self._pending_tex:
            self._canvas.set_viewport_size(self._current_viewport_size())
            self._canvas.update()

    def cleanup(self) -> None:
        """退出应用前释放渲染缓存。"""
        self._cleaned_up = True
        self._canvas.clear_svg()
