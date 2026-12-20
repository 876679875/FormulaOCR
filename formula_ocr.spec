# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs
import PySide6

project_root = Path(SPECPATH)
pyside_dir = Path(PySide6.__file__).resolve().parent

# 仅收集 KaTeX 必需文件与 woff2 字体（WebView2 100% 支持 woff2，剔除冗余 ttf/woff）
katex_src = project_root / "assets" / "katex"
katex_datas = [
    (str(katex_src / "katex.min.css"), "assets/katex"),
    (str(katex_src / "katex.min.js"), "assets/katex"),
]
for font_file in (katex_src / "fonts").glob("*.woff2"):
    katex_datas.append((str(font_file), "assets/katex/fonts"))

# 模型目录 models/mfr-1.5-onnx 由安装包外置到与 FormulaOCR.exe 同级的 models/ 下
datas = [
    *katex_datas,
    (str(project_root / "assets" / "preview.qml"), "assets"),
    (str(project_root / "assets" / "app.ico"), "assets"),
    (str(project_root / "assets" / "app_icon.png"), "assets"),
]

# 强制确保打包 PySide6 原生 Edge WebView2 插件、QtWebView QML 模块及图形兼容 DLL
webview2_plugin = pyside_dir / "plugins" / "webview" / "qtwebview_webview2.dll"
if not webview2_plugin.is_file():
    raise RuntimeError(f"缺少 PySide6 Edge WebView2 插件：{webview2_plugin}")

qtwebview_qml = pyside_dir / "qml" / "QtWebView"
if not (qtwebview_qml / "qmldir").is_file():
    raise RuntimeError(f"缺少 QtWebView QML 模块：{qtwebview_qml}")

binaries = [
    *collect_dynamic_libs("onnxruntime"),
    (str(webview2_plugin), "PySide6/plugins/webview"),
]
for gfx_dll in ("d3dcompiler_47.dll", "opengl32sw.dll"):
    gfx_path = pyside_dir / gfx_dll
    if gfx_path.is_file():
        binaries.append((str(gfx_path), "PySide6"))

datas.append((str(qtwebview_qml), "PySide6/qml/QtWebView"))

hiddenimports = [
    "onnxruntime.capi._pybind_state",
    "tokenizers",
    "PySide6.QtWebView",
    "PySide6.QtQuick",
    "PySide6.QtQml",
]

excludes = [
    "tkinter",
    "unittest",
    "pytest",
    "torch",
    "transformers",
    "optimum",
    "scipy",
    "matplotlib",
    "pandas",
    "hf_xet",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuick3D",
    "PySide6.QtOpenGLWidgets",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHelp",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNfc",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
]

a = Analysis(
    [str(project_root / "launcher.py")],
    pathex=[str(project_root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# 档位 1 体积瘦身过滤：剔除任何残留 WebEngine/Chromium、AVIF 编解码、冗余多语言与未用 QML 模块
_KEEP_TRANSLATIONS = {"qtbase_zh_cn.qm", "qt_zh_cn.qm", "qtbase_en.qm"}
_KEEP_QML_ROOTS = {"qtquick", "qtqml", "qtwebview"}
_DROP_QTQUICK_SUBS = {
    "controls",
    "dialogs",
    "effects",
    "layouts",
    "localstorage",
    "nativestyle",
    "particles",
    "pdf",
    "scene2d",
    "scene3d",
    "shapes",
    "templates",
    "timeline",
    "tooling",
    "vectorimage",
    "virtualkeyboard",
}


def _should_keep_entry(dest_name: str) -> bool:
    norm = dest_name.replace("\\", "/").lower()
    base = norm.rsplit("/", 1)[-1]

    # 彻底排除 WebEngine / Chromium / WebEngine 插件残留
    if any(
        tok in norm
        for tok in (
            "webengine",
            "qtwebview_webengine",
            "icudtl.dat",
            "v8_context_snapshot",
            "qt6webchannel",
            "qt6positioning",
            "qt6quickcontrols2",
            "qt6quicktemplates2",
            "qt6quickdialogs2",
            "qt6quickparticles",
            "qt6quickshapes",
            "qt6quickeffects",
            "qt6quick3d",
            "qt6quicklayouts",
            "qt6quicknativestyle",
            "qt6quicktest",
            "qt6quicktimeline",
            "qt6quickvectorimage",
            "qt6pdf",
            "qt6multimedia",
            "qt6charts",
            "qt6graphs",
            "qt63d",
            "qt6sql",
            "qt6svg",
            "qt6datavisualization",
            "qt6labs",
            "qt6location",
            "qt6remoteobjects",
            "qt6scxml",
            "qt6sensors",
            "qt6spatialaudio",
            "qt6statemachine",
            "qt6test",
            "qt6texttospeech",
            "qt6virtualkeyboard",
            "qt6websockets",
            "qmltooling/",
            "qtvirtualkeyboardplugin",
            "hf_xet",
            "pil/_avif",
        )
    ):
        return False

    # 仅保留中英文 Qt 翻译文件
    if "/translations/" in norm or norm.startswith("pyside6/translations/"):
        return base in _KEEP_TRANSLATIONS

    # 裁剪 PySide6/qml 下未使用的重型 QML 控件目录
    qml_marker = "pyside6/qml/"
    if qml_marker in norm:
        rel = norm.split(qml_marker, 1)[1]
        parts = rel.split("/")
        top = parts[0]
        if top not in _KEEP_QML_ROOTS:
            return False
        if top == "qtquick" and len(parts) >= 2 and parts[1] in _DROP_QTQUICK_SUBS:
            return False

    return True


a.binaries = [item for item in a.binaries if _should_keep_entry(item[0])]
a.datas = [item for item in a.datas if _should_keep_entry(item[0])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FormulaOCR",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(project_root / "assets" / "app.ico"),
    version=str(project_root / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="FormulaOCR",
)
