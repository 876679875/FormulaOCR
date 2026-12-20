# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs

project_root = Path(SPECPATH)

# 离线单文件 MathJax TeX→SVG 引擎（纯内存 QJSEngine + QtSvg 原生矢量绘制，彻底摆脱 WebView2）
mathjax_bundle = project_root / "assets" / "mathjax" / "tex-svg-lite.js"
if not mathjax_bundle.is_file():
    raise RuntimeError(f"缺少离线公式矢量渲染脚本：{mathjax_bundle}")

# 模型目录 models/mfr-1.5-onnx 由安装包外置到与 FormulaOCR.exe 同级的 models/ 下
datas = [
    (str(mathjax_bundle), "assets/mathjax"),
    (str(project_root / "assets" / "app.ico"), "assets"),
    (str(project_root / "assets" / "app_icon.png"), "assets"),
]

binaries = [
    *collect_dynamic_libs("onnxruntime"),
]

hiddenimports = [
    "onnxruntime.capi._pybind_state",
    "tokenizers",
    "PySide6.QtQml",
    "PySide6.QtSvg",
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
    "PySide6.QtWebView",
    "PySide6.QtWebChannel",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuick3D",
    "PySide6.QtOpenGL",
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

# 体积瘦身过滤：剔除任何残留 WebEngine/WebView/QtQuick/OpenGL/QML 目录、AVIF 与多余翻译
_KEEP_TRANSLATIONS = {"qtbase_zh_cn.qm", "qt_zh_cn.qm", "qtbase_en.qm"}


def _should_keep_entry(dest_name: str) -> bool:
    norm = dest_name.replace("\\", "/").lower()
    base = norm.rsplit("/", 1)[-1]

    # 彻底排除 WebEngine / WebView2 / QtQuick / OpenGL / 重型未用模块
    if any(
        tok in norm
        for tok in (
            "webengine",
            "qtwebview",
            "qt6webview",
            "icudtl.dat",
            "v8_context_snapshot",
            "opengl32sw.dll",
            "d3dcompiler_47.dll",
            "qt6webchannel",
            "qt6positioning",
            "qt6quick",
            "qt6opengl",
            "qt6pdf",
            "qt6multimedia",
            "qt6charts",
            "qt6graphs",
            "qt63d",
            "qt6sql",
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
            "pyside6/qml/",
            "pyside6/plugins/webview/",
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
