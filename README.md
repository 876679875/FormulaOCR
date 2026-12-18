# FormulaOCR

Windows 数学公式识别桌面工具，支持本地离线 ONNX (`mfr-1.5`) 与在线高精度视觉 API 双模式识别、离线 KaTeX 实时预览、Word 兼容 LaTeX 一键导出，以及应用内自动更新。

## 功能特性

- **双模式识别**：
  - 本地离线：纯 `onnxruntime + tokenizers` 驱动 Pix2Text `mfr-1.5` ONNX 模型（纯 CPU 离线推理，不占独显显存，内置深色反色与白边紧裁）。
  - 在线高精度：兼容 OpenAI 视觉接口（DeepSeek `deepseek-flash`、通义千问 Qwen-VL、智谱 GLM-4V、OpenAI 等），支持自动拉取模型列表与断网自动回退本地离线。
- **高效交互**：全局快捷键截图（默认 `Ctrl+Alt+Q`，多屏高 DPI 防偏移）、`Ctrl+V` 粘贴图片、拖入图片文件、系统托盘常驻。
- **Word 兼容 LaTeX 清洗与离线预览**：内置离线 KaTeX 渲染；自动归一化撇号与引号、单字母正斜体统一、可选去除粗体，一键复制纯 LaTeX、`$...$`、`$$...$$`、`\begin{equation}`。
- **本地历史与在线更新**：SQLite 持久化识别历史与截图；支持应用内检查更新、国内直连镜像回退下载、SHA-256 完整性校验与静默安装升级（自动保留 `data/` 与离线模型）。

## 安装使用（普通用户）

前往 [GitHub Releases](https://github.com/876679875/formula_ocr/releases) 下载最新的 `FormulaOCR-vX.Y.Z-Setup.exe` 双击安装即可（内置离线模型，开箱即用）。

已安装旧版后，可在主界面右上角或托盘菜单点击「检查更新」自动完成升级。

## 本地开发与运行

```powershell
# 1. 创建虚拟环境并安装依赖（推荐 uv）
uv venv --python 3.11
uv pip install -e ".[dev]"

# 2. 运行单元测试
.\.venv\Scripts\python.exe -m pytest -v

# 3. 启动桌面端（首次运行如本地无模型会自动下载 mfr-1.5 ONNX）
.\run.bat
```

## 发布新版本安装包

### 方式一：GitHub Actions 自动构建（推荐）
1. 同步更新 `src/formula_ocr/__init__.py`、`pyproject.toml`、`version_info.txt` 中的版本号并提交推送到 `main`。
2. 创建并推送版本标签（例如 `v1.2.0`）：
   ```powershell
   git tag v1.2.0
   git push origin v1.2.0
   ```
3. GitHub Actions 会自动在 Windows 云端 runner 上跑单测、拉取模型、编译 `FormulaOCR-vX.Y.Z-Setup.exe`（完整安装包）和 `FormulaOCR-vX.Y.Z-Update.exe`（约 8 MB 增量更新包）、发布 Release 并同步更新 `latest.json`。

### 方式二：本地构建
确保已安装 [Inno Setup 6](https://jrsoftware.org/isinfo.php)（可通过 `winget install JRSoftware.InnoSetup` 安装）与 `pyinstaller`，然后执行：

```powershell
.\.venv\Scripts\python.exe scripts\build_release.py --update-manifest --notes "版本说明"
```
产物输出在 `release_out/` 目录。
