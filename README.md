<div align="center">
  <img src="assets/app_icon.png" alt="FormulaOCR Logo" width="88" height="88" />
  <h1>FormulaOCR</h1>
  <p>面向 Windows 的数学公式识别桌面工具，支持 <strong>本地离线 ONNX (<code>mfr-1.5</code>)</strong> 与 <strong>多服务商在线视觉 API</strong> 双模式识别、纯原生离线矢量实时预览、Word 兼容 LaTeX 清洗导出，以及应用内自动更新。</p>
  <p>
    <a href="https://github.com/876679875/FormulaOCR/releases"><img src="https://img.shields.io/github/v/release/876679875/FormulaOCR" alt="Release" /></a>
    <a href="https://github.com/876679875/FormulaOCR/releases"><img src="https://img.shields.io/badge/platform-Windows%20x64-0078d4" alt="Platform" /></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11-3776ab" alt="Python" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/github/license/876679875/FormulaOCR" alt="License" /></a>
  </p>
</div>

## 核心功能

- **双模式公式识别**
  - **本地离线模式**：基于纯 `onnxruntime + tokenizers` 驱动 Pix2Text `mfr-1.5` ONNX 模型，纯 CPU 推理（约 0.25~0.35s），不占用独显显存，完全断网可用；内置深色底自动反色与背景自适应白边紧裁。
  - **在线高精度模式**：内置 DeepSeek、Anthropic Claude、Google Gemini、OpenAI、通义千问、Kimi、智谱 GLM、火山方舟豆包、腾讯混元、OpenRouter、硅基流动等主流服务商预设，各服务商独立保存 API Key、模型与思考强度；未配置 Key 或断网/接口异常时自动回退本地离线模型。
- **高效交互**
  - 全局快捷键截图识别（默认 `Ctrl+Alt+Q`，支持自定义），多显示器与高 DPI 缩放防偏移选区。
  - 支持 `Ctrl+V` 粘贴剪贴板截图、直接拖入或打开本地图片文件、重新识别原图。
  - 支持系统托盘常驻与单实例防多开。
- **Word 兼容 LaTeX 清洗与纯原生离线矢量预览**
  - 基于 Qt 内置 `QJSEngine` + 离线 MathJax TeX→SVG + `QtSvg` 原生绘制公式，完全不依赖 Edge WebView2 或浏览器子进程，无跨电脑白屏风险，任意高分屏缩放均锐利清晰。
  - 自动规整嵌套撇号、全角弯引号、多余空格、单字母变量正斜体（保留 `\mathrm{d}` 及多字母正体下标）与纯英文 `\text{}`，可选自动去除粗体标记（`\mathbf` / `\bf`）。
  - 一键复制纯 LaTeX、行内 `$...$`、行间 `$$...$$`、`\begin{equation}`，并支持识别后自动复制。
- **本地历史与应用内在线更新**
  - 本地 SQLite 持久化识别历史与截图，支持关键词搜索、回看、二次编辑与删除。
  - 支持启动静默检查与手动检查更新：从官方源拉取清单与 SHA-256，下载安装包时自动按「自定义镜像 -> 内置国内加速节点 -> 直连 GitHub」回退，校验通过后静默升级并重启，自动保留本地 `data/` 配置与离线模型。

## 下载与安装

1. 前往 [Releases 页面](https://github.com/876679875/FormulaOCR/releases) 下载最新版的 **`FormulaOCR-vX.Y.Z-Setup.exe`**。
2. 双击运行安装向导完成安装（默认安装到 `C:\Program Files\FormulaOCR`，已内置离线 ONNX 模型，开箱即用；升级自动检测并覆盖旧版，用户数据固定保存在 `%LOCALAPPDATA%\FormulaOCR` 不丢失）。
3. 启动后按 `Ctrl+Alt+Q` 框选屏幕公式即可识别并自动复制。

### 升级说明
- 已安装旧版后，可直接在主界面右上角或托盘菜单点击 **「检查更新」**，软件会自动下载对应安装包、校验 SHA-256 并静默升级重启。
- 常规小版本迭代仅需下载约 8 MB 的增量包（`Update.exe`）；底层依赖变化时自动切换为完整安装包（`Setup.exe`）。
- 如需加速下载，可在 **「设置 -> 更新下载镜像源」** 中填入自定义 HTTPS GitHub 加速前缀。

### 在线高精度模式配置（可选）
在主界面点击 **「设置」** 填写以下信息即可启用在线模式（API Key 仅保存在本地 `data/config.json`）：

| 常见服务商 | API Base URL 示例 | 推荐视觉模型 |
| --- | --- | --- |
| DeepSeek | `https://api.deepseek.com` | `deepseek-flash`（点「自动获取」优先选中） |
| 阿里云百炼（通义千问） | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-vl-max-latest` |
| 其他 OpenAI 兼容平台 | 平台提供的 `/v1` 地址 | 填对应视觉模型名或点击「自动获取」 |

## 本地开发与构建

### 运行环境
```powershell
# 1. 创建虚拟环境并安装依赖（推荐 uv）
uv venv --python 3.11
uv pip install -r requirements-build.txt
uv pip install --no-deps -e .

# 2. 运行单元测试
.\.venv\Scripts\python.exe -m pytest -v

# 3. 启动桌面端（本地无模型时首次运行会自动拉取 mfr-1.5 ONNX）
.\run.bat
```

### 发布新版本安装包

#### 方式一：GitHub Actions 自动构建（推荐）
1. 同步更新 `src/formula_ocr/__init__.py`、`pyproject.toml`、`version_info.txt` 中的版本号并提交推送到 `main`（若底层依赖变动，同步递增 `RUNTIME_REVISION` 并更新 `requirements-build.txt`）。
2. 创建并推送版本标签：
   ```powershell
   git tag -a v1.3.0 -m "FormulaOCR v1.3.0"
   git push origin v1.3.0
   ```
3. GitHub Actions 会自动在 `windows-latest` 上跑单测、拉取模型、通过 Inno Setup 编译 `Setup.exe` 与 `Update.exe`、生成 `SHA256SUMS.txt`、发布 Release 并同步更新 `main` 分支的 `latest.json`。

#### 方式二：本地构建
安装 [Inno Setup 6](https://jrsoftware.org/isinfo.php)（可用 `winget install JRSoftware.InnoSetup`），然后运行：

```powershell
.\.venv\Scripts\python.exe scripts\build_release.py --update-manifest --notes "版本更新说明"
```

产物会输出在 `release_out/` 目录。

## 更新日志

### v1.7.0
- **安装包安全与升级可靠性全面加固**：
  - 完整安装包（`Setup.exe`）移除管理员权限下直接调用旧版用户级卸载程序的行为，并在覆盖安装前自动备份 `_internal` 运行库，安装异常时自动回滚，避免中途失败损坏旧版；安装完成后写入独立 `runtime_revision.txt` 标记。
  - 增量安装包（`Update.exe`）安装前强制校验目标目录 `runtime_revision.txt` 与关键运行库文件，防止跨运行库版本误覆写导致无法启动。
  - 由于本次同步更新了离线 MathJax 渲染脚本与运行库版本标记，`RUNTIME_REVISION` 升级至 `7`（`v1.6.x` 老版本会自动下载完整包升级，后续 `v1.7.x` 恢复轻量增量更新）。
- **自动更新链路与下载稳定性修复**：
  - 清单与资产严格绑定版本号、tag、文件名与官方下载路径；更新竞速引入官方源确认窗口与优先权重，避免第三方 CDN 缓存覆盖官方结果或误报已是最新。
  - 静默更新脚本在等待旧进程退出后增加 `Get-FileHash` 二次 SHA-256 校验；下载过程增加写入前体积上限校验、Range 不兼容自动回退同线路单流下载，以及混合分片校验失败后独立重试健康节点。
  - 后台更新检查与探测线程统一改为可取消守护线程，退出主程序不再卡顿等待超时。
- **在线识别、本地推理与原生矢量预览修复**：
  - 在线 API 地址强制要求 HTTPS（本机回环地址允许 HTTP）并禁用 HTTP 重定向，防止凭据随跳转泄露；补充响应截断（`length` / `max_tokens`）拦截与连接测试响应结构校验；配置落盘去重，活跃 API Key 仅保存单份。
  - 修复 LaTeX 后处理在单行 `aligned` 中误删嵌套矩阵列分隔符 `&` 及去粗体破坏双上下标（如 `\mathbf{A^T}^2`）的问题；补充本地 ONNX 推理未出 EOS 截断判定、空结果拦截与过期模型加载丢弃。
  - 重建离线 MathJax 渲染包，每次渲染前后重置宏定义注册表，消除跨公式 `\def` / `\newcommand` 宏污染。
- **桌面交互与界面竞态修复**：
  - 修复取消下载后仍可能触发安装、历史右键删除在后台识别完成时误删新记录、切换服务商后旧异步响应串台、后台线程未统一等待退出、热键注册失败与配置不同步，以及动态提示标签富文本解析等问题。

### v1.6.6
- **检查更新提速至 0.2~2 秒（告别 30+ 秒卡顿）**：
  - 将检查更新改为多官方受信任节点并发竞速（`cdn.jsdelivr.net`、`raw.githubusercontent.com`、`api.github.com`）并收紧单连接超时与总墙钟上限，彻底避免直连 `raw.githubusercontent.com` 多 IP 累加超时拖慢几十秒；全程不降低官方源安全校验等级。

### v1.6.5
- **大幅提速并加固应用内在线更新下载**：
  - 更新内置国内加速节点池为实测高速稳定节点（`edgeone.gh-proxy.org`、`cdn.gh-proxy.org`、`hk.gh-proxy.org`、`gh-proxy.com`），移除已失效的 `ghfast.top`。
  - 修复测速明确失败的节点被误判为未测速备选线路、导致在唯一存活线路上触发低速切线而直接报错失败的问题，同时跳过已在热切池中失败的节点避免重复重连。

### v1.6.4
- **识别历史支持多选与批量操作**：
  - 支持 `Ctrl` 逐条多选、`Shift` 区间连选、`Ctrl+A` 全选以及按 `Delete` 键一键删除选中记录。
  - 多选 2 条及以上时自动显示已选数量与「删除(N)」按钮，右键菜单支持批量复制纯 LaTeX、`$...$`、`$$...$$`、`equation` 与批量删除。
- **修复高根号顶部横线双重重影感**：将高根号拐角与右侧顶梁合并为单一闭合矢量路径，消除粗细台阶与接缝。
- **美化更新弹窗日志排版**：更新说明改为分层富文本展示（自动渲染粗体、行内代码徽章与两级列表），移除原始 Markdown 符号与蓝色焦点框。

### v1.6.2
- **修复高根号、高括号、双竖线范数与长箭头在 Qt 原生矢量预览中断线的问题**：
  - MathJax 在渲染大型可拉伸符号（如 `\sqrt`、多行 `\begin{cases}`、高矩阵括号、`\left\|...\right\|`、`\xrightarrow`、`\overbrace`）时会生成嵌套 `<svg>` 延伸段，而 `QtSvg` 不渲染嵌套 `<svg>`。
  - 新增嵌套 `<svg>` 拍平与路径坐标裁剪算法，将拉伸段精确转换为父坐标系平面 `<path>`，高根号与大定界符无缝连续、无溢出。
- **优化新公式识别中的界面状态**：输入新公式开始识别时立即清空下方的公式预览区与 LaTeX 代码框，并显示加载中提示，避免识别完成前仍残留上一张公式内容导致误读或误复制。

### v1.6.1
- **优化应用内更新下载稳定性，消除后半段掉速**：
  - 测速采样从 2 字节改为 **256 KB 真实吞吐测速**，并给予 GitHub 官方 CDN 稳定性加权与 2 秒等待窗口，避免高带宽官方节点被低延迟但会中段限速的免费镜像抢跑。
  - 将固定 4 大块分片重构为 **4 线程动态小分片队列（每片 ≤ 4 MB）+ HTTP Keep-Alive 复用**，消除 80% 后仅剩单条慢连接磨洋工的拖尾掉速；支持按最近 8 秒滑窗速度检测限流，自动将剩余分片无缝热切至备用节点（不丢弃已下载分片）。
- **修复发布流程中文更新日志提取**：CI 打包阶段直接启用 `PYTHONUTF8=1` 并以 UTF-8 文件写入更新说明，更新弹窗完整展示当版更新内容。

### v1.6.0
- **彻底根治跨电脑公式预览纯白问题（纯原生矢量渲染架构）**：
  - 移除 Edge WebView2、`QQuickView` 与浏览器子进程，改为 Qt 内置 `QJSEngine` + 离线单文件 MathJax（TeX → SVG）+ `QtSvg` 原生矢量绘制，与原图卡片走同一套 2D 管线，不再受 Edge 版本、显卡驱动、DirectComposition 合成或高分屏缩放影响。
  - 剔除 `QtWebView`、`QtQuick`、`QtOpenGL`、`opengl32sw.dll` 等图形与 QML 运行库，安装包体积进一步缩减、运行内存占用更低；`RUNTIME_REVISION` 升级至 `6`。
- **多服务商独立配置、新增主流 API 与思考强度调节**：
  - 设置页改为按服务商独立保存各自的 API Key、Base URL、模型名与思考强度，切换服务商互不覆盖，已填 Key 的服务商直接标注 `✓ 已配 Key`。
  - 新增 **Anthropic Claude**（原生 `/v1/messages` 协议）、**Google Gemini**、**月之暗面 Kimi**、**火山方舟（豆包）**、**腾讯混元** 等国内外主流接口，按综合能力排序并将 **DeepSeek** 置顶，各服务商默认均选用最新快速多模态模型（如 `deepseek-flash`、`claude-haiku-5-5`、`gemini-3.8-flash`、`gpt-6-luna`、`qwen3.8-flash`、`kimi-k3.1-pro-highspeed`、`glm-5.3-flash`、`doubao-seed-2-0-lite`、`hy4-flash`）。
  - 新增 **思考强度** 选项（默认 / 关闭 / 低 / 中 / 高），自动适配 OpenAI 兼容与 Anthropic 自适应思考参数，遇到不支持思考参数的模型自动兼容回退，不报 400 错误。

### v1.5.4
- **应用内更新下载大幅提速**：
  - 并发测速智能选路：下载前并发探测 GitHub 官方 CDN 与内置国内加速节点，自动优先选用响应最快的线路（同时适配系统代理、TUN 虚拟网卡与纯国内直连），并新增持续低速（< 120 KB/s）自动切线保护。
  - 并发分片拉取：对 ≥ 4 MB 的安装包自动启用 **4 线程分片并发下载**，分片独立落盘后单遍顺序合并并严格校验 SHA-256，拉满宽带。
  - 更新弹窗进度条新增实时下载速度显示（`MB/s` / `KB/s`）及当前节点标识。

### v1.5.3
- **修复部分 Windows 电脑公式预览区域整块纯白的问题**：
  - 预览引擎改为两阶段加载（显示后先加载 300 字节轻量探针并通过 JS 回执确认 Edge WebView2 Controller 完全就绪，再加载完整离线 KaTeX 页面），根治冷启动慢速电脑命中超长 `data:` URL 导致的静默白屏竞态。
  - 新增看门狗超时重试与零白屏诊断面板：捕获 Qt 底层 `WebView2 / RHI / QML` 警告写入 `preview.log`，超时或缺少运行时自动切换为清晰诊断卡片，支持一键「重试内嵌预览」、「用浏览器离线预览」和「下载 WebView2 运行时」。
  - 恢复打包图形软件渲染兼容库（如 `opengl32sw.dll` 等），增强老显卡、远程桌面与虚拟机兼容性；构建阶段强校验 `qtwebview_webview2.dll` 与 `QtWebView` 模块必须存在。
  - 强制隔离独立可写 WebView2 用户目录（`webview2-v2`）防止外部环境变量污染，安装脚本迁移旧版数据时排除旧浏览器缓存，安装完成后以原始用户身份启动主程序（`runasoriginaluser`）；`RUNTIME_REVISION` 升级至 `5`。

### v1.5.2
- **修复窗口版本号显示**：标题栏、设置页与系统托盘统一显示完整三段式版本号（如 `v1.5.2`），不再截断为两位。
- **优化历史缩略图缩放体验**：拖动左侧识别历史面板宽度时，卡片高度与公式原图缩略图同步等比放大，不再只拉伸两侧留白。
- **优化安装包启动与旧版迁移**：安装包关闭固实压缩改为 `lzma2/normal` 明显加快启动与解压速度；向导自动继承旧用户级安装目录，且同目录覆盖时同步清理旧版卸载项防重复条目。

### v1.5.1
- **修复下载完成后未自动拉起安装的关键缺陷**：移除 Windows 启动 PowerShell 更新脚本时与 `CREATE_NO_WINDOW` 冲突的 `DETACHED_PROCESS` 标志，确保退出主程序后可靠静默执行安装并重启新版。
- **完善更新日志展示**：CI 发版自动从 `README.md` 提取对应版本的完整中文更新说明写入 Release 与 `latest.json`，应用内更新弹窗不再只显示一句话占位符。
- **优化检查更新实时性与细节**：优先查询实时 GitHub 清单、发版自动刷新 jsDelivr CDN 缓存；修复下载初期 `0 字节` 显示为「未知大小」的文案细节。

### v1.5.0
**安装路径、在线 API 体验与界面全面优化**
- 默认安装路径调整为标准系统目录 `C:\Program Files\FormulaOCR`，支持升级自动覆盖旧版；安装前自动检测并迁移 `v1.2`~`v1.4` 旧用户目录版的用户数据至 `%LOCALAPPDATA%\FormulaOCR` 后清理旧版安装，避免残留双份安装。
- 在线高精度模式默认首选 **DeepSeek（`deepseek-flash`）**，设置页新增「API 服务商预设」下拉（DeepSeek / 阿里云百炼 / 智谱 BigModel / 硅基流动 / OpenAI / OpenRouter / 自定义）、可调请求超时时间与「测试连接」按钮。
- 切换「在线高精度」且未配置 API Key 时主动弹窗引导前往设置配置；未填写时自动切回本地离线。
- 新增 HTTP 401（Key 无效）、402/欠费（余额不足）、403（无权限）、404（模型或地址错）、429（限流）、超时、断网与 5xx 分类中文诊断；识别失败自动回退本地离线模型完成识别，并在顶部弹出可关闭的故障提示横幅（带一键跳转设置与切回本地按钮）。
- 左侧识别历史全面升级为**公式原图缩略图卡片列表**，直观辨认公式内容，搜索框与卡片宽度随面板拖动 100% 自适应；整体主界面升级为白底圆角卡片布局并优化窄窗工具栏防裁切。

### v1.4.1
- 同步 GitHub 仓库更名为 `876679875/FormulaOCR`，更新客户端内置自动更新仓库地址、安装程序链接与文档徽标。

### v1.4.0
**大幅安装包瘦身（Edge WebView2 替换内置 Chromium）**
- 离线 KaTeX 预览引擎由重型 `QtWebEngine`（Chromium）切换为 Windows 系统原生 **Edge WebView2**（复用 PySide6 自带 `qtwebview_webview2.dll`），并将离线 KaTeX CSS/JS 与 `.woff2` 字体内联为 628 KB 单页渲染，彻底移除 338 MB Chromium 运行库依赖与沙盒崩溃风险。
- 优化打包清单与压缩：剔除 `PIL/_avif`、非中英文翻译包、未使用的 QML 控件目录及冗余 `.ttf`/`.woff` 字体，Inno Setup 升级为 `lzma2/ultra64` 高压缩，保留完整离线 `mfr-1.5` ONNX 模型不做量化。
- 完整安装包新增旧版 `_internal` 自动清理规则（严格保留用户 `data/` 与 `models/`），`v1.2`/`v1.3` 老用户升级后自动释放约 300 MB 磁盘空间；`RUNTIME_REVISION` 升级至 `3`。

### v1.3.0
**安全与自动更新加固**
- 收紧更新信任链：版本清单 `latest.json` 与 `SHA256SUMS.txt` 仅从官方可信渠道拉取，第三方镜像只用于传输安装包二进制；强制要求合法 64 位 SHA-256，并在拉起安装程序前二次复核。
- 严格校验版本号（`X.Y.Z`）、仓库 URL 白名单与缓存目录边界，由客户端生成固定本地安装包文件名，防范路径穿越与非法链接跳转。
- 修复增量更新兼容性判断：运行库版本（`RUNTIME_REVISION`）未知或不一致时强制使用完整安装包，禁止错误回退到增量包；`RUNTIME_REVISION` 升级至 `2`。
- 改进静默升级脚本：使用唯一临时文件与脚本防并发冲突，等待旧进程退出超时直接中止安装，新增 `/RESTARTEXITCODE=3010` 与安装日志区分成功、需重启与安装失败。
- 修复更新弹窗在下载期间按 `Esc` 关闭后仍触发安装的竞态，以及缓存命中未校验取消状态的问题。

**稳定性、识别精度与工程化改进**
- 修复 LaTeX 清洗在命令与分组边界上的语义破坏（`\mathbf{\alpha}x`、`\sin\mathrm{x}`、`\int\mathrm{t}`、`x^\mathbf{ab}`）。
- 修复在线 OCR 接口返回 `content: null` 时被错误转成 `'None'` 的问题，改为正常触发本地离线回退。
- 拆分 `FormulaOCREngine` 配置状态锁与推理执行锁，避免模型加载或推理期间保存设置卡住主界面；下载公开模型显式传入 `token=False` 且不修改全局 `HF_ENDPOINT`，模型完整性检查补齐 `tokenizer.json`。
- Windows 单实例改为命名互斥量原子抢占并增加 IPC `OK` 确认；关闭「最小化到托盘」后点击窗口关闭按钮可完整退出并收拢后台线程。
- 增强 `config.json` 字段类型清洗与原子写入；历史截图改存相对文件名并限制删除边界，数据库写入失败时自动回收孤立截图且不阻断结果展示与自动复制；识别任务绑定独立上下文，防止识别中途切换历史造成图文错位。
- 统一 `Setup.exe` 与 `Update.exe` 为当前用户级安装权限，增量包增加安装前目标目录校验；锁定构建依赖（`requirements-build.txt`），CI 发布流水线增加版本一致性强校验、白名单暂存打包（不删除 `data/`）与全环境变量传参防注入。

### v1.2.0
- 新增 Windows 标准安装包发布形态：通过 Inno Setup 生成完整离线安装包（`FormulaOCR-v1.2.0-Setup.exe`）与轻量增量更新包（`FormulaOCR-v1.2.0-Update.exe`），不再依赖手动解压 zip。
- 新增应用内在线自动更新功能：支持启动后台静默检测、主界面与托盘手动检查更新、更新日志与下载进度展示、国内加速镜像回退及自动静默安装重启。
- 重构打包目录布局，将 114 MB 的 `models/mfr-1.5-onnx` 外置到与 `FormulaOCR.exe` 同级的 `models/` 目录，便于后续增量升级复用本地模型并保留 `data/` 用户数据。
- 新增 GitHub Actions 自动构建与发布流水线（`.github/workflows/release.yml`）与本地一键打包脚本（`scripts/build_release.py`）。

### v1.1.0
- 完成 FormulaOCR 双模式桌面端基础版本：纯 ONNX 离线 `mfr-1.5` 识别、OpenAI 兼容在线视觉 API 与断网回退、多屏高 DPI 截图、离线 KaTeX 预览、Word 兼容 LaTeX 清洗导出与 SQLite 历史记录。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。离线识别模型权重来自开源项目 [Pix2Text MFR-1.5](https://huggingface.co/breezedeus/pix2text-mfr-1.5)，请遵循其对应许可条款。
