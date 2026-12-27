"""核心逻辑单元测试：导出格式化、存储持久化、热键解析、图像预处理与硬件回退。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

from formula_ocr import RUNTIME_REVISION
from formula_ocr.hotkey import MOD_ALT, MOD_CONTROL, MOD_SHIFT, parse_hotkey
from formula_ocr.ocr_engine import (
    FormulaOCREngine,
    HardwareStatus,
    is_model_dir_complete,
    post_process_latex,
    preprocess_formula_image,
    strip_bold_latex,
)
from formula_ocr.online_ocr import (
    OnlineFormulaOCR,
    _strip_code_fences,
    fetch_available_models,
    infer_default_model,
    rank_vision_models,
)
from formula_ocr.storage import AppConfig, HistoryStore, format_latex, normalize_latex
from formula_ocr.updater import (
    UpdateAsset,
    build_candidate_urls,
    build_updater_powershell_script,
    check_for_updates,
    compute_sha256,
    download_update_asset,
    is_newer_version,
    is_trusted_release_url,
    is_valid_sha256,
    is_valid_version,
    parse_github_release,
    parse_manifest,
    parse_sha256_sums,
    parse_version,
    select_best_asset,
)


def test_normalize_and_format_latex() -> None:
    assert normalize_latex("  $$E = mc^2$$  ") == "E = mc^2"
    assert normalize_latex("$a^2 + b^2 = c^2$") == "a^2 + b^2 = c^2"
    assert normalize_latex(r"\[\int_0^1 x dx\]") == r"\int_0^1 x dx"
    assert normalize_latex(r"\(x+1\)") == "x+1"

    assert format_latex("x^2 + y^2", "raw") == "x^2 + y^2"
    assert format_latex("x^2 +\n  y^2", "inline") == "$x^2 + y^2$"
    assert format_latex("x^2 + y^2", "block") == "$$\nx^2 + y^2\n$$"
    assert (
        format_latex("x^2 + y^2", "equation")
        == "\\begin{equation}\nx^2 + y^2\n\\end{equation}"
    )
    assert format_latex("   ", "inline") == ""


def test_parse_hotkey_valid_and_invalid() -> None:
    mod, vk = parse_hotkey("Ctrl+Alt+Q")
    assert mod == (MOD_CONTROL | MOD_ALT)
    assert vk == ord("Q")

    mod2, vk2 = parse_hotkey("Ctrl+Shift+F2")
    assert mod2 == (MOD_CONTROL | MOD_SHIFT)
    assert vk2 == 0x71

    # F 功能键允许无修饰键
    mod3, vk3 = parse_hotkey("F9")
    assert mod3 == 0
    assert vk3 == 0x78

    with pytest.raises(ValueError):
        parse_hotkey("")
    with pytest.raises(ValueError):
        parse_hotkey("Q")
    with pytest.raises(ValueError):
        parse_hotkey("Ctrl+Alt")
    with pytest.raises(ValueError):
        parse_hotkey("Ctrl+UNKNOWNKEY")


def test_config_and_history_store(tmp_path: Path) -> None:
    default_cfg = AppConfig()
    assert default_cfg.auto_copy_format == "equation"
    assert default_cfg.device_mode == "cpu"

    cfg = AppConfig(hotkey="Ctrl+Shift+S", device_mode="cpu", auto_copy_format="block")
    cfg.save(tmp_path)
    loaded = AppConfig.load(tmp_path)
    assert loaded.hotkey == "Ctrl+Shift+S"
    assert loaded.device_mode == "cpu"
    assert loaded.auto_copy_format == "block"

    store = HistoryStore(tmp_path)
    rec = store.add_record(r"$$\frac{1}{2}$$", b"\x89PNG\r\n\x1a\nfake", "cpu", 320)
    assert rec.latex == r"\frac{1}{2}"
    assert Path(rec.image_path).exists()

    rows = store.list_records(keyword="frac")
    assert len(rows) == 1
    assert rows[0].id == rec.id

    store.update_latex(rec.id, r"\frac{3}{4}")
    assert store.list_records()[0].latex == r"\frac{3}{4}"

    img_path = Path(rec.image_path)
    store.delete_record(rec.id)
    assert store.list_records() == []
    assert not img_path.exists()


def test_preprocess_formula_image_dark_invert_and_alpha() -> None:
    # 模拟深色背景亮色公式图
    dark = Image.new("RGB", (80, 40), color=(20, 22, 28))
    arr = np.asarray(dark).copy()
    arr[15:25, 20:60] = 240
    dark_img = Image.fromarray(arr)

    out_dark, inverted = preprocess_formula_image(dark_img, auto_invert_dark=True, pad=10)
    assert inverted is True
    # 原前景区域 40x10 经紧裁后加上两侧各 10px 留白 -> 60x30
    assert out_dark.size == (60, 30)
    assert np.asarray(out_dark.convert("L")).mean() > 180

    # 模拟透明底白纸黑字，不应被误反色
    rgba = Image.new("RGBA", (60, 30), color=(255, 255, 255, 0))
    out_rgba, inv_rgba = preprocess_formula_image(rgba, auto_invert_dark=True, pad=8)
    assert inv_rgba is False
    assert out_rgba.mode == "RGB"
    assert out_rgba.size == (76, 46)


def test_engine_cuda_fallback_to_cpu() -> None:
    engine = FormulaOCREngine(device_mode="cuda")
    engine._hardware = HardwareStatus(
        has_nvidia_gpu=True,
        gpu_name="Mock RTX 4060",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cuda_available=True,
        recommended_device="cuda",
        detail="mock",
    )

    mock_cpu_model = MagicMock()
    mock_cpu_model.recognize.return_value = {"text": r"$$\sum_{i=1}^n i$$"}

    called_devices: list[str] = []

    def fake_builder(device: str, progress_cb=None):
        called_devices.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA OOM")
        return mock_cpu_model

    engine._build_backend_model = fake_builder  # type: ignore[method-assign]

    active = engine.load()
    assert active == "cpu"
    assert called_devices == ["cuda", "cpu"]
    assert "自动回退到 CPU" in engine.fallback_reason

    img = Image.new("RGB", (64, 32), color=(255, 255, 255))
    res = engine.recognize(img)
    assert res.latex == r"\sum_{i=1}^n i"
    assert res.device == "cpu"


def test_post_process_latex() -> None:
    assert post_process_latex(r"$$ \frac { 1 } { 2 } + x ^ { 2 } \quad $$") == r"\frac{1}{2}+x^{2}"
    assert post_process_latex(r"a _ { } + \bar{} b") == "a+b"

    # 回归用例：图 3 中的嵌套双撇号与单行多余 aligned / \\
    case_fig3 = (
        r"\begin{aligned}{\mathrm{Q}}_{\mathrm{H F}}^{'^{\prime}}"
        r"=\int_{\mathrm{t}_{1}}^{\mathrm{t}_{2}} \mathrm{q}^{'^{\prime}} ( \mathrm{t} ) \\ \end{aligned}"
    )
    out_fig3 = post_process_latex(case_fig3)
    assert r"\begin{aligned}" not in out_fig3
    assert r"\\" not in out_fig3
    assert r"^{'^{\prime}}" not in out_fig3
    assert r"{Q}_{\mathrm{HF}}''" in out_fig3
    assert "q''" in out_fig3

    # 回归用例：单字母变量正斜体统一（n/t/q/Q 变斜体，\mathrm{d} 和多字母 \mathrm{HF} 保持正体，{\tt H F} 规整）
    mixed_rm = r"{\mathrm{Q}}_{{\tt H F}}'' = \frac{1}{6\mathrm{n}} \int_{\mathrm{t}_1}^{\mathrm{t}_2} \mathrm{q}''(\mathrm{t}) \mathrm{d}\mathrm{t}"
    norm_rm = post_process_latex(mixed_rm)
    assert r"\mathrm{n}" not in norm_rm
    assert r"\mathrm{t}" not in norm_rm
    assert r"\mathrm{HF}" in norm_rm
    assert r"\mathrm{d}" in norm_rm
    assert r"\tt" not in norm_rm

    # 回归用例：纯英文 \text{mean HF} 转为 \mathrm{mean\ HF}，含中文 \text{其中} 保持不变
    assert post_process_latex(r"\text{mean HF} = \text{HF} + \text{其中}") == r"\mathrm{mean\ HF}=\mathrm{HF}+\text{其中}"

    # 回归用例：图 5 中的 ~ 不断行空格、^{"}、^{'}、\cfrac 与 {\bf t}
    case_fig5 = (
        r"\mathrm{m e a n ~ H F=} \cfrac{\int_{t_{1}}^{t_{2}} q^{'} ( t )}"
        r"{{\bf t}_{2}-{\bf t}_{1}} + q^{\"}"
    ).replace(r'\"', '"')
    out_fig5 = post_process_latex(case_fig5)
    assert "~" not in out_fig5
    assert r"\cfrac" not in out_fig5
    assert r"\frac" in out_fig5
    assert r"\mathbf{t}_{2}-\mathbf{t}_{1}" in out_fig5
    assert "q'" in out_fig5
    assert "q''" in out_fig5

    # 回归用例：漏网的 '^{\prime}、^{\prime}'、全角弯引号 ” ’ 与去除粗体开关
    assert post_process_latex(r"q'^{\prime}(t) + Q^{\prime}' + q”(x) + f’(x)") == "q''(t)+Q''+q''(x)+f'(x)"
    bold_tex = r"\frac{\mathbf{q}''(\mathbf{t}_{2}-\mathbf{t}_{1})}{6\mathbf{n}} + \mathbb{R}"
    assert strip_bold_latex(bold_tex) == r"\frac{q''(t_{2}-t_{1})}{6n} + \mathbb{R}"
    assert post_process_latex(bold_tex, strip_bold=True) == r"\frac{q''(t_{2}-t_{1})}{6n}+\mathbb{R}"
    assert r"\mathbf" in post_process_latex(bold_tex, strip_bold=False)


def test_online_ocr_parsing_and_mock_request(monkeypatch) -> None:
    assert _strip_code_fences("```latex\nE = mc^2\n```") == "E = mc^2"

    class FakeResp:
        status_code = 200
        text = ""
        reason = "OK"

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": "```latex\n$$\\mathbf{q}”(\\theta) = \\frac{1}{6\\mathbf{n}}$$\n```"
                        }
                    }
                ]
            }

    monkeypatch.setattr("requests.post", lambda *a, **kw: FakeResp())

    client = OnlineFormulaOCR(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="qwen-vl-max-latest",
    )
    img = Image.new("RGB", (64, 32), color=(255, 255, 255))
    res = client.recognize(img, strip_bold=True)
    assert res.latex == r"q''(\theta)=\frac{1}{6n}"
    assert res.device == "online:qwen-vl-max-latest"

    # 验证视觉模型排序与 DeepSeek 自动推断/自动拉取
    ranked = rank_vision_models(["deepseek-chat", "deepseek-reasoner", "deepseek-flash"])
    assert ranked[0] == "deepseek-flash"
    assert infer_default_model("https://api.deepseek.com") == "deepseek-flash"

    class FakeModelsResp:
        status_code = 200
        text = ""
        reason = "OK"

        def json(self):
            return {
                "data": [
                    {"id": "deepseek-chat"},
                    {"id": "deepseek-flash"},
                    {"id": "deepseek-reasoner"},
                ]
            }

    monkeypatch.setattr("requests.get", lambda *a, **kw: FakeModelsResp())
    fetched = fetch_available_models("https://api.deepseek.com", "test-key")
    assert fetched[0] == "deepseek-flash"

    # 留空模型名时自动获取并使用 deepseek-flash
    auto_client = OnlineFormulaOCR(
        base_url="https://api.deepseek.com",
        api_key="test-key",
        model="",
    )
    res_auto = auto_client.recognize(img, strip_bold=True)
    assert res_auto.device == "online:deepseek-flash"


def test_updater_version_and_manifest_selection() -> None:
    assert parse_version("v1.2.0") == (1, 2, 0)
    assert is_newer_version("1.2.1", "1.2.0") is True
    assert is_newer_version("v1.10.0", "1.2.9") is True
    assert is_newer_version("1.2", "1.2.0") is False
    assert is_newer_version("1.1.9", "1.2.0") is False

    raw_url = "https://github.com/876679875/FormulaOCR/releases/download/v1.2.1/FormulaOCR-v1.2.1-Update.exe"
    urls = build_candidate_urls(raw_url, github_mirror="mirror.example.com")
    assert urls[0] == f"https://mirror.example.com/{raw_url}"
    assert urls[-1] == raw_url
    assert len(urls) >= 3

    # 无 SHA-256 时禁用第三方公共镜像，仅保留直连
    direct_only = build_candidate_urls(raw_url, allow_public_mirrors=False)
    assert direct_only == [raw_url]

    manifest = {
        "version": "1.2.1",
        "tag": "v1.2.1",
        "runtime_revision": 1,
        "notes": "修复复杂公式识别",
        "installer": {
            "name": "FormulaOCR-v1.2.1-Setup.exe",
            "url": "https://github.com/876679875/FormulaOCR/releases/download/v1.2.1/FormulaOCR-v1.2.1-Setup.exe",
            "sha256": "a" * 64,
            "size": 280_000_000,
        },
        "patch": {
            "name": "FormulaOCR-v1.2.1-Update.exe",
            "url": raw_url,
            "sha256": "b" * 64,
            "size": 8_000_000,
        },
    }
    # runtime_revision 一致时优先选轻量 patch 安装包
    info_patch = parse_manifest(manifest, current_runtime_revision=1)
    assert info_patch is not None
    assert info_patch.selected_asset.kind == "patch"
    assert info_patch.selected_asset.name == "FormulaOCR-v1.2.1-Update.exe"

    # runtime_revision 变化时自动切回完整 Setup 安装包
    info_full = parse_manifest(manifest, current_runtime_revision=0)
    assert info_full is not None
    assert info_full.selected_asset.kind == "installer"
    assert info_full.selected_asset.name == "FormulaOCR-v1.2.1-Setup.exe"


def test_updater_github_release_fallback_and_download(monkeypatch, tmp_path: Path) -> None:
    sums = parse_sha256_sums(
        f"{'1' * 64}  FormulaOCR-v1.3.0-Setup.exe\n"
        f"{'2' * 64} *FormulaOCR-v1.3.0-Update.exe\n"
    )
    release_payload = {
        "tag_name": "v1.3.0",
        "body": "新增功能\n<!-- runtime_revision:1 -->",
        "html_url": "https://github.com/876679875/FormulaOCR/releases/tag/v1.3.0",
        "assets": [
            {
                "name": "FormulaOCR-v1.3.0-Setup.exe",
                "browser_download_url": "https://github.com/876679875/FormulaOCR/releases/download/v1.3.0/FormulaOCR-v1.3.0-Setup.exe",
                "size": 250_000_000,
            },
            {
                "name": "FormulaOCR-v1.3.0-Update.exe",
                "browser_download_url": "https://github.com/876679875/FormulaOCR/releases/download/v1.3.0/FormulaOCR-v1.3.0-Update.exe",
                "size": 7_500_000,
            },
        ],
    }
    info = parse_github_release(release_payload, sha256_map=sums, current_runtime_revision=1)
    assert info is not None
    assert info.version == "1.3.0"
    assert info.selected_asset.kind == "patch"
    assert info.selected_asset.sha256 == "2" * 64

    # 模拟下载：第一条镜像返回网页报错，第二条镜像校验通过
    good_bytes = b"MZ" + b"fake-inno-installer-payload" * 32
    expected_sha = compute_sha256_bytes(good_bytes)
    asset = UpdateAsset(
        name="FormulaOCR-v1.3.0-Update.exe",
        url="https://github.com/876679875/FormulaOCR/releases/download/v1.3.0/FormulaOCR-v1.3.0-Update.exe",
        sha256=expected_sha,
        size=len(good_bytes),
        kind="patch",
    )

    calls: list[str] = []

    class FakeStreamResp:
        def __init__(self, status_code: int, content_type: str, data: bytes) -> None:
            self.status_code = status_code
            self.headers = {"Content-Type": content_type, "Content-Length": str(len(data))}
            self._data = data

        def iter_content(self, chunk_size: int = 8192):
            yield self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_get(url: str, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            return FakeStreamResp(200, "text/html; charset=utf-8", b"<html>proxy error</html>")
        return FakeStreamResp(200, "application/octet-stream", good_bytes)

    monkeypatch.setattr("requests.get", fake_get)
    out = download_update_asset(asset, version="1.3.0", dest_dir=tmp_path)
    assert out.exists()
    assert compute_sha256(out) == expected_sha
    assert len(calls) == 2

    # 校验 PowerShell 安装脚本生成
    script = build_updater_powershell_script(
        installer_path=out,
        expected_sha256=expected_sha,
        install_dir=Path(r"C:\Users\Test User\FormulaOCR"),
        exe_path=Path(r"C:\Users\Test User\FormulaOCR\FormulaOCR.exe"),
        pid=12345,
        log_path=tmp_path / "updater.log",
        inno_log_path=tmp_path / "inno.log",
    )
    assert script.index("if (-not $exited)") < script.index("[System.Security.Cryptography.SHA256]::Create()") < script.index("Start-Process")
    assert f"$actualHash -ne '{expected_sha}'" in script
    assert "$exitCode = 3" in script and "exit $exitCode" in script
    assert "/SILENT" in script
    assert "/RESTARTEXITCODE=3010" in script
    assert "/DIR=" in script
    assert "$oldPid = 12345" in script
    assert "if (-not $exited)" in script
    assert "if ($code -eq 0)" in script

    # 跨版本拼接：1.2.5 的清单不得引用 1.3.0 的资产。
    class FakeJsonResp:
        status_code = 200

        def json(self):
            return {
                "version": "1.2.5",
                "tag": "v1.2.5",
                "runtime_revision": 1,
                "notes": "优化体验",
                "patch": {
                    "name": "FormulaOCR-v1.2.5-Update.exe",
                    "url": asset.url,
                    "sha256": expected_sha,
                    "size": len(good_bytes),
                },
            }

    monkeypatch.setattr("requests.get", lambda *a, **kw: FakeJsonResp())
    assert parse_manifest(FakeJsonResp().json(), current_runtime_revision=1) is None
    with pytest.raises(RuntimeError, match="检查更新失败"):
        check_for_updates(current_version="1.2.0", current_runtime_revision=1)

    # 回归：当 github-raw 失败且 jsDelivr 返回过期旧缓存时，应继续复核 GitHub Releases API 发现新版
    def stale_cdn_then_api(url: str, **kwargs):
        if "raw.githubusercontent.com" in url:
            raise RuntimeError("timeout")
        if "cdn.jsdelivr.net" in url:
            class StaleCdnResp:
                status_code = 200
                def json(self):
                    return {
                        "version": "1.4.1",
                        "tag": "v1.4.1",
                        "runtime_revision": 3,
                        "installer": {
                            "name": "FormulaOCR-v1.4.1-Setup.exe",
                            "url": "https://github.com/876679875/FormulaOCR/releases/download/v1.4.1/FormulaOCR-v1.4.1-Setup.exe",
                            "sha256": expected_sha,
                            "size": 100,
                        },
                    }
            return StaleCdnResp()
        if "api.github.com" in url:
            class FreshApiResp:
                status_code = 200
                def json(self):
                    return {
                        "tag_name": "v1.5.0",
                        "body": "新版发布\n<!-- runtime_revision:4 -->",
                        "html_url": "https://github.com/876679875/FormulaOCR/releases/tag/v1.5.0",
                        "assets": [
                            {
                                "name": "FormulaOCR-v1.5.0-Setup.exe",
                                "browser_download_url": "https://github.com/876679875/FormulaOCR/releases/download/v1.5.0/FormulaOCR-v1.5.0-Setup.exe",
                                "size": 160_000_000,
                            },
                            {
                                "name": "SHA256SUMS.txt",
                                "browser_download_url": "https://github.com/876679875/FormulaOCR/releases/download/v1.5.0/SHA256SUMS.txt",
                                "size": 100,
                            },
                        ],
                    }
            return FreshApiResp()
        class SumResp:
            status_code = 200
            text = f"{expected_sha}  FormulaOCR-v1.5.0-Setup.exe\n"
        return SumResp()

    monkeypatch.setattr("requests.get", stale_cdn_then_api)
    chk2 = check_for_updates(current_version="1.4.1", current_runtime_revision=3)
    assert chk2.has_update is True
    assert chk2.latest is not None
    assert chk2.latest.version == "1.5.0"
    assert chk2.latest.source == "github-api"


def test_codex_security_and_compatibility_regressions(monkeypatch, tmp_path: Path) -> None:
    # P0-01: 缺失或非法 SHA-256 必须被拒绝
    assert is_valid_sha256("a" * 64) is True
    assert is_valid_sha256("") is False
    assert is_valid_sha256("xyz") is False

    bad_manifest = {
        "version": "1.3.1",
        "tag": "v1.3.1",
        "runtime_revision": 2,
        "installer": {
            "name": "FormulaOCR-v1.3.1-Setup.exe",
            "url": "https://github.com/876679875/FormulaOCR/releases/download/v1.3.1/FormulaOCR-v1.3.1-Setup.exe",
            "sha256": "",
            "size": 100,
        },
    }
    assert parse_manifest(bad_manifest, current_runtime_revision=2) is None

    # P0-01: check_for_updates 拉取元数据绝不经过第三方公共代理
    requested_urls: list[str] = []

    def fail_get(url: str, **kwargs):
        requested_urls.append(url)
        raise RuntimeError("offline")

    monkeypatch.setattr("requests.get", fail_get)
    with pytest.raises(RuntimeError):
        check_for_updates(current_version="1.3.0", github_mirror="https://evil-mirror.example/")
    assert all("evil-mirror.example" not in u and "gh-proxy" not in u and "ghfast" not in u for u in requested_urls)

    # P0-02: 非法版本、路径穿越文件名与非本仓库 URL 必须被拒绝
    assert is_valid_version("1.3.0") is True
    assert is_valid_version("../1.3.0") is False
    assert is_trusted_release_url("https://github.com/876679875/FormulaOCR/releases/tag/v1.3.0") is True
    assert is_trusted_release_url("file:///C:/Windows/System32/calc.exe") is False
    assert is_trusted_release_url("https://evil.example/releases/tag/v1.3.0") is False

    traversal_manifest = {
        "version": "1.3.1",
        "tag": "v1.3.1",
        "runtime_revision": 2,
        "installer": {
            "name": "../../evil.exe",
            "url": "https://github.com/876679875/FormulaOCR/releases/download/v1.3.1/FormulaOCR-v1.3.1-Setup.exe",
            "sha256": "a" * 64,
            "size": 100,
        },
    }
    assert parse_manifest(traversal_manifest, current_runtime_revision=2) is None

    # P1-01: runtime_revision 不一致且仅有 patch 时必须返回 None，不得误选 patch
    patch_only = UpdateAsset(
        name="FormulaOCR-v1.3.1-Update.exe",
        url="https://github.com/876679875/FormulaOCR/releases/download/v1.3.1/FormulaOCR-v1.3.1-Update.exe",
        sha256="b" * 64,
        size=1024,
        kind="patch",
    )
    assert select_best_asset(None, patch_only, remote_runtime_revision=1, current_runtime_revision=2) is None

    # P1-01: GitHub Release 正文缺失 runtime_revision 标记时必须回退完整安装包
    no_rev_release = {
        "tag_name": "v1.3.1",
        "body": "普通更新说明（无 revision 标记）",
        "html_url": "https://github.com/876679875/FormulaOCR/releases/tag/v1.3.1",
        "assets": [
            {
                "name": "FormulaOCR-v1.3.1-Setup.exe",
                "browser_download_url": "https://github.com/876679875/FormulaOCR/releases/download/v1.3.1/FormulaOCR-v1.3.1-Setup.exe",
                "size": 250_000_000,
            },
            {
                "name": "FormulaOCR-v1.3.1-Update.exe",
                "browser_download_url": "https://github.com/876679875/FormulaOCR/releases/download/v1.3.1/FormulaOCR-v1.3.1-Update.exe",
                "size": 8_000_000,
            },
        ],
    }
    info_no_rev = parse_github_release(
        no_rev_release,
        sha256_map={
            "FormulaOCR-v1.3.1-Setup.exe": "1" * 64,
            "FormulaOCR-v1.3.1-Update.exe": "2" * 64,
        },
        current_runtime_revision=2,
    )
    assert info_no_rev is not None
    assert info_no_rev.selected_asset.kind == "installer"

    # P1-05: 预置取消标志时即便缓存命中也不得返回安装包
    import threading

    cached_bytes = b"MZ" + b"cached-payload" * 10
    cached_sha = compute_sha256_bytes(cached_bytes)
    cached_dir = tmp_path / "1.3.1"
    cached_dir.mkdir(parents=True, exist_ok=True)
    (cached_dir / "FormulaOCR-v1.3.1-Update.exe").write_bytes(cached_bytes)
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError, match="已取消下载"):
        download_update_asset(
            UpdateAsset(
                name="FormulaOCR-v1.3.1-Update.exe",
                url="https://github.com/876679875/FormulaOCR/releases/download/v1.3.1/FormulaOCR-v1.3.1-Update.exe",
                sha256=cached_sha,
                size=len(cached_bytes),
                kind="patch",
            ),
            version="1.3.1",
            dest_dir=tmp_path,
            cancel_event=ev,
        )


def test_codex_stability_and_latex_regressions(monkeypatch, tmp_path: Path) -> None:
    # P2-09: LaTeX 词法与分组边界保护
    assert post_process_latex(r"\mathbf{\alpha}x", strip_bold=True) == r"\alpha x"
    assert post_process_latex(r"\sin\mathrm{x}", strip_bold=True) == r"\sin x"
    assert post_process_latex(r"\int\mathrm{t}", strip_bold=True) == r"\int t"
    assert post_process_latex(r"x^\mathbf{ab}", strip_bold=True) == r"x^{ab}"

    # P2-08: 在线 OCR content=null 必须抛出异常以触发回退，不得返回 'None'
    class NullResp:
        status_code = 200
        text = ""
        reason = "OK"

        def json(self):
            return {"choices": [{"message": {"content": None}}]}

    monkeypatch.setattr("requests.post", lambda *a, **kw: NullResp())
    client = OnlineFormulaOCR(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="qwen-vl-max-latest",
    )
    img = Image.new("RGB", (64, 32), color=(255, 255, 255))
    with pytest.raises(RuntimeError, match="未返回有效公式文本"):
        client.recognize(img, strip_bold=True)

    # P2-04: 配置文件为非法 JSON 数组或字段类型错误时不得崩溃
    (tmp_path / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert AppConfig.load(tmp_path).hotkey == "Ctrl+Alt+Q"

    (tmp_path / "config.json").write_text(
        '{"model_dir": null, "online_timeout": "invalid", "auto_copy_format": "bogus"}',
        encoding="utf-8",
    )
    sanitized = AppConfig.load(tmp_path)
    assert sanitized.model_dir == ""
    assert sanitized.online_timeout == 25
    assert sanitized.auto_copy_format == "equation"

    # P2-03: 模型完整性校验必须覆盖 tokenizer.json
    model_dir = tmp_path / "mfr"
    model_dir.mkdir()
    (model_dir / "encoder_model.onnx").write_bytes(b"enc")
    (model_dir / "decoder_model.onnx").write_bytes(b"dec")
    assert is_model_dir_complete(model_dir) is False
    (model_dir / "tokenizer.json").write_bytes(b"{}")
    assert is_model_dir_complete(model_dir) is True

    # P1-10: 推理锁被占用期间 configure() 不得阻塞
    engine = FormulaOCREngine(device_mode="cpu")
    with engine._infer_lock:
        changed = engine.configure(model_dir=str(model_dir))
    assert changed is True

    # P2-06: SQLite 写库失败时回收刚写入的截图
    store = HistoryStore(tmp_path / "hist")

    def broken_connect():
        raise OSError("disk full")

    store._connect = broken_connect  # type: ignore[method-assign]
    with pytest.raises(OSError):
        store.add_record("E=mc^2", b"\x89PNG\r\n\x1a\nfake", "cpu", 10)
    assert list(store.images_dir.glob("*.png")) == []


def test_native_mathjax_svg_preview_rendering() -> None:
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QByteArray
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import QApplication

    from formula_ocr.preview import (
        LatexPreviewWidget,
        render_latex_to_svg,
        resolve_mathjax_bundle,
    )

    app = QApplication.instance() or QApplication([])
    assert app is not None

    bundle = resolve_mathjax_bundle()
    assert bundle.is_file()

    # 复杂公式 + 高根号/立方根/大括号/范数/长箭头/中文 \text + cases + aligned 均应离线生成无嵌套的合法 QtSvg
    for tex in (
        r"\frac{\sum_{i=1}^{n}(X_i-\bar{X})(Y_i-\bar{Y})}{\sqrt{\sum_{i=1}^{n}(X_i-\bar{X})^2}}",
        r"u_{c}(Y)=\sqrt{\sum_{i=1}^{M}\left(\frac{\partial f}{\partial x_{i}}u(x_{i})\right)^{2}}",
        r"\sqrt[3]{\sum_{i=1}^{M}\frac{\partial f}{\partial x_i}}",
        r"f(x) = \begin{cases} x^2 + 1, & \text{当 } x \ge 0 \\ -x, & \text{当 } x < 0 \end{cases}",
        r"\left\| \begin{pmatrix} a \\ b \\ c \\ d \\ e \end{pmatrix} \right\|",
        r"A \xrightarrow{\text{高温高压}} B",
        r"\begin{aligned} a &= b + c \\ d &= e \end{aligned}",
    ):
        res = render_latex_to_svg(tex, display_mode=True)
        assert res.ok and not res.empty
        assert "<svg" in res.svg and "currentColor" not in res.svg
        assert res.svg.count("<svg") == 1  # 嵌套 <svg> 拉伸符号必须已拍平，防止 QtSvg 断线
        assert res.width > 10 and res.height > 10
        renderer = QSvgRenderer(QByteArray(res.svg.encode("utf-8")))
        assert renderer.isValid()

    # 高根号拐角 E001 应与顶部横梁合并为单一闭合路径（不再残留重影 <rect>）
    tall_sqrt = render_latex_to_svg(
        r"u_{c}(Y)=\sqrt{\sum_{i=1}^{M}\left(\frac{\partial f}{\partial x_{i}}u(x_{i})\right)^{2}}",
        display_mode=True,
    )
    assert 'data-c="E001"' in tall_sqrt.svg
    assert 'x="1056"' not in tall_sqrt.svg

    # 语法错误应返回结构化错误而非崩溃
    bad = render_latex_to_svg(r"\frac{1}{", display_mode=True)
    assert not bad.ok and bad.error

    # 原生预览控件切换公式、加载中、清空、报错均应稳定工作
    widget = LatexPreviewWidget()
    widget.resize(600, 160)
    widget.set_latex(r"E = mc^2", display_mode=True)
    assert widget._stack.currentWidget() is widget._scroll
    widget.show_loading("正在识别公式...")
    assert widget._stack.currentWidget() is widget._message_page
    assert "正在识别公式" in widget._message_label.text()
    widget.set_latex(r"\frac{1}{", display_mode=True)
    assert widget._stack.currentWidget() is widget._message_page
    assert "语法或渲染错误" in widget._message_label.text()
    widget.set_latex("", display_mode=True)
    assert widget._stack.currentWidget() is widget._message_page
    widget.cleanup()


def test_multi_provider_profiles_anthropic_and_reasoning_effort(monkeypatch, tmp_path: Path) -> None:
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from formula_ocr.online_ocr import (
        ONLINE_API_PRESETS,
        OnlineFormulaOCR,
        detect_preset_id,
        is_anthropic_endpoint,
    )
    from formula_ocr.ui_main import SettingsDialog

    # 1. 服务商排序校验：DeepSeek 固定第 1，包含 Claude / Gemini / OpenAI 及国内主流厂商
    ids = [p.id for p in ONLINE_API_PRESETS]
    assert ids[0] == "deepseek"
    for must_have in ("claude", "gemini", "openai", "dashscope", "kimi", "bigmodel", "volcengine", "hunyuan"):
        assert must_have in ids
    assert detect_preset_id("https://api.anthropic.com/v1") == "claude"
    assert detect_preset_id("https://generativelanguage.googleapis.com/v1beta/openai") == "gemini"
    assert detect_preset_id("https://api.moonshot.cn/v1") == "kimi"
    assert detect_preset_id("https://ark.cn-beijing.volces.com/api/v3") == "volcengine"
    assert detect_preset_id("https://api.hunyuan.cloud.tencent.com/v1") == "hunyuan"
    assert is_anthropic_endpoint("https://api.anthropic.com/v1")
    assert not is_anthropic_endpoint("https://api.deepseek.com")

    # 2. 各服务商独立保存 API Key / 模型 / 思考强度，切换互不覆盖
    app = QApplication.instance() or QApplication([])
    assert app is not None
    cfg = AppConfig()
    dlg = SettingsDialog(cfg)
    dlg.online_key_edit.setText("sk-ds-key")
    dlg.reasoning_combo.setCurrentIndex(dlg.reasoning_combo.findData("low"))

    # 切换到 Gemini 填入独立 Key
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("gemini"))
    assert dlg.online_key_edit.text() == ""
    assert dlg.online_model_combo.currentText() == "gemini-3.8-flash"
    dlg.online_key_edit.setText("AIza-gemini-key")
    dlg.reasoning_combo.setCurrentIndex(dlg.reasoning_combo.findData("high"))

    # 切换到 Claude 填入独立 Key
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("claude"))
    assert dlg.online_key_edit.text() == ""
    assert dlg.online_model_combo.currentText() == "claude-haiku-5-5"
    dlg.online_key_edit.setText("sk-ant-claude-key")

    # 切回 DeepSeek，原 Key 与思考强度完好保留
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("deepseek"))
    assert dlg.online_key_edit.text() == "sk-ds-key"
    assert dlg.reasoning_combo.currentData() == "low"

    saved = dlg.build_config()
    saved.save(tmp_path)
    reloaded = AppConfig.load(tmp_path)
    assert reloaded.online_provider == "deepseek"
    assert reloaded.online_api_key == "sk-ds-key"
    assert reloaded.online_reasoning_effort == "low"
    assert reloaded.online_profiles["gemini"]["api_key"] == "AIza-gemini-key"
    assert reloaded.online_profiles["gemini"]["reasoning_effort"] == "high"
    assert reloaded.online_profiles["claude"]["api_key"] == "sk-ant-claude-key"
    dlg.close()

    # 3. 验证 Anthropic 原生 Messages API（含 adaptive thinking + effort）
    captured: list[dict] = []

    class AnthropicOkResp:
        status_code = 200
        reason = "OK"
        text = ""

        def json(self):
            return {
                "content": [
                    {"type": "thinking", "thinking": "step by step"},
                    {"type": "text", "text": r"\int_0^1 x^2 \, dx = \frac{1}{3}"},
                ]
            }

    def fake_anthropic_post(url, headers=None, json=None, timeout=None, allow_redirects=True):
        assert allow_redirects is False
        captured.append({"url": url, "headers": headers, "json": json})
        return AnthropicOkResp()

    monkeypatch.setattr("requests.post", fake_anthropic_post)
    img = Image.new("RGB", (80, 40), (255, 255, 255))
    client_ant = OnlineFormulaOCR(
        base_url="https://api.anthropic.com/v1",
        api_key="sk-ant-test",
        model="claude-haiku-5-5",
        reasoning_effort="medium",
    )
    res_ant = client_ant.recognize(img)
    assert r"\int_0^1" in res_ant.latex
    assert captured[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert captured[0]["headers"]["x-api-key"] == "sk-ant-test"
    assert captured[0]["json"]["thinking"] == {"type": "adaptive"}
    assert captured[0]["json"]["output_config"] == {"effort": "medium"}
    assert "temperature" not in captured[0]["json"]

    # 4. 验证不支持思考参数的模型返回 400 时自动剥离参数重试成功
    calls: list[dict] = []

    class RejectThinkingThenOk:
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self.status_code = 400 if idx == 0 else 200
            self.reason = "Bad Request" if idx == 0 else "OK"
            self.text = '{"error":{"message":"Unrecognized request argument supplied: reasoning_effort"}}' if idx == 0 else ""

        def json(self):
            return {"choices": [{"message": {"content": "a^2 + b^2 = c^2"}}]}

    def fake_fallback_post(url, headers=None, json=None, timeout=None, allow_redirects=True):
        assert allow_redirects is False
        idx = len(calls)
        calls.append(dict(json or {}))
        return RejectThinkingThenOk(idx)

    monkeypatch.setattr("requests.post", fake_fallback_post)
    client_oai = OnlineFormulaOCR(
        base_url="https://api.openai.com/v1",
        api_key="sk-oai",
        model="gpt-4o-mini",
        reasoning_effort="high",
    )
    res_oai = client_oai.recognize(img)
    assert res_oai.latex == "a^2+b^2=c^2"
    assert len(calls) == 2
    assert calls[0].get("reasoning_effort") == "high"
    assert "reasoning_effort" not in calls[1]


def test_online_presets_and_error_classification(monkeypatch) -> None:
    import requests
    from formula_ocr.online_ocr import (
        ONLINE_API_PRESETS,
        OnlineOCRError,
        classify_http_error,
        classify_request_exception,
        detect_preset_id,
        test_online_connection,
    )

    # 默认首选 DeepSeek deepseek-flash
    default_cfg = AppConfig()
    assert default_cfg.online_base_url == "https://api.deepseek.com"
    assert default_cfg.online_model == "deepseek-flash"
    assert ONLINE_API_PRESETS[0].id == "deepseek"
    assert ONLINE_API_PRESETS[0].default_model == "deepseek-flash"
    assert detect_preset_id("https://api.deepseek.com") == "deepseek"
    assert detect_preset_id("https://dashscope.aliyuncs.com/compatible-mode/v1") == "dashscope"
    assert detect_preset_id("https://my-proxy.local/v1") == "custom"

    # 各类 HTTP 与网络错误精准中文分类
    assert classify_http_error(401, '{"error":{"code":"invalid_api_key"}}').category == "auth"
    assert "余额不足" in classify_http_error(402, '{"error":{"message":"Insufficient Balance"}}').user_message
    assert classify_http_error(403, "forbidden").category == "permission"
    assert classify_http_error(404, '{"error":{"code":"model_not_found"}}').category == "not_found"
    assert classify_http_error(429, "rate limit").category == "rate_limit"
    assert classify_http_error(503, "unavailable").category == "server"
    assert classify_request_exception(requests.ReadTimeout("timed out"), 25).category == "timeout"
    assert classify_request_exception(requests.ConnectionError("refused"), 25).category == "network"

    # test_online_connection 成功与欠费拦截
    class OkResp:
        status_code = 200
        text = '{"choices":[{"message":{"content":"1"}}]}'
        reason = "OK"

        def json(self):
            return {"choices": [{"message": {"content": "1"}}]}

    monkeypatch.setattr("requests.post", lambda *a, **kw: OkResp())
    ok_msg = test_online_connection("https://api.deepseek.com", "sk-test", "deepseek-flash")
    assert "连接成功" in ok_msg

    class QuotaResp:
        status_code = 402
        text = '{"error":{"message":"Insufficient Balance"}}'
        reason = "Payment Required"

    monkeypatch.setattr("requests.post", lambda *a, **kw: QuotaResp())
    with pytest.raises(OnlineOCRError) as exc_info:
        test_online_connection("https://api.deepseek.com", "sk-test", "deepseek-flash")
    assert exc_info.value.category == "quota"


def test_updater_powershell_spawn_and_readme_changelog(monkeypatch, tmp_path: Path) -> None:
    import subprocess
    import sys

    from formula_ocr.updater import _powershell_spawn_flags

    if sys.platform == "win32":
        # 实测使用与 launch_installer_after_exit 完全一致的标志拉起 PowerShell，确认脚本真实执行
        marker = tmp_path / "ps_ran.txt"
        script = tmp_path / "check_spawn.ps1"
        script.write_text(f"Set-Content -Path '{marker}' -Value 'OK'\n", encoding="utf-8-sig")
        proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                str(script),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_powershell_spawn_flags(),
            close_fds=True,
        )
        proc.wait(timeout=10)
        assert proc.returncode == 0
        assert marker.is_file()
        assert marker.read_text(encoding="utf-8").strip() == "OK"

    # 验证构建脚本可自动从 README.md 提取对应版本的详细更新日志
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_release

    notes_151 = build_release.extract_changelog_notes("1.5.1")
    assert "CREATE_NO_WINDOW" in notes_151
    assert "README.md" in notes_151
    notes_150 = build_release.extract_changelog_notes("1.5.0")
    assert "Program Files" in notes_150

    # 验证更新弹窗富文本渲染：移除裸 Markdown 符号并转义恶意 HTML
    from formula_ocr.ui_main import render_release_notes_html

    rendered = render_release_notes_html(
        "- **修复渲染**：支持 `<svg>` 与 **粗体**\n  - 子项说明 `<script>alert(1)</script>`"
    )
    assert "**" not in rendered
    assert "`<svg>`" not in rendered
    assert "<b style='color:#0f172a;'>修复渲染</b>" in rendered
    assert "&lt;svg&gt;" in rendered
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered

    # 验证历史列表支持 Ctrl/Shift 多选（ExtendedSelection）、批量复制与批量删除
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QAbstractItemView, QApplication
    from formula_ocr.ui_main import MainWindow

    app = QApplication.instance() or QApplication([])
    copied_bucket: list[str] = []

    class DummyClipboard:
        def setText(self, text: str) -> None:
            copied_bucket.append(text)

        def text(self) -> str:
            return copied_bucket[-1] if copied_bucket else ""

    monkeypatch.setattr(QApplication, "clipboard", staticmethod(lambda: DummyClipboard()))

    store = HistoryStore(tmp_path / "hist_multi")
    r1 = store.add_record("a + b", b"\x89PNG\r\n\x1a\n1", "cpu", 10)
    r2 = store.add_record("c + d", b"\x89PNG\r\n\x1a\n2", "cpu", 12)
    r3 = store.add_record("e + f", b"\x89PNG\r\n\x1a\n3", "cpu", 15)

    win = MainWindow(
        app,
        config=AppConfig(auto_check_update=False, minimize_to_tray=False),
        store=store,
        auto_preload=False,
    )
    try:
        assert win.history_list.selectionMode() == QAbstractItemView.SelectionMode.ExtendedSelection
        assert win.history_list.count() == 3

        # 模拟多选前 2 条并验证计数徽章、批量复制与批量删除
        win.history_list.item(0).setSelected(True)
        win.history_list.item(1).setSelected(True)
        assert "已选 2 / 3" == win.history_count_label.text()
        selected = win._get_selected_history_records()
        assert [r.id for r in selected] == [r3.id, r2.id]

        win._copy_history_records(selected, "inline")
        assert copied_bucket[-1] == "$e + f$\n$c + d$"

        win._delete_selected_history(confirm=False)
        assert win.history_list.count() == 1
        remaining = store.list_records()
        assert [r.id for r in remaining] == [r1.id]
    finally:
        win._force_quit = True
        win._shutting_down = True
        win._preview_timer.stop()
        win.preview_widget.cleanup()
        win._hotkey_mgr.cleanup()
        win._tray.hide()
        win.close()


def test_updater_proxy_routing_and_parallel_chunk_download(monkeypatch, tmp_path: Path) -> None:
    import re as _re
    import formula_ocr.updater as upd

    raw_url = "https://github.com/876679875/FormulaOCR/releases/download/v1.5.4/FormulaOCR-v1.5.4-Update.exe"
    # 系统代理开启时（prefer_direct=True），官方直连应排第 1，避免绕行限速公共站
    direct_first = build_candidate_urls(raw_url, prefer_direct=True)
    assert direct_first[0] == raw_url
    assert len(direct_first) >= 2

    # 显式填写自定义镜像时，即便 prefer_direct=True 也优先自定义镜像
    custom_first = build_candidate_urls(
        raw_url, github_mirror="https://my-cdn.example/", prefer_direct=True
    )
    assert custom_first[0] == f"https://my-cdn.example/{raw_url}"
    assert custom_first[1] == raw_url

    # 模拟 4 线程动态小分片队列下载（缩小阈值以便单测快速验证）
    payload = b"MZ" + (b"FormulaOCR-Parallel-Chunk-Test-Data-" * 8000)
    expected_sha = compute_sha256_bytes(payload)
    monkeypatch.setattr(upd, "_PARALLEL_MIN_BYTES", 32 * 1024)
    monkeypatch.setattr(upd, "_DYNAMIC_CHUNK_BYTES", 64 * 1024)
    monkeypatch.setattr(upd, "_PROBE_SAMPLE_BYTES", 16 * 1024)
    monkeypatch.setattr(upd, "has_system_proxy", lambda: True)

    seen_ranges: list[str] = []
    seen_urls: list[str] = []

    class RangeResp:
        def __init__(self, status_code: int, data: bytes, headers: dict[str, str], url: str) -> None:
            self.status_code = status_code
            self._data = data
            self.headers = headers
            self.url = url

        def iter_content(self, chunk_size: int = 8192):
            for i in range(0, len(self._data), chunk_size):
                yield self._data[i : i + chunk_size]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_get(url: str, headers=None, **kwargs):
        rng = (headers or {}).get("Range", "")
        seen_ranges.append(rng)
        seen_urls.append(url)
        m = _re.match(r"^bytes=(\d+)-(\d+)$", rng)
        assert m is not None
        start, end = int(m.group(1)), int(m.group(2))
        slice_bytes = payload[start : end + 1]
        # 模拟 gh-proxy 首包快但带宽略低，官方直连高吞吐
        resolved = (
            "https://release-assets.githubusercontent.com/signed-v161"
            if url == raw_url or "release-assets.githubusercontent.com" in url
            else url
        )
        return RangeResp(
            206,
            slice_bytes,
            {
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(slice_bytes)),
                "Content-Range": f"bytes {start}-{end}/{len(payload)}",
            },
            resolved,
        )

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.Session.get", lambda self, url, **kw: fake_get(url, **kw))
    progress_msgs: list[str] = []
    out = download_update_asset(
        UpdateAsset(
            name="FormulaOCR-v1.6.1-Update.exe",
            url=raw_url,
            sha256=expected_sha,
            size=len(payload),
            kind="patch",
        ),
        version="1.6.1",
        dest_dir=tmp_path,
        progress_cb=lambda cur, tot, msg: progress_msgs.append(msg),
    )
    assert out.is_file()
    assert out.read_bytes() == payload
    assert compute_sha256(out) == expected_sha
    # 探测采样 Range + 多个动态小分片并发请求，且最终合并完整无损
    assert any(r.startswith("bytes=0-") for r in seen_ranges)
    assert len(seen_ranges) >= 5
    assert any("线程" in m for m in progress_msgs)
    assert any("release-assets.githubusercontent.com" in u for u in seen_urls)


def compute_sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def test_updater_failed_probe_not_treated_as_unprobed(monkeypatch, tmp_path: Path) -> None:
    import formula_ocr.updater as upd

    raw_url = "https://github.com/876679875/FormulaOCR/releases/download/v1.6.5/FormulaOCR-v1.6.5-Update.exe"
    urls_default = build_candidate_urls(raw_url, prefer_direct=False)
    assert urls_default[0].startswith("https://edgeone.gh-proxy.org/")
    assert not any("ghfast.top" in u for u in urls_default)

    total = 5 * 1024 * 1024
    fake_sha = "b" * 64
    asset = UpdateAsset(
        name="FormulaOCR-v1.6.5-Update.exe",
        url=raw_url,
        sha256=fake_sha,
        size=total,
        kind="patch",
    )

    def fake_probe(url: str, **kwargs):
        if "edgeone.gh-proxy.org" in url:
            return (True, url, total, 600_000.0)
        raise ConnectionError("dead mirror")

    captured: dict[str, object] = {}

    def fake_parallel(range_sources, *, total, part_path, has_unprobed_fallbacks, **kwargs):
        captured["range_sources"] = list(range_sources)
        captured["has_unprobed_fallbacks"] = has_unprobed_fallbacks
        part_path.write_bytes(b"MZ" + b"0" * (total - 2))
        return total, fake_sha

    monkeypatch.setattr(upd, "has_system_proxy", lambda: False)
    monkeypatch.setattr(upd, "_probe_range_support", fake_probe)
    monkeypatch.setattr(upd, "_download_parallel_chunks", fake_parallel)

    out = download_update_asset(asset, version="1.6.5", dest_dir=tmp_path)
    assert out.is_file()
    assert captured["has_unprobed_fallbacks"] is False
    assert len(captured["range_sources"]) == 1
    assert "edgeone.gh-proxy.org" in captured["range_sources"][0][0]


def test_updater_check_concurrent_race_ignores_slow_raw(monkeypatch) -> None:
    import threading
    import time as _time
    import formula_ocr.updater as upd

    monkeypatch.setattr(upd, "_OFFICIAL_GRACE_SEC", 0.1)
    release_evt = threading.Event()
    fake_sha = "c" * 64
    fake_manifest = {
        "version": "1.6.6",
        "tag": "v1.6.6",
        "runtime_revision": 6,
        "notes": "fast check",
        "installer": {
            "name": "FormulaOCR-v1.6.6-Setup.exe",
            "url": "https://github.com/876679875/FormulaOCR/releases/download/v1.6.6/FormulaOCR-v1.6.6-Setup.exe",
            "sha256": fake_sha,
            "size": 10000,
        },
        "patch": {
            "name": "FormulaOCR-v1.6.6-Update.exe",
            "url": "https://github.com/876679875/FormulaOCR/releases/download/v1.6.6/FormulaOCR-v1.6.6-Update.exe",
            "sha256": fake_sha,
            "size": 2000,
        },
    }

    def fake_fetch(url: str, timeout=(3.0, 5.0)):
        if "raw.githubusercontent.com" in url:
            release_evt.wait(timeout=3.0)
            raise TimeoutError("slow raw")
        return fake_manifest

    monkeypatch.setattr(upd, "_fetch_json", fake_fetch)
    t0 = _time.monotonic()
    try:
        res = check_for_updates(current_version="1.6.5", current_runtime_revision=6)
        dt = _time.monotonic() - t0
    finally:
        release_evt.set()

    assert res.has_update is True
    assert res.latest is not None and res.latest.version == "1.6.6"
    assert 0.09 <= dt < 1.0


def _manifest(version="1.6.7"):
    tag = f"v{version}"
    data = {"version": version, "tag": tag, "runtime_revision": RUNTIME_REVISION}
    for kind, suffix in (("installer", "Setup"), ("patch", "Update")):
        name = f"FormulaOCR-{tag}-{suffix}.exe"
        data[kind] = {
            "name": name,
            "url": f"https://github.com/876679875/FormulaOCR/releases/download/{tag}/{name}",
            "sha256": "a" * 64,
        }
    return data


def test_manifest_asset_binding_and_release_marker():
    data = _manifest()
    assert parse_manifest(data).selected_asset.kind == "patch"
    assert parse_manifest(dict(data, tag="V1.6.7")) is None
    assert parse_manifest({k: v for k, v in data.items() if k != "tag"}) is None
    for kind, other in (("installer", "patch"), ("patch", "installer")):
        for change in ({"name": data[other]["name"]}, {"url": data[other]["url"]},
                       {"url": data[kind]["url"] + "?mirror"}, {"kind": other},
                       {"url": _manifest("1.6.8")[kind]["url"]}):
            assert parse_manifest({**data, kind: {**data[kind], **change}}) is None

    assets = [{"name": data[k]["name"], "browser_download_url": data[k]["url"]}
              for k in ("installer", "patch")]
    sums = {a["name"]: "b" * 64 for a in assets}
    marker = "<!-- runtime_revision: 6 -->"
    for body, rev in [(marker, 6), ("runtime_revision: 6", 0), ("<!-- runtime_revision=6 -->", 0),
                      ("<!-- runtime_revision: 6x -->", 0), ("", 0),
                      (marker + "\n<!-- runtime_revision: 7 -->", 0)]:
        info = parse_github_release({"tag_name": data["tag"], "body": body, "assets": assets},
                                    sha256_map=sums, current_runtime_revision=6)
        assert info.runtime_revision == rev
        assert info.selected_asset.kind == ("patch" if rev else "installer")


def test_official_source_grace_and_daemon_probes(monkeypatch):
    import threading
    import formula_ocr.updater as upd

    api_started = threading.Event()
    threads = []

    def fetch(url, **kwargs):
        threads.append(threading.current_thread())
        if "jsdelivr" in url:
            return _manifest()
        if "api.github" in url:
            api_started.set()
            raise TimeoutError
        assert api_started.wait(1)
        return _manifest("1.6.8")

    monkeypatch.setattr(upd, "_fetch_json", fetch)
    result = check_for_updates(current_version="1.6.6")
    assert result.latest.source == "github-raw" and result.latest.version == "1.6.8"

    def offline(url, **kwargs):
        if "jsdelivr" in url:
            return _manifest("1.6.6")
        raise TimeoutError

    monkeypatch.setattr(upd, "_fetch_json", offline)
    with pytest.raises(RuntimeError, match="无法确认官方最新版本"):
        check_for_updates(current_version="1.6.6")

    def probe(url, **kwargs):
        threads.append(threading.current_thread())
        return True, url, 100, 10

    monkeypatch.setattr(upd, "_probe_range_support", probe)
    assert len(upd._rank_candidates_by_speed(["a", "b"])) == 2
    assert len(threads) == 5 and all(t.daemon for t in threads)

    # 退出时取消后台更新检查应立即中断，不阻塞等待超时。
    slow_evt = threading.Event()
    cancel_evt = threading.Event()

    def hang_fetch(url, **kwargs):
        slow_evt.wait(timeout=3.0)
        raise TimeoutError("hang")

    monkeypatch.setattr(upd, "_fetch_json", hang_fetch)
    threading.Timer(0.1, cancel_evt.set).start()
    import time as _time
    t0 = _time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="已取消检查更新"):
            check_for_updates(current_version="1.6.6", timeout=6.0, cancel_event=cancel_evt)
    finally:
        slow_evt.set()
    assert _time.monotonic() - t0 < 1.5


class _Stream:
    def __init__(self, status, *chunks, **headers):
        self.status_code = status
        self.headers = headers
        self.chunks = chunks

    def iter_content(self, chunk_size):
        yield from self.chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


@pytest.mark.parametrize("status", [200, 403, 416])
def test_range_incompatible_retries_same_url(monkeypatch, tmp_path, status):
    import formula_ocr.updater as upd

    payload = b"MZabcdef"
    url = _manifest()["patch"]["url"]
    asset = UpdateAsset("FormulaOCR-v1.6.7-Update.exe", url, compute_sha256_bytes(payload), len(payload), "patch")
    monkeypatch.setattr(upd, "_PARALLEL_MIN_BYTES", 1)
    monkeypatch.setattr(upd, "build_candidate_urls", lambda *a, **kw: [url])
    monkeypatch.setattr(upd, "_probe_range_support", lambda u: (True, u, len(payload), 10))
    calls = []

    def get(u, **kw):
        calls.append((u, kw["headers"].get("Range")))
        return _Stream(status) if calls[-1][1] else _Stream(200, payload)

    monkeypatch.setattr(upd.requests.Session, "get", lambda self, u, **kw: get(u, **kw))
    monkeypatch.setattr(upd.requests, "get", get)
    assert download_update_asset(asset, version="1.6.7", dest_dir=tmp_path).read_bytes() == payload
    assert calls == [(url, "bytes=0-7"), (url, None)]


def test_download_bounds_before_write(monkeypatch, tmp_path):
    import formula_ocr.updater as upd

    path = tmp_path / "file.part"
    url = "https://example.org/test"
    assert upd._UNKNOWN_SIZE_LIMIT == 512 * 1024 * 1024
    monkeypatch.setattr(upd, "_UNKNOWN_SIZE_LIMIT", 6)
    for expected, limit in ((4, 4), (0, 6)):
        monkeypatch.setattr(upd.requests, "get", lambda *a, **k: _Stream(200, b"MZ", b"12345"))
        with pytest.raises(RuntimeError, match="大小上限"):
            upd._download_single_stream(url, expected_size=expected, part_path=path,
                                        source_label="", has_more_candidates=False, progress_cb=None, cancel_event=None)
        assert path.read_bytes() == b"MZ" and path.stat().st_size <= limit

    for cr, err in [("bytes 1-4/4", "Content-Range"), ("bytes 0-2/4", "Content-Range"),
                    ("bytes 0-3/9", "Content-Range"), ("", "Content-Range"), ("bytes 0-3/4", "超出")]:
        resp = _Stream(206, b"MZ123", **{"Content-Range": cr})
        monkeypatch.setattr(upd.requests.Session, "get", lambda *a, **k: resp)
        with pytest.raises(RuntimeError, match=err):
            upd._download_parallel_chunks([(url, "")], total=4, part_path=path,
                                          has_unprobed_fallbacks=False, progress_cb=None, cancel_event=None)
        assert path.read_bytes() == bytes(4)


def test_mixed_hash_failure_retries_healthy_source(monkeypatch, tmp_path):
    import formula_ocr.updater as upd

    good, bad = b"MZok", b"MZxx"
    url = _manifest()["patch"]["url"]
    mirror = "https://example.org/file"
    asset = UpdateAsset("FormulaOCR-v1.6.7-Update.exe", url, compute_sha256_bytes(good), len(good), "patch")
    monkeypatch.setattr(upd, "_PARALLEL_MIN_BYTES", 1)
    monkeypatch.setattr(upd, "_rank_candidates_by_speed", lambda *a, **kw: [
        (u, (True, u, 4, 100), "ok") for u in (mirror, url)
    ])
    attempts = []

    def parallel(sources, *, part_path, tried_urls_out, **kw):
        urls = [u for u, _ in sources]
        attempts.append(urls)
        tried_urls_out.update(urls)
        content = good if urls == [url] else bad
        part_path.write_bytes(content)
        return len(content), compute_sha256_bytes(content)

    monkeypatch.setattr(upd, "_download_parallel_chunks", parallel)
    monkeypatch.setattr(upd.requests, "get", lambda *a, **kw: _Stream(200, bad))
    assert download_update_asset(asset, version="1.6.7", dest_dir=tmp_path).read_bytes() == good
    assert attempts == [[mirror, url], [url]]
    assert not list(tmp_path.rglob("*.part"))


def test_online_url_and_redirects(monkeypatch):
    import formula_ocr.online_ocr as online

    for url in ("https://example.org/v1", "http://localhost:8080", "http://127.0.0.1/v1", "http://[::1]:4000"):
        assert online.validate_online_base_url(url + "/") == url
    for url in ("http://example.org", "http://localhost.evil", "http://localhost@evil", "http://127.0.0.2",
                "http://[::1]evil", "https://", "ftp://localhost", "https://host:bad", "http://localhost\\@evil"):
        with pytest.raises(online.OnlineOCRError):
            online.validate_online_base_url(url)

    calls = []

    def redirect(url, **kwargs):
        calls.append((url, kwargs["allow_redirects"]))
        return _Stream(307)

    monkeypatch.setattr(online.requests, "get", redirect)
    monkeypatch.setattr(online.requests, "post", redirect)
    for url, error in (("http://example.org", "HTTPS"), ("https://example.org/v1", "重定向")):
        with pytest.raises(online.OnlineOCRError, match=error):
            online.fetch_available_models(url, "key")
        with pytest.raises(online.OnlineOCRError, match=error):
            online.test_online_connection(url, "key", "model")
        with pytest.raises(online.OnlineOCRError, match=error):
            OnlineFormulaOCR(url, "key", "model").recognize(Image.new("RGB", (32, 32)))
    assert len(calls) == 3 and all(not follow and u.startswith("https://") for u, follow in calls)


@pytest.mark.parametrize("anthropic", [False, True])
def test_online_truncation_and_connection_body(monkeypatch, anthropic):
    import formula_ocr.online_ocr as online

    url = "https://api.anthropic.com/v1" if anthropic else "https://example.org/v1"
    data = ({"content": [{"type": "text", "text": "x+"}], "stop_reason": "max_tokens"} if anthropic
            else {"choices": [{"message": {"content": "x+"}, "finish_reason": "length"}]})
    response = MagicMock(status_code=200, text="")
    response.json.return_value = data
    monkeypatch.setattr(online.requests, "post", lambda *a, **kw: response)
    with pytest.raises(online.OnlineOCRError, match="截断"):
        OnlineFormulaOCR(url, "key", "m").recognize(Image.new("RGB", (48, 32)))
    field = "content" if anthropic else "choices"
    assert "连接成功" in online.test_online_connection(url, "key", "m")
    for invalid in ([], {}, {field: []}, {field: "bad"}, {field: [None]}, {field: [{"wrong": 1}]},
                    {**data, "error": {"code": 401}}):
        response.json.return_value = invalid
        with pytest.raises(online.OnlineOCRError):
            online.test_online_connection(url, "key", "m")
    response.json.side_effect = ValueError("HTML")
    with pytest.raises(online.OnlineOCRError, match="JSON"):
        online.test_online_connection(url, "key", "m")


def test_bold_scripts_and_nested_alignment():
    assert strip_bold_latex(r"\mathbf{A^T}^2+\mathbf{x_i}_k") == r"{A^T}^2+{x_i}_k"
    assert strip_bold_latex(r"\bm{ab} ^2+\boldsymbol{\alpha}_j") == r"{ab} ^2+\alpha_j"
    for matrix in (r"\begin{bmatrix}a&b\end{bmatrix}", r"\begin{bmatrix}a&b\\c&d\end{bmatrix}"):
        assert post_process_latex(r"\begin{aligned}A &=" + matrix + r"\end{aligned}") == "A=" + matrix
    assert post_process_latex(r"\begin{aligned}a&=x\&y\end{aligned}") == r"a=x\&y"
    assert r"\begin{aligned}" in post_process_latex(r"\begin{aligned}a&=b\\c&=d\end{aligned}")


def test_local_eos_empty_and_stale_model(monkeypatch):
    from formula_ocr.ocr_engine import _OnnxMfrRunner, StaleModelLoadError

    runner = object.__new__(_OnnxMfrRunner)
    runner._prepare_pixel_values = MagicMock(return_value=None)
    runner._encoder = MagicMock()
    runner._decoder = MagicMock()
    runner._tokenizer = MagicMock()
    runner._enc_input_name, runner._dec_ids_name, runner._dec_enc_name = "input", "ids", "enc"
    runner._decoder_start_token_id, runner._eos_token_id, runner._max_new_tokens = 0, 2, 2
    runner._decoder.run.return_value = [np.array([[[0, 1, 0]]])]
    img = Image.new("RGB", (32, 32))
    with pytest.raises(RuntimeError, match="截断"):
        runner.recognize(img)
    runner._tokenizer.decode.assert_not_called()
    runner._decoder.run.side_effect = [[np.array([[[0, 1, 0]]])], [np.array([[[0, 0, 1]]])]]
    runner._tokenizer.decode.return_value = "x"
    assert runner.recognize(img) == "x"

    engine = FormulaOCREngine(device_mode="cpu")

    def load_old(*a, **kw):
        engine.configure(model_dir="new")
        return MagicMock()

    monkeypatch.setattr(engine, "_build_backend_model", load_old)
    with pytest.raises(StaleModelLoadError):
        engine.load()
    assert not engine.is_loaded
    assert engine.configure(hf_endpoint="https://example.org")
    engine._model = MagicMock()
    engine._model.recognize.return_value = r"\hat{}"
    with pytest.raises(RuntimeError, match="为空"):
        engine.recognize(img)


def test_model_write_probe_preserves_existing_file(tmp_path, monkeypatch):
    from formula_ocr.ocr_engine import REQUIRED_MODEL_FILES

    probe = tmp_path / ".write_probe"
    probe.write_bytes(b"keep")

    def download(**kw):
        for name in REQUIRED_MODEL_FILES:
            (Path(kw["local_dir"]) / name).write_bytes(b"model")

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    engine = FormulaOCREngine(model_dir=str(tmp_path))
    assert Path(engine._ensure_model_files()) == tmp_path
    assert probe.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".write_probe_*"))


def test_history_image_boundary_and_migration(tmp_path):
    store = HistoryStore(tmp_path / "new")
    rec = store.add_record("x", b"new", "cpu", 1)
    local = Path(rec.image_path)
    old = tmp_path / local.name
    old.write_bytes(b"old")
    outside = store.data_dir / "private.png"
    outside.write_bytes(b"private")
    assert store.resolve_image_path("../private.png") is None
    assert store.resolve_image_path(str(outside)) is None
    with store._connect() as conn:
        conn.execute("UPDATE history SET image_path=?", (str(outside),))
    assert store.list_records()[0].image_path == ""
    with store._connect() as conn:
        conn.execute("UPDATE history SET image_path=?", (str(old),))
    assert store.resolve_image_path(str(old)) == local
    store.clear()
    assert not local.exists() and old.read_bytes() == b"old" and outside.read_bytes() == b"private"


def test_legacy_key_migration_single_copy(tmp_path):
    import json

    config = tmp_path / "config.json"
    config.write_text('{"online_api_key":"legacy-key","online_base_url":"https://api.openai.com/v1"}')
    cfg = AppConfig.load(tmp_path)
    assert cfg.online_provider == "openai"
    cfg.save(tmp_path)
    raw = config.read_text(encoding="utf-8")
    assert raw.count("legacy-key") == 1 and json.loads(raw)["online_api_key"] == ""
    assert cfg.online_api_key == AppConfig.load(tmp_path).online_api_key == "legacy-key"
    cfg.online_api_key = ""
    cfg.save(tmp_path)
    assert AppConfig.load(tmp_path).online_api_key == ""


@pytest.fixture
def qt_app(monkeypatch):
    from PySide6.QtWidgets import QApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("definition", [r"\def\ocrIsolation{Z}", r"\newcommand{\ocrIsolation}{Z}"])
def test_mathjax_macro_isolation(qt_app, definition):
    from formula_ocr.preview import _MathJaxSvgEngine

    engine = _MathJaxSvgEngine()
    same_formula = engine.render(definition + r"\ocrIsolation")
    assert same_formula.ok and same_formula.svg == engine.render("Z").svg
    # 未定义命令在 lite 包中以红色文本呈现。使用独立引擎作为未定义时的对照，避免缓存命中。
    following = engine.render(r"\ocrIsolation+1")
    fresh = _MathJaxSvgEngine().render(r"\ocrIsolation+1")
    assert following.ok and following.svg == fresh.svg != engine.render("Z+1").svg


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    import formula_ocr.ui_main as ui

    monkeypatch.setattr(ui.GlobalHotkeyManager, "register", lambda self, key: (True, "ok"))
    monkeypatch.setattr(ui.AppConfig, "save", lambda cfg: None)
    win = ui.MainWindow(qt_app, config=AppConfig(auto_check_update=False, minimize_to_tray=False),
                        store=HistoryStore(tmp_path), auto_preload=False)
    try:
        yield win
    finally:
        if not win.is_shutting_down:
            win._app = MagicMock()
            win.quit_application()
        win.deleteLater()
        qt_app.processEvents()


def test_screenshot_half_open_and_close_once(qt_app):
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtGui import QCloseEvent, QPixmap
    from formula_ocr.screenshot import _ScreenOverlay, MultiScreenCaptureController

    snap = QPixmap(200, 200)
    snap.setDevicePixelRatio(1.5)
    overlay = _ScreenOverlay(qt_app.primaryScreen(), snap)
    captured = []
    overlay.captured.connect(lambda pm: captured.append(pm.size()))
    a, b = QPoint(3, 5), QPoint(18, 23)
    for start, end in [(a, b), (b, a)]:
        overlay._origin, overlay._current = start, end
        assert overlay._selection_rect() == QRect(3, 5, 15, 18)
        overlay._dragging = True
        release = MagicMock()
        release.button.return_value = Qt.MouseButton.LeftButton
        release.position.return_value.toPoint.return_value = end
        overlay.mouseReleaseEvent(release)
    assert captured == [QRect(0, 0, 23, 26).size()] * 2

    controller = MultiScreenCaptureController()
    controller._active = True
    controller._overlays.append(overlay)
    overlay.cancelled.connect(controller._on_cancelled)
    events = []
    controller.cancelled.connect(lambda: events.append("cancel"))
    controller.captured.connect(lambda pm: events.append("capture"))
    overlay.cancelled.connect(lambda: events.append("close"))
    overlay.closeEvent(QCloseEvent())
    overlay.closeEvent(QCloseEvent())
    controller._on_cancelled()
    controller._on_captured(snap)
    assert not controller.is_active and events == ["cancel", "close"]


def test_delayed_capture_and_clipboard_priority(window, qt_app, monkeypatch):
    import formula_ocr.ui_main as ui
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap
    from PySide6.QtTest import QTest

    window.show()
    qt_app.processEvents()
    start = MagicMock()
    monkeypatch.setattr(window._capture_ctrl, "start", start)
    window.start_screenshot()
    window.start_screenshot()
    assert window._capture_pending and window._capture_timer.isActive()
    start.assert_not_called()
    window._capture_timer.stop()
    window._capture_timer.timeout.emit()
    start.assert_called_once()
    assert not window._capture_pending
    window.show()
    recognize = MagicMock()
    monkeypatch.setattr(window, "recognize_from_clipboard", recognize)
    clipboard = ui.QApplication.clipboard()
    for widget, read in ((window.history_search, window.history_search.text),
                         (window.latex_edit, window.latex_edit.toPlainText)):
        widget.setFocus()
        clipboard.setPixmap(QPixmap(10, 10))
        QTest.keyClick(widget, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        recognize.assert_called_once()
        clipboard.setText("native")
        QTest.keyClick(widget, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        assert read() == "native"
        recognize.assert_called_once()
        recognize.reset_mock()
    clipboard.clear()


def test_history_menu_deletes_original_ids(window, monkeypatch):
    from PySide6.QtCore import QPoint

    first = window._store.add_record("x", b"1", "cpu", 0)
    second = window._store.add_record("y", b"2", "cpu", 0)
    window._reload_history()
    window.history_list.setCurrentRow(0)

    def nested_event_loop(pos):
        window._reload_history(select_id=first.id)
        assert window._get_selected_history_records()[0].id == first.id
        return "删除此条记录"

    menu = MagicMock()
    menu.addAction.side_effect = lambda label: label
    menu.exec.side_effect = nested_event_loop
    monkeypatch.setattr("formula_ocr.ui_main.QMenu", lambda parent: menu)
    window._show_history_menu(QPoint(2, 2))
    assert [r.id for r in window._store.list_records()] == [first.id]
    assert window._current_record_id != second.id


def test_cancel_after_download_before_queued_success(qt_app, monkeypatch):
    import formula_ocr.ui_main as ui

    launch = MagicMock()
    monkeypatch.setattr(ui, "launch_installer_after_exit", launch)
    monkeypatch.setattr(ui, "can_auto_install", lambda: True)
    info = parse_manifest(_manifest())
    dlg = ui.UpdateDialog(info)
    dlg.show()
    monkeypatch.setattr(ui, "download_update_asset", lambda *a, **kw: Path("verified.exe"))
    dlg._on_primary_clicked()
    worker = dlg._dl_worker
    assert worker.wait(3000)
    # 成功已入队，GUI 尚未消费。
    dlg._on_primary_clicked()
    assert dlg._cancelled and worker._cancel_event.is_set()
    qt_app.processEvents()
    launch.assert_not_called()
    assert dlg.action_btn.isEnabled()
    dlg.reject()
    dlg.deleteLater()

    def cancel_during_return(*args, **kwargs):
        kwargs["cancel_event"].set()
        return Path("verified.exe")

    monkeypatch.setattr(ui, "download_update_asset", cancel_during_return)
    worker = ui._UpdateDownloadWorker(info)
    success = MagicMock()
    worker.finished_ok.connect(success)
    worker.run()
    success.assert_not_called()


def test_provider_switch_discards_late_success_and_failure(qt_app, monkeypatch):
    import formula_ocr.ui_main as ui

    monkeypatch.setattr(ui, "fetch_available_models", lambda *a: ["other-model"])
    monkeypatch.setattr(ui, "test_online_connection", lambda *a, **kw: "other-result")
    dlg = ui.SettingsDialog(AppConfig(online_api_key="test"))
    dlg._fetch_models()
    dlg._test_connection()
    fetch, test = dlg._fetch_worker, dlg._test_worker
    assert fetch.wait(3000) and test.wait(3000)
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("gemini"))
    expected = dlg.online_model_combo.currentText()
    qt_app.processEvents()
    fetch.failed.emit("late")
    test.failed.emit("late")
    assert dlg.online_model_combo.currentText() == expected and not dlg.model_fetch_hint.text()
    assert dlg.test_conn_btn.isEnabled() and dlg.fetch_models_btn.isEnabled()
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("deepseek"))
    fetch.finished_ok.emit(["stale-again"])
    assert dlg.online_model_combo.currentText() != "stale-again"
    dlg._fetch_models()
    assert dlg._fetch_worker.wait(3000)
    qt_app.processEvents()
    assert dlg.online_model_combo.currentText() == "other-model"
    dlg.reject()
    dlg.deleteLater()


def test_shutdown_waits_for_dialog_worker_and_stops_capture(window, qt_app, monkeypatch):
    import threading
    import formula_ocr.ui_main as ui

    started = threading.Event()
    events = []

    def downloading(*a, **kw):
        started.set()
        if kw["cancel_event"].wait(3):
            events.append("cancel")
        events.append("finished")
        return Path("ignored.exe")

    monkeypatch.setattr(ui, "download_update_asset", downloading)
    dlg = ui.UpdateDialog(parse_manifest(_manifest()), parent=window)
    dlg._on_primary_clicked()
    worker = dlg._dl_worker
    assert started.wait(2)
    assert worker in ui._ACTIVE_WORKERS
    window.show()
    window.start_screenshot()
    assert window._capture_pending
    window.set_before_quit_hook(lambda: events.append("ipc"))
    window._app = MagicMock()
    window._app.quit.side_effect = lambda: events.append("quit")
    window.quit_application()
    window.quit_application()
    assert events == ["cancel", "finished", "ipc", "quit"]
    assert not worker.isRunning() and not ui._ACTIVE_WORKERS
    assert not window._capture_timer.isActive() and not window._capture_pending


def test_model_reload_coalesces_config_changes(window, qt_app, monkeypatch):
    import threading

    started, resume = threading.Event(), threading.Event()
    builds = []

    def build(*a, **kw):
        builds.append(window._engine._model_dir)
        if len(builds) == 1:
            started.set()
            assert resume.wait(3)
        return MagicMock()

    monkeypatch.setattr(window._engine, "_build_backend_model", build)
    window._preload_model()
    old = window._load_worker
    assert started.wait(2)
    for path in ("before", "latest"):
        assert window._engine.configure(model_dir=path)
        window._preload_model(reload=True)
    window._on_model_loaded("cpu", "")
    assert window._reload_pending and "已就绪" not in window.hw_badge.text()
    resume.set()
    assert old.wait(3000)
    qt_app.processEvents()
    new = window._load_worker
    if new is not None:
        assert new is not old and new.wait(3000)
    qt_app.processEvents()
    assert builds == ["", "latest"] and window._engine.is_loaded
    assert "已就绪" in window.hw_badge.text() and not window._reload_pending


def test_settings_validation_hotkey_and_dialog_cleanup(window, monkeypatch):
    from dataclasses import replace
    import formula_ocr.ui_main as ui

    saved = []
    monkeypatch.setattr(ui.AppConfig, "save", lambda cfg: saved.append(cfg.hotkey))
    warn = MagicMock()
    monkeypatch.setattr(ui.QMessageBox, "warning", warn)
    register = MagicMock(side_effect=[(False, "occupied"), (True, "ok")])
    monkeypatch.setattr(window._hotkey_mgr, "register", register)
    old = window._config.hotkey
    new = replace(window._config, hotkey="Ctrl+Shift+F2")
    dlg = MagicMock()
    dlg.exec.return_value = ui.QDialog.DialogCode.Accepted
    dlg.build_config.side_effect = [replace(new, online_base_url="http://external.test"), replace(new), new]
    RealSettingsDialog = ui.SettingsDialog
    monkeypatch.setattr(ui, "SettingsDialog", lambda *a, **kw: dlg)
    window.open_settings()
    register.assert_not_called()
    assert not saved
    window.open_settings()
    assert saved == [old] and window._config.hotkey == old and warn.call_count == 2
    assert old in window.capture_btn.text() and old in window._tray.toolTip()
    window.open_settings()
    assert saved == [old, new.hotkey]
    assert new.hotkey in window.capture_btn.text() and new.hotkey in window._tray.toolTip()
    assert new.hotkey in window._tray.contextMenu().actions()[0].text()
    dlg.exec.side_effect = RuntimeError("dialog")
    with pytest.raises(RuntimeError, match="dialog"):
        window.open_settings()
    assert dlg.deleteLater.call_count == 4

    update = MagicMock()
    update.exec.side_effect = RuntimeError("update")
    with monkeypatch.context() as patch:
        patch.setattr(ui, "UpdateDialog", lambda *a, **kw: update)
        with pytest.raises(RuntimeError, match="update"):
            window._show_update_dialog(parse_manifest(_manifest()))
    assert not window._update_dialog_open
    update.deleteLater.assert_called_once()

    # 离线用户选 custom 预设且未填写 URL 与 Key 时，仍可正常保存其他设置；
    # 填写了 Key 却留空 URL，或填写非 HTTPS 外网 URL 时，则必须拦截。
    real_dlg = RealSettingsDialog(window._config, window)
    real_dlg.preset_combo.setCurrentIndex(real_dlg.preset_combo.findData("custom"))
    assert real_dlg.online_url_edit.text() == "" and real_dlg.online_key_edit.text() == ""
    real_dlg._validate_and_accept()
    assert real_dlg.result() == ui.QDialog.DialogCode.Accepted
    custom_cfg = real_dlg.build_config()
    assert custom_cfg.online_provider == "custom" and custom_cfg.online_base_url == ""

    real_dlg.setResult(0)
    real_dlg.online_key_edit.setText("sk-only-key")
    real_dlg._validate_and_accept()
    assert real_dlg.result() == 0

    real_dlg.online_key_edit.clear()
    real_dlg.online_url_edit.setText("http://external.test/v1")
    real_dlg._validate_and_accept()
    assert real_dlg.result() == 0
    real_dlg.deleteLater()

    dlg.exec.side_effect = None
    dlg.build_config.side_effect = [custom_cfg]
    window.open_settings()
    assert window._config.online_provider == "custom" and window._config.online_base_url == ""


def test_dynamic_labels_are_plain_text(window):
    from PySide6.QtCore import Qt
    from formula_ocr.ui_main import SettingsDialog, UpdateDialog

    settings = SettingsDialog(window._config, window)
    update = UpdateDialog(parse_manifest(_manifest()), parent=window)
    for label in (window.alert_label, window.hw_badge, window.meta_label, window.history_count_label,
                  window.preview_widget._message_label, settings.model_fetch_hint, update.status_label):
        assert label.textFormat() == Qt.TextFormat.PlainText
    settings.deleteLater()
    update.deleteLater()


def test_release_staging_and_reuse_validation(tmp_path, monkeypatch):
    import sys
    import os

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_release as build

    source, staged = tmp_path / "dist", tmp_path / "stage"
    internal = source / "_internal"
    internal.mkdir(parents=True)
    (source / "FormulaOCR.exe").write_bytes(b"MZ")
    if sys.platform == "win32":
        # 读取真实的 Windows 版本资源，损坏的 PE 不允许退回文件名推断。
        system_dll = Path(os.environ["SystemRoot"]) / "System32" / "kernel32.dll"
        assert build.read_exe_file_version(system_dll)[0] >= 6
        with pytest.raises(OSError):
            build.read_exe_file_version(source / "FormulaOCR.exe")
    monkeypatch.setattr(build, "read_exe_file_version", lambda path: (1, 6, 5, 0))
    with pytest.raises(RuntimeError, match="FileVersion"):
        build.verify_reused_dist(source, "1.6.6")
    monkeypatch.setattr(build, "read_exe_file_version", lambda path: (1, 6, 6, 0))
    for name in ("assets/mathjax/tex-svg-lite.js", "PySide6/Qt6Svg.dll"):
        with pytest.raises(FileNotFoundError, match="关键资源"):
            build.verify_reused_dist(source, "1.6.6")
        path = internal / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"resource")
    build.verify_reused_dist(source, "1.6.6")
    build.stage_clean_dist(source, staged)
    assert (staged / "_internal/runtime_revision.txt").read_text() == str(build.RUNTIME_REVISION)
    assert not (internal / "runtime_revision.txt").exists()
    (internal / "runtime_revision.txt").write_text("0")
    with pytest.raises(RuntimeError, match="运行库版本"):
        build.verify_reused_dist(source, "1.6.6")


def test_installer_and_release_workflow_guards():
    root = Path(__file__).resolve().parents[1]
    setup = (root / "installer/formula_ocr.iss").read_text(encoding="utf-8")
    patch = (root / "installer/formula_ocr_patch.iss").read_text(encoding="utf-8")
    assert "UninstallString" not in setup and "Exec(" not in setup and "[InstallDelete]" not in setup
    assert "CopyDirectoryRecursive" in setup and "RenameFile(InternalDir, BackupDir)" in setup
    before, after = setup.split("CurStep = ssPostInstall")
    for action in ("DelTree(BackupDir", "RegDeleteKeyIncludingSubkeys", "SaveStringToFile"):
        assert action not in before and action in after
    rollback = after.split("procedure DeinitializeSetup")[1]
    assert "not InstallSucceeded" in rollback and "RenameFile(BackupDir, InternalDir)" in rollback
    assert "LoadStringFromFile" in patch and "Trim(String(Revision)) = '{#MyRuntimeRevision}'" in patch
    assert "else if ('{#MyRuntimeRevision}' = '6')" in patch
    for file in (r"assets\mathjax\tex-svg-lite.js", r"PySide6\Qt6Svg.dll"):
        assert file in patch
    workflow = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "运行库版本" in workflow and "Setup.exe 覆盖安装" in workflow
    assert workflow.index("return [version]$version") < workflow.index("Copy-Item -Force release_out/latest.json")


def test_workflow_version_guard_compares_numeric_components(tmp_path):
    import json
    import subprocess
    import sys
    import textwrap

    if sys.platform != "win32":
        pytest.skip("需要 Windows PowerShell")
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/release.yml").read_text(encoding="utf-8")
    start = workflow.index("          if (Test-Path -LiteralPath latest.json)")
    end = workflow.index("          Copy-Item -Force release_out/latest.json", start)
    guard = textwrap.dedent(workflow[start:end]) + "\nWrite-Output 'can-sync'"
    (tmp_path / "release_out").mkdir()
    (tmp_path / "latest.json").write_text(json.dumps({"version": "1.10.2"}))
    for version, allowed in (("1.9.99", False), ("1.10.1", False), ("1.10.2", True), ("1.10.10", True)):
        (tmp_path / "release_out/latest.json").write_text(json.dumps({"version": version}))
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", guard],
                                cwd=tmp_path, capture_output=True, check=True, timeout=10)
        assert (b"can-sync" in result.stdout) == allowed


def test_updater_rechecks_file_after_process_exit(tmp_path, monkeypatch):
    import subprocess
    import sys
    import formula_ocr.updater as upd

    if sys.platform != "win32":
        pytest.skip("需要 Windows PowerShell")
    package = tmp_path / "package.dat"
    package.write_bytes(b"verified")
    digest = compute_sha256(package)
    monkeypatch.setattr(upd, "can_auto_install", lambda: True)
    monkeypatch.setattr(upd, "get_default_data_dir", lambda: tmp_path)
    monkeypatch.setattr(upd, "get_app_root_dir", lambda: tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(upd.subprocess, "Popen", MagicMock())
        script = upd.launch_installer_after_exit(package, expected_sha256=digest)
    package.write_bytes(b"changed after verification")
    # 保留实际等待、CLR 哈希计算与退出码逻辑，仅替换进程查询、弹窗和启动操作。
    def _patch_script(script_path: Path) -> None:
        source = script_path.read_text(encoding="utf-8-sig")
        begin = source.index("function Show-Alert")
        end = source.index("$exitCode = 0")
        patched = source[:begin] + """function Get-Process { return $null }
function Show-Alert([string]$title, [string]$body, [int]$icon) { [Console]::Out.WriteLine('alert:' + $title + ':' + $body) }
function Start-Process { [Console]::Out.WriteLine('launched'); return [pscustomobject]@{ ExitCode = 0 } }

""" + source[end:]
        script_path.write_text(patched, encoding="utf-8-sig")

    _patch_script(script)
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        cwd=tmp_path, capture_output=True, timeout=15,
    )
    assert result.returncode == 3, (result.returncode, result.stdout, result.stderr)
    assert b"SHA-256" in result.stdout and b"launched" not in result.stdout

    # 校验通过路径：文件未被篡改时应正常启动安装并返回 0。
    package.write_bytes(b"verified")
    with monkeypatch.context() as patch:
        patch.setattr(upd.subprocess, "Popen", MagicMock())
        ok_script = upd.launch_installer_after_exit(package, expected_sha256=digest)
    _patch_script(ok_script)
    ok_result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(ok_script)],
        cwd=tmp_path, capture_output=True, timeout=15,
    )
    assert ok_result.returncode == 0, (ok_result.returncode, ok_result.stdout, ok_result.stderr)
    assert b"launched" in ok_result.stdout and b"alert:" not in ok_result.stdout
