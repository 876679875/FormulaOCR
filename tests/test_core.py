"""核心逻辑单元测试：导出格式化、存储持久化、热键解析、图像预处理与硬件回退。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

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
        install_dir=Path(r"C:\Users\Test User\FormulaOCR"),
        exe_path=Path(r"C:\Users\Test User\FormulaOCR\FormulaOCR.exe"),
        pid=12345,
        log_path=tmp_path / "updater.log",
        inno_log_path=tmp_path / "inno.log",
    )
    assert "/SILENT" in script
    assert "/RESTARTEXITCODE=3010" in script
    assert "/DIR=" in script
    assert "$oldPid = 12345" in script
    assert "if (-not $exited)" in script
    assert "if ($code -eq 0)" in script

    # 模拟 check_for_updates 优先命中 jsDelivr manifest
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
    chk = check_for_updates(current_version="1.2.0", current_runtime_revision=1)
    assert chk.has_update is True
    assert chk.latest is not None
    assert chk.latest.source in ("github-raw", "jsdelivr")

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

    def fake_anthropic_post(url, headers=None, json=None, timeout=None):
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

    def fake_fallback_post(url, headers=None, json=None, timeout=None):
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
    assert dt < 1.0
