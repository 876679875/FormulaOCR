"""应用内自动更新模块：官方源版本检测、镜像回退下载、强制 SHA-256 校验与安装包静默升级。"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlparse

import requests

from . import GITHUB_REPO, RUNTIME_REVISION, __version__
from .storage import get_app_root_dir, get_default_data_dir

AssetKind = Literal["patch", "installer"]
ProgressCallback = Callable[[int, int, str], None]

# 内置国内 GitHub 下载加速候选前缀（仅用于传输有官方 SHA-256 校验保护的安装包二进制，不用于获取清单）
DEFAULT_GITHUB_MIRRORS: tuple[str, ...] = (
    "https://gh-proxy.com/",
    "https://ghfast.top/",
)

_GITHUB_URL_PREFIXES = (
    "https://github.com/",
    "https://raw.githubusercontent.com/",
    "https://objects.githubusercontent.com/",
)

_STRICT_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_USER_AGENT = f"FormulaOCR/{__version__}"


@dataclass(frozen=True)
class UpdateAsset:
    name: str
    url: str
    sha256: str = ""
    size: int = 0
    kind: AssetKind = "installer"


@dataclass(frozen=True)
class UpdateInfo:
    version: str
    tag: str
    notes: str
    release_url: str
    runtime_revision: int
    selected_asset: UpdateAsset
    installer_asset: UpdateAsset | None = None
    patch_asset: UpdateAsset | None = None
    source: str = ""


@dataclass(frozen=True)
class UpdateCheckResult:
    has_update: bool
    current_version: str
    latest: UpdateInfo | None = None


def normalize_version(version: str) -> str:
    """去除版本号前导 v/V 与多余空白。"""
    return (version or "").strip().lstrip("vV").strip()


def is_valid_version(version: str) -> bool:
    """严格校验版本号符合 X.Y.Z 格式，防止路径穿越或异常标签注入。"""
    return bool(_STRICT_VERSION_RE.fullmatch(normalize_version(version)))


def is_valid_sha256(digest: str) -> bool:
    """严格校验 64 位十六进制 SHA-256 摘要。"""
    return bool(_SHA256_RE.fullmatch((digest or "").strip().lower()))


def parse_version(version: str) -> tuple[int, ...]:
    """将语义化版本号解析为整数元组（如 'v1.2.3' -> (1, 2, 3)）。"""
    cleaned = normalize_version(version)
    if not cleaned:
        return (0,)
    main_part = re.split(r"[-+]", cleaned, maxsplit=1)[0]
    nums = re.findall(r"\d+", main_part)
    if not nums:
        return (0,)
    return tuple(int(n) for n in nums)


def is_newer_version(remote_version: str, current_version: str = __version__) -> bool:
    """判断远端版本号是否严格高于本地版本号。"""
    r = parse_version(remote_version)
    c = parse_version(current_version)
    max_len = max(len(r), len(c))
    r_pad = r + (0,) * (max_len - len(r))
    c_pad = c + (0,) * (max_len - len(c))
    return r_pad > c_pad


def is_trusted_release_url(url: str, repo: str = GITHUB_REPO) -> bool:
    """仅允许本仓库 GitHub Releases HTTPS 地址。"""
    cleaned = (url or "").strip()
    expected_prefix = f"https://github.com/{repo}/releases"
    if not cleaned.startswith(expected_prefix):
        return False
    parsed = urlparse(cleaned)
    return parsed.scheme == "https" and parsed.netloc.lower() == "github.com"


def is_trusted_asset_url(url: str, repo: str = GITHUB_REPO) -> bool:
    """仅允许本仓库 GitHub Releases 下载地址。"""
    cleaned = (url or "").strip()
    expected_prefix = f"https://github.com/{repo}/releases/download/"
    if not cleaned.startswith(expected_prefix):
        return False
    parsed = urlparse(cleaned)
    return parsed.scheme == "https" and parsed.netloc.lower() == "github.com"


def safe_local_installer_name(version: str, kind: AssetKind) -> str:
    """由客户端根据已校验版本和包类型生成固定安全文件名，不信任远端原始路径名。"""
    ver = normalize_version(version)
    if not is_valid_version(ver):
        raise ValueError(f"非法版本号格式：{version!r}")
    suffix = "Update" if kind == "patch" else "Setup"
    return f"FormulaOCR-v{ver}-{suffix}.exe"


def _normalize_mirror_prefix(prefix: str) -> str:
    cleaned = (prefix or "").strip()
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    parsed = urlparse(cleaned)
    if parsed.scheme != "https" or not parsed.netloc:
        return ""
    return cleaned.rstrip("/") + "/"


def build_candidate_urls(
    raw_url: str,
    github_mirror: str = "",
    *,
    allow_public_mirrors: bool = True,
) -> list[str]:
    """按「自定义 HTTPS 镜像 -> 内置镜像 -> 原始直连」生成去重后的候选下载地址列表。"""
    url = (raw_url or "").strip()
    if not url:
        return []

    is_github = url.startswith(_GITHUB_URL_PREFIXES)
    candidates: list[str] = []

    if is_github:
        custom = _normalize_mirror_prefix(github_mirror)
        if custom:
            candidates.append(custom + url)
        if allow_public_mirrors:
            for mirror in DEFAULT_GITHUB_MIRRORS:
                norm = _normalize_mirror_prefix(mirror)
                if norm:
                    candidates.append(norm + url)

    candidates.append(url)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _parse_asset_dict(
    data: dict | None,
    kind: AssetKind,
    *,
    repo: str = GITHUB_REPO,
) -> UpdateAsset | None:
    if not isinstance(data, dict):
        return None
    url = str(data.get("url") or "").strip()
    name = str(data.get("name") or "").strip()
    if not url or not name:
        return None
    if not is_trusted_asset_url(url, repo=repo):
        return None
    # 拒绝包含目录分隔符、盘符或父目录引用的异常远端文件名
    if "/" in name or "\\" in name or ":" in name or ".." in name:
        return None
    sha256 = str(data.get("sha256") or "").strip().lower()
    if not is_valid_sha256(sha256):
        return None
    try:
        size = int(data.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    if size < 0:
        size = 0
    return UpdateAsset(name=name, url=url, sha256=sha256, size=size, kind=kind)


def select_best_asset(
    installer_asset: UpdateAsset | None,
    patch_asset: UpdateAsset | None,
    remote_runtime_revision: int | None,
    current_runtime_revision: int = RUNTIME_REVISION,
) -> UpdateAsset | None:
    """仅当双方运行库版本明确、有效且一致时选用增量包；否则仅允许使用完整安装包。"""
    if (
        patch_asset is not None
        and remote_runtime_revision is not None
        and remote_runtime_revision > 0
        and current_runtime_revision > 0
        and remote_runtime_revision == current_runtime_revision
    ):
        return patch_asset
    return installer_asset


def parse_manifest(
    payload: dict,
    *,
    repo: str = GITHUB_REPO,
    current_runtime_revision: int = RUNTIME_REVISION,
    source: str = "manifest",
) -> UpdateInfo | None:
    """解析仓库 latest.json 清单数据（严格校验版本、URL 白名单与必填 SHA-256）。"""
    if not isinstance(payload, dict):
        return None
    version = normalize_version(str(payload.get("version") or ""))
    if not is_valid_version(version):
        return None
    tag = str(payload.get("tag") or f"v{version}").strip()
    if normalize_version(tag) != version:
        return None
    notes = str(payload.get("notes") or "").strip()
    default_release_url = f"https://github.com/{repo}/releases/tag/{tag}"
    raw_release_url = str(payload.get("release_url") or default_release_url).strip()
    release_url = (
        raw_release_url
        if is_trusted_release_url(raw_release_url, repo=repo)
        else default_release_url
    )

    try:
        runtime_rev = int(payload.get("runtime_revision") or 0)
    except (TypeError, ValueError):
        runtime_rev = 0

    installer_asset = _parse_asset_dict(payload.get("installer"), "installer", repo=repo)
    patch_asset = _parse_asset_dict(payload.get("patch"), "patch", repo=repo)
    selected = select_best_asset(
        installer_asset,
        patch_asset,
        remote_runtime_revision=runtime_rev,
        current_runtime_revision=current_runtime_revision,
    )
    if selected is None:
        return None

    return UpdateInfo(
        version=version,
        tag=tag,
        notes=notes,
        release_url=release_url,
        runtime_revision=runtime_rev,
        selected_asset=selected,
        installer_asset=installer_asset,
        patch_asset=patch_asset,
        source=source,
    )


def parse_sha256_sums(text: str) -> dict[str, str]:
    """解析标准 SHA256SUMS.txt（'<hash>  <filename>'）。"""
    result: dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if m:
            digest = m.group(1).lower()
            raw_name = m.group(2).strip()
            if "/" in raw_name or "\\" in raw_name or ":" in raw_name or ".." in raw_name:
                continue
            result[raw_name] = digest
    return result


def parse_github_release(
    payload: dict,
    *,
    repo: str = GITHUB_REPO,
    sha256_map: dict[str, str] | None = None,
    current_runtime_revision: int = RUNTIME_REVISION,
) -> UpdateInfo | None:
    """解析 GitHub Releases API `/releases/latest` 响应。"""
    if not isinstance(payload, dict):
        return None
    tag = str(payload.get("tag_name") or "").strip()
    version = normalize_version(tag)
    if not is_valid_version(version):
        return None
    notes = str(payload.get("body") or "").strip()
    default_release_url = f"https://github.com/{repo}/releases/tag/{tag}"
    raw_release_url = str(payload.get("html_url") or default_release_url).strip()
    release_url = (
        raw_release_url
        if is_trusted_release_url(raw_release_url, repo=repo)
        else default_release_url
    )

    # 必须显式读取 runtime_revision，缺失时记为 0（未知），确保回退到完整安装包而非盲选增量包
    rev_match = re.search(r"runtime_revision\s*[:=]\s*(\d+)", notes)
    runtime_rev = int(rev_match.group(1)) if rev_match else 0

    hashes = sha256_map or {}
    installer_asset: UpdateAsset | None = None
    patch_asset: UpdateAsset | None = None

    for item in payload.get("assets") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        url = str(item.get("browser_download_url") or "").strip()
        try:
            size = int(item.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        if not name or not url or not name.lower().endswith(".exe"):
            continue
        if "/" in name or "\\" in name or ":" in name or ".." in name:
            continue
        if not is_trusted_asset_url(url, repo=repo):
            continue
        digest = hashes.get(name, "").strip().lower()
        if not is_valid_sha256(digest):
            continue
        lower = name.lower()
        if "update" in lower or "patch" in lower:
            patch_asset = UpdateAsset(
                name=name, url=url, sha256=digest, size=size, kind="patch"
            )
        elif "setup" in lower or installer_asset is None:
            installer_asset = UpdateAsset(
                name=name, url=url, sha256=digest, size=size, kind="installer"
            )

    selected = select_best_asset(
        installer_asset,
        patch_asset,
        remote_runtime_revision=runtime_rev,
        current_runtime_revision=current_runtime_revision,
    )
    if selected is None:
        return None

    return UpdateInfo(
        version=version,
        tag=tag,
        notes=notes,
        release_url=release_url,
        runtime_revision=runtime_rev,
        selected_asset=selected,
        installer_asset=installer_asset,
        patch_asset=patch_asset,
        source="github-api",
    )


def _fetch_json(url: str, timeout: float = 8.0) -> dict:
    resp = requests.get(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json, application/vnd.github+json",
            "Cache-Control": "no-cache",
        },
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    data = resp.json()
    if not isinstance(data, dict):
        raise RuntimeError("返回内容不是 JSON 对象")
    return data


def check_for_updates(
    *,
    current_version: str = __version__,
    current_runtime_revision: int = RUNTIME_REVISION,
    repo: str = GITHUB_REPO,
    github_mirror: str = "",
    timeout: float = 8.0,
) -> UpdateCheckResult:
    """检查最新版本：优先直连实时 GitHub 源，国内不可达时回退 jsDelivr CDN，并防范过期缓存屏蔽新版。"""
    del github_mirror  # 元数据与 SHA-256 严格禁走第三方代理，仅下载大文件时使用镜像
    errors: list[str] = []
    candidates_found: list[UpdateInfo] = []

    # 优先尝试实时无 12 小时缓存延迟的 GitHub raw；失败时再走国内直连友好的 jsDelivr CDN
    cache_bust = int(time.time())
    manifest_sources: list[tuple[str, str]] = [
        ("github-raw", f"https://raw.githubusercontent.com/{repo}/main/latest.json?_t={cache_bust}"),
        ("jsdelivr", f"https://cdn.jsdelivr.net/gh/{repo}@main/latest.json"),
    ]

    for src_name, url in manifest_sources:
        try:
            payload = _fetch_json(url, timeout=timeout)
            info = parse_manifest(
                payload,
                repo=repo,
                current_runtime_revision=current_runtime_revision,
                source=src_name,
            )
            if info is not None:
                candidates_found.append(info)
                # 若实时源已命中，或 CDN 已检测到高于当前的新版本，无需多余请求
                if src_name == "github-raw" or is_newer_version(info.version, current_version):
                    break
            else:
                errors.append(f"{url}: 清单版本或 SHA-256 摘要无效")
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    # 若尚未获得更新版本（或仅命中了可能过期的 CDN 缓存），再复核官方 GitHub Releases API
    best_so_far = (
        max(candidates_found, key=lambda x: parse_version(x.version))
        if candidates_found
        else None
    )
    need_api_check = best_so_far is None or (
        best_so_far.source == "jsdelivr" and not is_newer_version(best_so_far.version, current_version)
    )

    if need_api_check:
        api_url = f"https://api.github.com/repos/{repo}/releases/latest"
        try:
            payload = _fetch_json(api_url, timeout=timeout)
            sha_map: dict[str, str] = {}
            for item in payload.get("assets") or []:
                if (
                    isinstance(item, dict)
                    and str(item.get("name") or "").lower() == "sha256sums.txt"
                    and item.get("browser_download_url")
                ):
                    sum_url = str(item["browser_download_url"]).strip()
                    if is_trusted_asset_url(sum_url, repo=repo):
                        r = requests.get(
                            sum_url,
                            headers={"User-Agent": _USER_AGENT},
                            timeout=timeout,
                        )
                        if r.status_code == 200:
                            parsed_map = parse_sha256_sums(r.text)
                            if parsed_map:
                                sha_map = parsed_map
                    break

            api_info = parse_github_release(
                payload,
                repo=repo,
                sha256_map=sha_map,
                current_runtime_revision=current_runtime_revision,
            )
            if api_info is not None:
                candidates_found.append(api_info)
        except Exception as exc:
            errors.append(f"{api_url}: {exc}")

    if not candidates_found:
        summary = errors[-1] if errors else "未找到带有效 SHA-256 校验信息的发布版本"
        raise RuntimeError(f"检查更新失败：{summary}")

    latest_info = max(candidates_found, key=lambda x: parse_version(x.version))

    return UpdateCheckResult(
        has_update=is_newer_version(latest_info.version, current_version),
        current_version=normalize_version(current_version),
        latest=latest_info,
    )


def compute_sha256(file_path: Path) -> str:
    """流式计算本地文件 SHA-256 十六进制摘要。"""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def download_update_asset(
    asset: UpdateAsset,
    *,
    version: str,
    repo: str = GITHUB_REPO,
    github_mirror: str = "",
    dest_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """下载安装包并进行目录边界保护、PE 文件头、大小与必填 SHA-256 完整性校验。"""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("已取消下载")

    ver = normalize_version(version)
    if not is_valid_version(ver):
        raise ValueError(f"非法更新版本号：{version!r}")
    if not asset.url or not is_trusted_asset_url(asset.url, repo=repo):
        raise ValueError("更新下载地址不在受信任的仓库范围内")
    if not is_valid_sha256(asset.sha256):
        raise ValueError("更新包缺少合法的 SHA-256 摘要，已拒绝自动下载")

    expected_sha = asset.sha256.strip().lower()
    updates_root = (dest_dir or (get_default_data_dir() / "updates")).resolve()
    target_root = (updates_root / ver).resolve()
    if not target_root.is_relative_to(updates_root):
        raise ValueError("更新缓存目录越界")
    target_root.mkdir(parents=True, exist_ok=True)

    safe_name = safe_local_installer_name(ver, asset.kind)
    final_path = (target_root / safe_name).resolve()
    if not final_path.is_relative_to(target_root):
        raise ValueError("更新文件路径越界")

    # 缓存命中前也必须先检查取消状态，且同时校验大小与 SHA-256
    if final_path.exists():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消下载")
        cached_size = final_path.stat().st_size
        size_ok = asset.size <= 0 or cached_size == asset.size
        if size_ok and compute_sha256(final_path) == expected_sha:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消下载")
            if progress_cb:
                progress_cb(cached_size, cached_size, "已校验本地缓存安装包")
            return final_path

    candidates = build_candidate_urls(
        asset.url,
        github_mirror=github_mirror,
        allow_public_mirrors=True,
    )

    last_error = "未知下载错误"
    for idx, url in enumerate(candidates, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消下载")

        source_tag = f"线路 {idx}/{len(candidates)}"
        if progress_cb:
            progress_cb(0, asset.size, f"正在连接下载节点（{source_tag}）...")

        part_path = target_root / f"{safe_name}.{uuid.uuid4().hex[:8]}.part"
        try:
            with requests.get(
                url,
                headers={"User-Agent": _USER_AGENT},
                stream=True,
                timeout=(12, 35),
                allow_redirects=True,
            ) as resp:
                final_url = str(getattr(resp, "url", "") or url)
                if final_url and not final_url.startswith("https://"):
                    last_error = "下载重定向至非 HTTPS 地址，已拒绝"
                    continue

                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code}"
                    continue

                content_type = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in content_type:
                    last_error = "镜像返回了错误网页而非安装包"
                    continue

                try:
                    total = int(resp.headers.get("Content-Length") or asset.size or 0)
                except ValueError:
                    total = asset.size

                hasher = hashlib.sha256()
                downloaded = 0
                first_chunk_checked = False

                with part_path.open("wb") as fp:
                    for chunk in resp.iter_content(chunk_size=128 * 1024):
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("已取消下载")
                        if not chunk:
                            continue
                        if not first_chunk_checked:
                            first_chunk_checked = True
                            if not chunk.startswith(b"MZ"):
                                raise RuntimeError("下载内容不是有效的 Windows 安装程序")
                        fp.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total, f"正在下载（{source_tag}）...")

            if cancel_event is not None and cancel_event.is_set():
                _safe_unlink(part_path)
                raise RuntimeError("已取消下载")

            if downloaded <= 0:
                _safe_unlink(part_path)
                last_error = "下载文件为空"
                continue

            if asset.size > 0 and downloaded != asset.size:
                _safe_unlink(part_path)
                last_error = f"安装包大小不匹配（预期 {asset.size} 字节，实际 {downloaded} 字节）"
                continue

            actual_sha = hasher.hexdigest().lower()
            if actual_sha != expected_sha:
                _safe_unlink(part_path)
                last_error = "安装包 SHA-256 校验不匹配，已拒绝安装并尝试下一线路"
                continue

            if cancel_event is not None and cancel_event.is_set():
                _safe_unlink(part_path)
                raise RuntimeError("已取消下载")

            os.replace(part_path, final_path)
            if progress_cb:
                progress_cb(downloaded, downloaded, "下载与校验完成")
            return final_path

        except RuntimeError as exc:
            _safe_unlink(part_path)
            if "已取消下载" in str(exc):
                raise
            last_error = str(exc)
        except Exception as exc:
            _safe_unlink(part_path)
            last_error = str(exc)

    raise RuntimeError(f"所有下载线路均失败：{last_error}")


def can_auto_install() -> bool:
    """仅打包为冻结 exe 后允许执行应用内静默安装替换。"""
    return bool(getattr(sys, "frozen", False)) and sys.platform == "win32"


def build_updater_powershell_script(
    *,
    installer_path: Path,
    install_dir: Path,
    exe_path: Path,
    pid: int,
    log_path: Path,
    inno_log_path: Path,
) -> str:
    """生成安全升级脚本：确认旧进程真正退出 -> 静默安装并区分退出码 -> 仅成功时重启新版。"""
    def _ps_quote(p: Path) -> str:
        return "'" + str(p).replace("'", "''") + "'"

    return f"""$ErrorActionPreference = 'Stop'
$installer = {_ps_quote(installer_path)}
$installDir = {_ps_quote(install_dir)}
$appExe = {_ps_quote(exe_path)}
$logFile = {_ps_quote(log_path)}
$innoLog = {_ps_quote(inno_log_path)}
$oldPid = {int(pid)}

function Write-Log([string]$msg) {{
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Add-Content -Path $logFile -Value "[$ts] $msg" -Encoding UTF8 -ErrorAction SilentlyContinue
}}

function Show-Alert([string]$title, [string]$body, [int]$icon) {{
    try {{
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction SilentlyContinue
        [System.Windows.Forms.MessageBox]::Show($body, $title, 'OK', $icon) | Out-Null
    }} catch {{}}
}}

try {{
    Write-Log "Updater started. Waiting for PID $oldPid to exit..."
    $exited = $false
    $deadline = (Get-Date).AddSeconds(25)
    while ((Get-Date) -lt $deadline) {{
        $proc = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
        if (-not $proc) {{
            $exited = $true
            break
        }}
        Start-Sleep -Milliseconds 300
    }}

    if (-not $exited) {{
        Write-Log "ERROR: Timed out waiting for PID $oldPid to exit. Aborting installation."
        Show-Alert 'FormulaOCR 更新中止' ("等待旧版本退出超时，已中止自动安装。`n请手动关闭 FormulaOCR 后再运行安装包：`n" + $installer + "`n`n日志：" + $logFile) 48
        exit 2
    }}

    Start-Sleep -Milliseconds 700

    $dirArg = '/DIR="' + $installDir + '"'
    $logArg = '/LOG="' + $innoLog + '"'
    $args = @('/SILENT', '/SP-', '/SUPPRESSMSGBOXES', '/NORESTART', '/RESTARTEXITCODE=3010', '/CLOSEAPPLICATIONS', $logArg, $dirArg)
    Write-Log ("Launching installer: " + $installer + " " + ($args -join ' '))

    $p = Start-Process -FilePath $installer -ArgumentList $args -Wait -PassThru
    $code = $p.ExitCode
    Write-Log ("Installer exited with code: " + $code)

    if ($code -eq 0) {{
        Remove-Item -Path $installer -Force -ErrorAction SilentlyContinue
        if (Test-Path $appExe) {{
            Write-Log "Installation succeeded. Starting FormulaOCR..."
            Start-Process -FilePath $appExe -WorkingDirectory $installDir
        }}
    }} elseif ($code -eq 3010) {{
        Write-Log "Installation completed but Windows restart is required (exit 3010)."
        Remove-Item -Path $installer -Force -ErrorAction SilentlyContinue
        Show-Alert 'FormulaOCR 更新需重启系统' '新版文件已安装，需要重启电脑以完成系统文件替换。重启后再打开 FormulaOCR 即可。' 64
    }} else {{
        Write-Log ("ERROR: Installer failed with exit code " + $code + ". Keeping installer for diagnostics.")
        Show-Alert 'FormulaOCR 更新失败' ("安装程序返回错误码：" + $code + "`n已保留安装包供手动运行：`n" + $installer + "`n`n详细日志：" + $innoLog) 16
    }}
}} catch {{
    Write-Log ("Updater exception: " + $_.Exception.Message)
    Show-Alert 'FormulaOCR 更新异常' ("自动更新脚本发生异常：`n" + $_.Exception.Message + "`n`n日志：" + $logFile) 16
}} finally {{
    Remove-Item -Path $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""


def _powershell_spawn_flags() -> int:
    """Windows 下不能同时组合 CREATE_NO_WINDOW 与 DETACHED_PROCESS，否则 powershell.exe 会静默空退。"""
    return (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )


def launch_installer_after_exit(
    installer_path: Path,
    *,
    expected_sha256: str,
) -> Path:
    """执行前二次复核 SHA-256，拉起独立唯一更新脚本，由调用方紧接着退出主程序。"""
    if not can_auto_install():
        raise RuntimeError("当前为源码开发模式，不支持原地覆盖安装，请前往 Release 页面下载安装包。")
    resolved_installer = installer_path.resolve()
    if not resolved_installer.exists():
        raise FileNotFoundError(f"安装包不存在：{resolved_installer}")
    if not is_valid_sha256(expected_sha256):
        raise ValueError("缺少合法的 SHA-256 摘要，拒绝执行安装程序")
    if compute_sha256(resolved_installer) != expected_sha256.strip().lower():
        raise RuntimeError("安装包执行前二次 SHA-256 校验失败，已拒绝运行")

    install_dir = get_app_root_dir()
    exe_path = Path(sys.executable).resolve()
    data_dir = get_default_data_dir()
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    token = uuid.uuid4().hex[:8]
    log_path = log_dir / "updater.log"
    inno_log_path = log_dir / f"inno_setup_{stamp}_{token}.log"

    script_dir = data_dir / "updates"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / f"apply_update_{stamp}_{token}.ps1"

    script_content = build_updater_powershell_script(
        installer_path=resolved_installer,
        install_dir=install_dir,
        exe_path=exe_path,
        pid=os.getpid(),
        log_path=log_path,
        inno_log_path=inno_log_path,
    )
    # 带 UTF-8 BOM，确保 Windows PowerShell 5.1 正确解析中文路径
    script_path.write_text(script_content, encoding="utf-8-sig")

    subprocess.Popen(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-File",
            str(script_path),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=_powershell_spawn_flags(),
        close_fds=True,
    )
    return script_path
