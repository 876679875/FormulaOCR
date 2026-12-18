"""应用内自动更新模块：版本检测、国内镜像回退下载、SHA-256 校验与安装包静默升级。"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import requests

from . import GITHUB_REPO, RUNTIME_REVISION, __version__
from .storage import get_app_root_dir, get_default_data_dir

AssetKind = Literal["patch", "installer"]
ProgressCallback = Callable[[int, int, str], None]

# 内置国内 GitHub 下载加速候选前缀（仅在有 SHA-256 校验保护时用于加速大文件）
DEFAULT_GITHUB_MIRRORS: tuple[str, ...] = (
    "https://gh-proxy.com/",
    "https://ghfast.top/",
)

_GITHUB_URL_PREFIXES = (
    "https://github.com/",
    "https://raw.githubusercontent.com/",
    "https://objects.githubusercontent.com/",
)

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


def parse_version(version: str) -> tuple[int, ...]:
    """将语义化版本号解析为整数元组（如 'v1.2.3' -> (1, 2, 3)）。"""
    cleaned = normalize_version(version)
    if not cleaned:
        return (0,)
    # 忽略 -beta/+build 等预发布后缀用于主版本段比较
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


def _normalize_mirror_prefix(prefix: str) -> str:
    cleaned = (prefix or "").strip()
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    return cleaned.rstrip("/") + "/"


def build_candidate_urls(
    raw_url: str,
    github_mirror: str = "",
    *,
    allow_public_mirrors: bool = True,
) -> list[str]:
    """按「自定义镜像 -> 内置镜像 -> 原始直连」生成去重后的候选下载地址列表。"""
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
                candidates.append(_normalize_mirror_prefix(mirror) + url)

    candidates.append(url)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _parse_asset_dict(data: dict | None, kind: AssetKind) -> UpdateAsset | None:
    if not isinstance(data, dict):
        return None
    url = str(data.get("url") or "").strip()
    name = str(data.get("name") or "").strip()
    if not url or not name:
        return None
    sha256 = str(data.get("sha256") or "").strip().lower()
    try:
        size = int(data.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    return UpdateAsset(name=name, url=url, sha256=sha256, size=size, kind=kind)


def select_best_asset(
    installer_asset: UpdateAsset | None,
    patch_asset: UpdateAsset | None,
    remote_runtime_revision: int,
    current_runtime_revision: int = RUNTIME_REVISION,
) -> UpdateAsset | None:
    """底层运行环境一致时优先选用轻量增量包，否则使用完整安装包。"""
    if (
        patch_asset is not None
        and remote_runtime_revision > 0
        and remote_runtime_revision == current_runtime_revision
    ):
        return patch_asset
    return installer_asset or patch_asset


def parse_manifest(
    payload: dict,
    *,
    repo: str = GITHUB_REPO,
    current_runtime_revision: int = RUNTIME_REVISION,
    source: str = "manifest",
) -> UpdateInfo | None:
    """解析仓库 latest.json 清单数据。"""
    if not isinstance(payload, dict):
        return None
    version = normalize_version(str(payload.get("version") or ""))
    if not version:
        return None
    tag = str(payload.get("tag") or f"v{version}").strip()
    notes = str(payload.get("notes") or "").strip()
    release_url = str(
        payload.get("release_url")
        or f"https://github.com/{repo}/releases/tag/{tag}"
    ).strip()
    try:
        runtime_rev = int(payload.get("runtime_revision") or 1)
    except (TypeError, ValueError):
        runtime_rev = 1

    installer_asset = _parse_asset_dict(payload.get("installer"), "installer")
    patch_asset = _parse_asset_dict(payload.get("patch"), "patch")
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
            filename = Path(m.group(2).strip()).name
            result[filename] = digest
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
    if not version:
        return None
    notes = str(payload.get("body") or "").strip()
    release_url = str(
        payload.get("html_url")
        or f"https://github.com/{repo}/releases/tag/{tag}"
    ).strip()

    # 若 Release 说明中附带 <!-- runtime_revision:2 --> 标记则读取
    rev_match = re.search(r"runtime_revision\s*[:=]\s*(\d+)", notes)
    runtime_rev = int(rev_match.group(1)) if rev_match else current_runtime_revision

    hashes = sha256_map or {}
    installer_asset: UpdateAsset | None = None
    patch_asset: UpdateAsset | None = None

    for item in payload.get("assets") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        url = str(item.get("browser_download_url") or "").strip()
        size = int(item.get("size") or 0)
        if not name or not url or not name.lower().endswith(".exe"):
            continue
        lower = name.lower()
        digest = hashes.get(name, "")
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
    """检查最新版本：优先国内 CDN 直连 latest.json，失败回退 GitHub Releases API。"""
    errors: list[str] = []

    raw_manifest_url = f"https://raw.githubusercontent.com/{repo}/main/latest.json"
    manifest_urls: list[str] = [
        f"https://cdn.jsdelivr.net/gh/{repo}@main/latest.json",
        *build_candidate_urls(raw_manifest_url, github_mirror),
    ]

    latest_info: UpdateInfo | None = None
    for url in manifest_urls:
        try:
            payload = _fetch_json(url, timeout=timeout)
            info = parse_manifest(
                payload,
                repo=repo,
                current_runtime_revision=current_runtime_revision,
                source="jsdelivr" if "jsdelivr" in url else "manifest",
            )
            if info is not None:
                latest_info = info
                break
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    if latest_info is None:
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
                    for sum_url in build_candidate_urls(
                        str(item["browser_download_url"]), github_mirror
                    ):
                        try:
                            r = requests.get(
                                sum_url,
                                headers={"User-Agent": _USER_AGENT},
                                timeout=timeout,
                            )
                            if r.status_code == 200:
                                sha_map = parse_sha256_sums(r.text)
                                break
                        except Exception:
                            continue
                    break

            latest_info = parse_github_release(
                payload,
                repo=repo,
                sha256_map=sha_map,
                current_runtime_revision=current_runtime_revision,
            )
        except Exception as exc:
            errors.append(f"{api_url}: {exc}")

    if latest_info is None:
        summary = errors[-1] if errors else "未找到可用的发布版本"
        raise RuntimeError(f"检查更新失败：{summary}")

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


def download_update_asset(
    asset: UpdateAsset,
    *,
    version: str,
    github_mirror: str = "",
    dest_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """下载安装包并进行 PE 文件头与 SHA-256 完整性校验。"""
    if not asset.url or not asset.name:
        raise ValueError("更新文件信息不完整")

    target_root = dest_dir or (get_default_data_dir() / "updates" / normalize_version(version))
    target_root.mkdir(parents=True, exist_ok=True)
    final_path = target_root / asset.name
    part_path = target_root / f"{asset.name}.part"

    # 若本地已存在且 SHA-256 吻合，直接复用缓存
    if final_path.exists() and asset.sha256:
        if compute_sha256(final_path) == asset.sha256.lower():
            size = final_path.stat().st_size
            if progress_cb:
                progress_cb(size, size, "已校验本地缓存安装包")
            return final_path

    # 无 SHA-256 校验值时禁止走不受信任的第三方公共镜像，仅允许直连或用户显式配置的镜像
    allow_public = bool(asset.sha256)
    candidates = build_candidate_urls(
        asset.url,
        github_mirror=github_mirror,
        allow_public_mirrors=allow_public,
    )

    last_error = "未知下载错误"
    for idx, url in enumerate(candidates, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消下载")

        source_tag = f"线路 {idx}/{len(candidates)}"
        if progress_cb:
            progress_cb(0, asset.size, f"正在连接下载节点（{source_tag}）...")

        try:
            with requests.get(
                url,
                headers={"User-Agent": _USER_AGENT},
                stream=True,
                timeout=(12, 35),
                allow_redirects=True,
            ) as resp:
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
                            fp.close()
                            part_path.unlink(missing_ok=True)
                            raise RuntimeError("已取消下载")
                        if not chunk:
                            continue
                        if not first_chunk_checked:
                            first_chunk_checked = True
                            if asset.name.lower().endswith(".exe") and not chunk.startswith(b"MZ"):
                                raise RuntimeError("下载内容不是有效的 Windows 安装程序")
                        fp.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total, f"正在下载（{source_tag}）...")

            if downloaded <= 0:
                part_path.unlink(missing_ok=True)
                last_error = "下载文件为空"
                continue

            actual_sha = hasher.hexdigest().lower()
            if asset.sha256 and actual_sha != asset.sha256.lower():
                part_path.unlink(missing_ok=True)
                last_error = "安装包 SHA-256 校验不匹配，已拒绝安装并尝试下一线路"
                continue

            if final_path.exists():
                final_path.unlink(missing_ok=True)
            part_path.replace(final_path)
            if progress_cb:
                progress_cb(downloaded, downloaded, "下载与校验完成")
            return final_path

        except RuntimeError as exc:
            if "已取消下载" in str(exc):
                raise
            part_path.unlink(missing_ok=True)
            last_error = str(exc)
        except Exception as exc:
            part_path.unlink(missing_ok=True)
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
) -> str:
    """生成退出后等待释放文件锁 -> 静默运行 Inno Setup 安装包 -> 重启主程序的脚本。"""
    def _ps_quote(p: Path) -> str:
        return "'" + str(p).replace("'", "''") + "'"

    return f"""$ErrorActionPreference = 'Stop'
$installer = {_ps_quote(installer_path)}
$installDir = {_ps_quote(install_dir)}
$appExe = {_ps_quote(exe_path)}
$logFile = {_ps_quote(log_path)}
$oldPid = {int(pid)}

function Write-Log([string]$msg) {{
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Add-Content -Path $logFile -Value "[$ts] $msg" -Encoding UTF8 -ErrorAction SilentlyContinue
}}

try {{
    Write-Log "Updater started. Waiting for PID $oldPid to exit..."
    $deadline = (Get-Date).AddSeconds(25)
    while ((Get-Date) -lt $deadline) {{
        $proc = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
        if (-not $proc) {{ break }}
        Start-Sleep -Milliseconds 300
    }}
    Start-Sleep -Milliseconds 600

    $dirArg = '/DIR="' + $installDir + '"'
    $args = @('/SILENT', '/SP-', '/SUPPRESSMSGBOXES', '/NORESTART', '/CLOSEAPPLICATIONS', $dirArg)
    Write-Log ("Launching installer: " + $installer + " " + ($args -join ' '))

    $p = Start-Process -FilePath $installer -ArgumentList $args -Wait -PassThru
    Write-Log ("Installer exited with code: " + $p.ExitCode)

    if ($p.ExitCode -eq 0) {{
        Remove-Item -Path $installer -Force -ErrorAction SilentlyContinue
    }}
}} catch {{
    Write-Log ("Updater error: " + $_.Exception.Message)
}} finally {{
    if (Test-Path $appExe) {{
        Write-Log "Starting FormulaOCR..."
        Start-Process -FilePath $appExe -WorkingDirectory $installDir
    }}
    Remove-Item -Path $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""


def launch_installer_after_exit(installer_path: Path) -> Path:
    """拉起独立后台更新脚本，由调用方紧接着退出主程序以释放文件锁。"""
    if not can_auto_install():
        raise RuntimeError("当前为源码开发模式，不支持原地覆盖安装，请前往 Release 页面下载安装包。")
    if not installer_path.exists():
        raise FileNotFoundError(f"安装包不存在：{installer_path}")

    install_dir = get_app_root_dir()
    exe_path = Path(sys.executable).resolve()
    data_dir = get_default_data_dir()
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "updater.log"

    script_dir = data_dir / "updates"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / "apply_update.ps1"

    script_content = build_updater_powershell_script(
        installer_path=installer_path.resolve(),
        install_dir=install_dir,
        exe_path=exe_path,
        pid=os.getpid(),
        log_path=log_path,
    )
    # 带 UTF-8 BOM，确保 Windows PowerShell 5.1 正确解析中文路径
    script_path.write_text(script_content, encoding="utf-8-sig")

    flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )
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
        creationflags=flags,
        close_fds=True,
    )
    return script_path
