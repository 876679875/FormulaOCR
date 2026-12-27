"""应用内自动更新模块：官方源版本检测、镜像回退下载、强制 SHA-256 校验与安装包静默升级。"""

from __future__ import annotations

import hashlib
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlparse
from urllib.request import getproxies

import requests

from . import GITHUB_REPO, RUNTIME_REVISION, __version__
from .storage import get_app_root_dir, get_default_data_dir

AssetKind = Literal["patch", "installer"]
ProgressCallback = Callable[[int, int, str], None]

# 内置国内 GitHub 下载加速候选前缀（仅用于传输有官方 SHA-256 校验保护的安装包二进制，不用于获取清单）
DEFAULT_GITHUB_MIRRORS: tuple[str, ...] = (
    "https://edgeone.gh-proxy.org/",
    "https://cdn.gh-proxy.org/",
    "https://hk.gh-proxy.org/",
    "https://gh-proxy.com/",
)

_GITHUB_URL_PREFIXES = (
    "https://github.com/",
    "https://raw.githubusercontent.com/",
    "https://objects.githubusercontent.com/",
)

_STRICT_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$", re.IGNORECASE)
_PARALLEL_MIN_BYTES = 4 * 1024 * 1024
_PARALLEL_WORKERS = 4
_OFFICIAL_GRACE_SEC = 1.2
_UNKNOWN_SIZE_LIMIT = 512 * 1024 * 1024
_DYNAMIC_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB 动态小分片，消除大块长尾拖慢
_PROBE_SAMPLE_BYTES = 256 * 1024  # 256 KB 真实吞吐测速样本
_OFFICIAL_CDN_PREF_FACTOR = 1.8  # GitHub 官方 CDN 无中段限流，给予稳定性加权
_SLOW_SPEED_WINDOW_SEC = 8.0
_SLOW_SPEED_THRESHOLD_BPS = 180 * 1024  # 180 KB/s，滑窗均速低于此值且有备选线路时自动切线
_USER_AGENT = f"FormulaOCR/{__version__}"


def has_system_proxy() -> bool:
    """检测当前环境是否配置了 HTTP/HTTPS/SOCKS 系统代理或环境变量代理。"""
    try:
        proxies = getproxies()
    except Exception:
        return False
    for key in ("https", "http", "all"):
        val = str(proxies.get(key) or "").strip()
        if val:
            return True
    return False


def describe_download_source(url: str, raw_url: str) -> str:
    """生成可读的下载线路简称（官方直连 / 镜像域名）。"""
    if url == raw_url:
        return "GitHub 官方"
    host = urlparse(url).netloc or "加速镜像"
    return host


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
    prefer_direct: bool = False,
) -> list[str]:
    """生成去重后的候选下载地址列表。

    - 若用户显式填写了自定义 HTTPS 镜像，始终排第 1；
    - prefer_direct=True（如检测到系统代理已开启）时，GitHub 官方直连优先于免费公共镜像；
    - 否则按「内置国内镜像 -> GitHub 官方直连」排序。
    """
    url = (raw_url or "").strip()
    if not url:
        return []

    is_github = url.startswith(_GITHUB_URL_PREFIXES)
    candidates: list[str] = []

    if is_github:
        custom = _normalize_mirror_prefix(github_mirror)
        if custom:
            candidates.append(custom + url)
        if prefer_direct:
            candidates.append(url)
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
    version: str,
    repo: str = GITHUB_REPO,
) -> UpdateAsset | None:
    if not isinstance(data, dict):
        return None
    name = safe_local_installer_name(version, kind)
    url = f"https://github.com/{repo}/releases/download/v{version}/{name}"
    if data.get("name") != name or data.get("url") != url or data.get("kind", kind) != kind:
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
    version = payload.get("version")
    if not isinstance(version, str) or not _STRICT_VERSION_RE.fullmatch(version):
        return None
    tag = payload.get("tag")
    if tag != f"v{version}":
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

    installer_asset = _parse_asset_dict(payload.get("installer"), "installer", version=version, repo=repo)
    patch_asset = _parse_asset_dict(payload.get("patch"), "patch", version=version, repo=repo)
    if ("installer" in payload and installer_asset is None) or ("patch" in payload and patch_asset is None):
        return None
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
    if not is_valid_version(version) or tag != f"v{version}":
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
    revisions = set(re.findall(r"<!--[ \t]+runtime_revision:[ \t]*([0-9]+)[ \t]+-->", notes))
    runtime_rev = int(revisions.pop()) if len(revisions) == 1 else 0

    hashes = sha256_map or {}
    installer_asset: UpdateAsset | None = None
    patch_asset: UpdateAsset | None = None

    for item in payload.get("assets") or []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str):
            continue
        data = {
            "name": name,
            "url": item.get("browser_download_url"),
            "size": item.get("size"),
            "sha256": hashes.get(name),
        }
        if name == safe_local_installer_name(version, "patch"):
            patch_asset = _parse_asset_dict(data, "patch", version=version, repo=repo)
        elif name == safe_local_installer_name(version, "installer"):
            installer_asset = _parse_asset_dict(data, "installer", version=version, repo=repo)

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


def _fetch_json(url: str, timeout: float | tuple[float, float] = (3.0, 5.0)) -> dict:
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
    cancel_event: threading.Event | None = None,
) -> UpdateCheckResult:
    """并发竞速检查最新版本：同时请求官方实时源与 jsDelivr CDN，彻底避免单节点多 IP 超时卡死几十秒。"""
    del github_mirror  # 元数据与 SHA-256 严格禁走第三方代理，仅下载大文件时使用镜像
    errors: list[str] = []
    candidates_found: list[UpdateInfo] = []

    req_timeout = (min(3.0, float(timeout)), min(5.0, float(timeout)))
    wall_deadline = time.monotonic() + max(float(timeout), 6.0)
    cache_bust = int(time.time())
    raw_url = f"https://raw.githubusercontent.com/{repo}/main/latest.json?_t={cache_bust}"
    cdn_url = f"https://cdn.jsdelivr.net/gh/{repo}@main/latest.json"
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"

    cdn_same_or_older_ready = threading.Event()

    def _query_manifest(src_name: str, url: str) -> tuple[str, UpdateInfo | None, str]:
        try:
            payload = _fetch_json(url, timeout=req_timeout)
            info = parse_manifest(
                payload,
                repo=repo,
                current_runtime_revision=current_runtime_revision,
                source=src_name,
            )
            if info is None:
                return (src_name, None, f"{url}: 清单版本或 SHA-256 摘要无效")
            return (src_name, info, "")
        except Exception as exc:
            return (src_name, None, f"{url}: {exc}")

    def _query_github_api() -> tuple[str, UpdateInfo | None, str]:
        try:
            payload = _fetch_json(api_url, timeout=req_timeout)
            tag_ver = normalize_version(str(payload.get("tag_name") or ""))
            if (
                is_valid_version(tag_ver)
                and not is_newer_version(tag_ver, current_version)
                and cdn_same_or_older_ready.is_set()
            ):
                return ("github-api-confirmed", None, "")

            sha_map: dict[str, str] = {}
            for item in payload.get("assets") or []:
                if (
                    isinstance(item, dict)
                    and str(item.get("name") or "").lower() == "sha256sums.txt"
                    and item.get("browser_download_url")
                ):
                    sum_url = str(item["browser_download_url"]).strip()
                    if sum_url == f"https://github.com/{repo}/releases/download/v{tag_ver}/SHA256SUMS.txt":
                        r = requests.get(
                            sum_url,
                            headers={"User-Agent": _USER_AGENT},
                            timeout=req_timeout,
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
            if api_info is None:
                return ("github-api", None, f"{api_url}: 发布资产缺少有效 SHA-256 校验信息")
            return ("github-api", api_info, "")
        except Exception as exc:
            return ("github-api", None, f"{api_url}: {exc}")

    responses: queue.Queue[tuple[str, UpdateInfo | None, str]] = queue.Queue()

    def _submit(query, *args) -> None:
        threading.Thread(target=lambda: responses.put(query(*args)), daemon=True).start()

    _submit(_query_manifest, "jsdelivr", cdn_url)
    _submit(_query_manifest, "github-raw", raw_url)
    pending = 2
    api_submitted = False
    official_confirmed = False
    while pending:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消检查更新")
        remaining = wall_deadline - time.monotonic()
        if remaining <= 0:
            break
        wait_step = min(0.2, remaining) if cancel_event is not None else remaining
        try:
            source, info, err = responses.get(timeout=wait_step)
        except queue.Empty:
            if cancel_event is not None and remaining > wait_step:
                continue
            break
        pending -= 1
        if err:
            errors.append(err)
        if info is not None:
            candidates_found.append(info)
        if source == "github-api-confirmed" or (source != "jsdelivr" and info is not None):
            official_confirmed = True
            break
        if source == "jsdelivr" and info is not None:
            if is_newer_version(info.version, current_version):
                wall_deadline = min(wall_deadline, time.monotonic() + _OFFICIAL_GRACE_SEC)
            else:
                cdn_same_or_older_ready.set()
        if not api_submitted and (source == "jsdelivr" or not pending):
            _submit(_query_github_api)
            pending += 1
            api_submitted = True

    if not candidates_found:
        summary = errors[-1] if errors else "未找到带有效 SHA-256 校验信息的发布版本"
        raise RuntimeError(f"检查更新失败：{summary}")

    # 官方清单优先，避免 CDN 的缓存或摘要覆盖官方结果。
    latest_info = max(candidates_found, key=lambda x: (x.source != "jsdelivr", parse_version(x.version)))
    if not official_confirmed and not is_newer_version(latest_info.version, current_version):
        raise RuntimeError("检查更新失败：无法确认官方最新版本，请稍后重试")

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


class _RangeUnsupported(RuntimeError):
    """节点拒绝或忽略 Range，可用原 URL 重试普通 GET。"""


def _probe_range_support(
    url: str,
    *,
    probe_bytes: int | None = None,
    timeout: tuple[float, float] = (4.0, 6.0),
) -> tuple[bool, str, int, float]:
    """通过 256 KB Range 采样探测节点是否支持并发分片、最终 HTTPS 链接、总大小与真实吞吐带宽（B/s）。"""
    target_bytes = _PROBE_SAMPLE_BYTES if probe_bytes is None else max(2, int(probe_bytes))
    sample_end = max(1, target_bytes - 1)
    with requests.get(
        url,
        headers={"User-Agent": _USER_AGENT, "Range": f"bytes=0-{sample_end}"},
        stream=True,
        timeout=timeout,
        allow_redirects=True,
    ) as resp:
        final_url = str(getattr(resp, "url", "") or url)
        if final_url and not final_url.startswith("https://"):
            raise RuntimeError("下载重定向至非 HTTPS 地址，已拒绝")
        if resp.status_code in (400, 403, 405, 416, 501):
            raise _RangeUnsupported(f"Range 探测返回 HTTP {resp.status_code}")
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {resp.status_code}")

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in content_type:
            raise RuntimeError("镜像返回了错误网页而非安装包")

        t_body = time.monotonic()
        read_deadline = t_body + 2.0
        bytes_read = 0
        first_checked = False
        for chunk in resp.iter_content(chunk_size=32 * 1024):
            if not chunk:
                continue
            if not first_checked:
                first_checked = True
                if len(chunk) < 2 or not chunk.startswith(b"MZ"):
                    raise RuntimeError("下载内容不是有效的 Windows 安装程序")
            bytes_read += len(chunk)
            if bytes_read >= target_bytes or time.monotonic() >= read_deadline:
                break

        if not first_checked:
            raise RuntimeError("下载内容不是有效的 Windows 安装程序")

        transfer_sec = max(0.015, time.monotonic() - t_body)
        throughput_bps = bytes_read / transfer_sec

        if resp.status_code == 206:
            cr = (resp.headers.get("Content-Range") or "").strip()
            m = _CONTENT_RANGE_RE.match(cr)
            if not m or tuple(map(int, m.groups()[:2])) != (0, min(sample_end, int(m[3]) - 1)):
                raise _RangeUnsupported("Range 探测 Content-Range 不匹配")
            return True, final_url, int(m[3]), throughput_bps
        try:
            total = int(resp.headers.get("Content-Length") or 0)
        except ValueError:
            total = 0
        return False, final_url, total, throughput_bps


def _download_parallel_chunks(
    range_sources: list[tuple[str, str]],
    *,
    total: int,
    part_path: Path,
    has_unprobed_fallbacks: bool,
    progress_cb: ProgressCallback | None,
    cancel_event: threading.Event | None,
    workers: int = _PARALLEL_WORKERS,
    tried_urls_out: set[str] | None = None,
) -> tuple[int, str]:
    """使用 4 线程动态小分片队列（每片 ≤ 4 MB）并发拉取，消除长尾掉速并支持中段无缝热切节点。"""
    if not range_sources:
        raise RuntimeError("缺少可用的分片下载线路")

    chunk_bytes = min(_DYNAMIC_CHUNK_BYTES, max(1024 * 1024, total // 8))
    work_queue: queue.Queue[tuple[int, int, int]] = queue.Queue()
    chunk_count = 0
    for start in range(0, total, chunk_bytes):
        end = min(total - 1, start + chunk_bytes - 1)
        work_queue.put((chunk_count, start, end))
        chunk_count += 1

    num_workers = max(1, min(workers, chunk_count))
    abort_event = threading.Event()
    write_lock = threading.Lock()
    state_lock = threading.Lock()
    downloaded_total = 0
    active_src_idx = 0
    src_started_at = time.monotonic()
    last_emit = 0.0
    speed_samples: deque[tuple[float, int]] = deque()
    first_error: list[BaseException] = []

    def _current_source() -> tuple[int, str, str]:
        with state_lock:
            idx = active_src_idx
            url, label = range_sources[idx]
            if tried_urls_out is not None:
                tried_urls_out.add(url)
            return idx, url, label

    def _maybe_switch_or_abort(now: float) -> bool:
        """在滑窗速度持续低于阈值时，优先热切到备用 Range 节点（保留已下分片）；无备选节点再中止。"""
        nonlocal active_src_idx, src_started_at
        if (now - src_started_at) < _SLOW_SPEED_WINDOW_SEC:
            return False
        cutoff = now - _SLOW_SPEED_WINDOW_SEC
        while speed_samples and speed_samples[0][0] < cutoff:
            speed_samples.popleft()
        recent_bytes = sum(b for _t, b in speed_samples)
        recent_bps = recent_bytes / _SLOW_SPEED_WINDOW_SEC
        if recent_bps >= _SLOW_SPEED_THRESHOLD_BPS:
            return False

        if active_src_idx + 1 < len(range_sources):
            active_src_idx += 1
            src_started_at = now
            speed_samples.clear()
            return True
        if has_unprobed_fallbacks:
            abort_event.set()
            raise RuntimeError("当前节点下载过慢，自动切换更快线路")
        return False

    with part_path.open("wb") as out_fp:
        out_fp.truncate(total)

        def _worker() -> None:
            nonlocal downloaded_total, last_emit, active_src_idx, src_started_at
            session = requests.Session()
            try:
                while not abort_event.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        abort_event.set()
                        raise RuntimeError("已取消下载")
                    try:
                        chunk_id, start, end = work_queue.get_nowait()
                    except queue.Empty:
                        return

                    expected_len = end - start + 1
                    chunk_done = False
                    last_chunk_err: Exception | None = None

                    for attempt in range(3):
                        if cancel_event is not None and cancel_event.is_set():
                            abort_event.set()
                            raise RuntimeError("已取消下载")
                        if abort_event.is_set():
                            return

                        src_idx, cur_url, cur_label = _current_source()
                        written = 0
                        switched = False
                        try:
                            with session.get(
                                cur_url,
                                headers={
                                    "User-Agent": _USER_AGENT,
                                    "Range": f"bytes={start}-{end}",
                                },
                                stream=True,
                                timeout=(8, 18),
                                allow_redirects=True,
                            ) as resp:
                                final_u = str(getattr(resp, "url", "") or cur_url)
                                if final_u and not final_u.startswith("https://"):
                                    raise RuntimeError("分片重定向至非 HTTPS 地址")
                                if resp.status_code != 206:
                                    raise _RangeUnsupported(f"分片请求返回 HTTP {resp.status_code}")
                                match = _CONTENT_RANGE_RE.fullmatch(resp.headers.get("Content-Range", "").strip())
                                if not match or tuple(map(int, match.groups())) != (start, end, total):
                                    raise _RangeUnsupported("分片 Content-Range 与请求范围不匹配")

                                pos = start
                                for blk in resp.iter_content(chunk_size=128 * 1024):
                                    if cancel_event is not None and cancel_event.is_set():
                                        abort_event.set()
                                        raise RuntimeError("已取消下载")
                                    if abort_event.is_set():
                                        return
                                    if not blk:
                                        continue
                                    if pos + len(blk) > end + 1:
                                        raise _RangeUnsupported("分片长度超出请求范围")
                                    with write_lock:
                                        out_fp.seek(pos)
                                        out_fp.write(blk)
                                    pos += len(blk)
                                    written += len(blk)
                                    now = time.monotonic()
                                    with state_lock:
                                        downloaded_total += len(blk)
                                        cur = min(downloaded_total, total)
                                        speed_samples.append((now, len(blk)))
                                        if active_src_idx == src_idx:
                                            switched = _maybe_switch_or_abort(now)
                                        else:
                                            switched = True
                                        should_emit = (now - last_emit) >= 0.12 or cur >= total or switched
                                        if should_emit:
                                            last_emit = now
                                        emit_label = range_sources[active_src_idx][1]
                                    if should_emit and progress_cb:
                                        progress_cb(
                                            cur,
                                            total,
                                            f"正在下载（{emit_label} · {num_workers}线程）...",
                                        )
                                    if switched:
                                        break

                            if switched:
                                # 节点已热切，回退本未完成小分片的计数并用新节点重下本片
                                if written > 0:
                                    with state_lock:
                                        downloaded_total = max(0, downloaded_total - written)
                                continue

                            if written != expected_len:
                                raise RuntimeError(
                                    f"分片 {chunk_id} 长度不完整（{written}/{expected_len}）"
                                )
                            chunk_done = True
                            break
                        except _RangeUnsupported:
                            abort_event.set()
                            raise
                        except Exception as exc:
                            if written > 0:
                                with state_lock:
                                    downloaded_total = max(0, downloaded_total - written)
                            if "已取消下载" in str(exc) or "下载过慢" in str(exc):
                                abort_event.set()
                                raise
                            last_chunk_err = exc
                            # 单片失败且有备用 Range 节点时，推进到下一节点重试该片
                            with state_lock:
                                if active_src_idx == src_idx and active_src_idx + 1 < len(range_sources):
                                    active_src_idx += 1
                                    src_started_at = time.monotonic()
                                    speed_samples.clear()
                            if attempt >= 2:
                                abort_event.set()
                                raise

                    if not chunk_done and last_chunk_err is not None:
                        abort_event.set()
                        raise last_chunk_err
            except BaseException as exc:
                with state_lock:
                    if not first_error:
                        first_error.append(exc)
                abort_event.set()
            finally:
                session.close()

        threads = [threading.Thread(target=_worker, daemon=True) for _ in range(num_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if first_error:
            raise first_error[0]

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("已取消下载")

    if progress_cb:
        progress_cb(total, total, "下载完成，正在校验 SHA-256...")

    with part_path.open("rb") as chk_fp:
        head = chk_fp.read(2)
    if head != b"MZ":
        raise RuntimeError("下载内容不是有效的 Windows 安装程序")

    actual_size = part_path.stat().st_size
    if actual_size != total:
        raise RuntimeError(f"分片文件大小不完整（{actual_size}/{total}）")
    return actual_size, compute_sha256(part_path)


def _download_single_stream(
    url: str,
    *,
    expected_size: int,
    part_path: Path,
    source_label: str,
    has_more_candidates: bool,
    progress_cb: ProgressCallback | None,
    cancel_event: threading.Event | None,
) -> tuple[int, str]:
    """单连接流式下载（带 PE 头校验、滑窗低速自动切线与实时 SHA-256 计算）。"""
    started_at = time.monotonic()
    last_emit = 0.0
    speed_samples: deque[tuple[float, int]] = deque()
    with requests.get(
        url,
        headers={"User-Agent": _USER_AGENT},
        stream=True,
        timeout=(12, 30),
        allow_redirects=True,
    ) as resp:
        final_url = str(getattr(resp, "url", "") or url)
        if final_url and not final_url.startswith("https://"):
            raise RuntimeError("下载重定向至非 HTTPS 地址，已拒绝")
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in content_type:
            raise RuntimeError("镜像返回了错误网页而非安装包")

        try:
            total = int(resp.headers.get("Content-Length") or expected_size or 0)
        except ValueError:
            total = expected_size

        limit = expected_size if expected_size > 0 else _UNKNOWN_SIZE_LIMIT
        if total > limit:
            raise RuntimeError("安装包超出下载大小上限")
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
                if downloaded + len(chunk) > limit:
                    raise RuntimeError("安装包超出下载大小上限")
                fp.write(chunk)
                hasher.update(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                speed_samples.append((now, len(chunk)))
                cutoff = now - _SLOW_SPEED_WINDOW_SEC
                while speed_samples and speed_samples[0][0] < cutoff:
                    speed_samples.popleft()
                if has_more_candidates and (now - started_at) >= _SLOW_SPEED_WINDOW_SEC:
                    recent_bps = sum(b for _t, b in speed_samples) / _SLOW_SPEED_WINDOW_SEC
                    if recent_bps < _SLOW_SPEED_THRESHOLD_BPS:
                        raise RuntimeError("当前节点下载过慢，自动切换更快线路")
                if progress_cb and ((now - last_emit) >= 0.12 or (total > 0 and downloaded >= total)):
                    last_emit = now
                    progress_cb(downloaded, total, f"正在下载（{source_label}）...")

    return downloaded, hasher.hexdigest().lower()


def _rank_candidates_by_speed(
    candidates: list[str],
    *,
    raw_url: str = "",
    cancel_event: threading.Event | None = None,
) -> list[tuple[str, tuple[bool, str, int, float] | None, str]]:
    """并发用 256 KB 采样测速候选节点：明确区分成功(ok)/超时未完成(unprobed)/明确失败(failed)。"""
    if len(candidates) <= 1:
        return [(u, None, "unprobed") for u in candidates]

    results: list[tuple[str, tuple[bool, str, int, float]]] = []
    failed: list[str] = []

    responses: queue.Queue[tuple[str, tuple[bool, str, int, float] | None]] = queue.Queue()

    def _probe_one(u: str) -> None:
        try:
            info = _probe_range_support(u, timeout=(3.5, 5.5))
        except Exception:
            info = None
        responses.put((u, info))

    pending = set(candidates)
    for u in pending:
        threading.Thread(target=_probe_one, args=(u,), daemon=True).start()
    deadline = time.monotonic() + 9.0
    while pending:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消下载")
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            u, info = responses.get(timeout=min(0.25, left))
        except queue.Empty:
            continue
        pending.remove(u)
        now = time.monotonic()
        if info is None:
            failed.append(u)
        else:
            results.append((u, info))
            if len(results) == 1:
                deadline = min(deadline, now + (2.0 if raw_url in pending else 0.6))
        if u == raw_url and results:
            deadline = min(deadline, now + 0.35)
    timed_out = [u for u in candidates if u in pending]

    def _rank_key(item: tuple[str, tuple[bool, str, int, float]]) -> tuple[int, float]:
        u, (can_range, _final_url, _total, bps) = item
        is_official = bool(raw_url and u == raw_url)
        effective_bps = bps * (_OFFICIAL_CDN_PREF_FACTOR if is_official else 1.0)
        return (1 if can_range else 0, effective_bps)

    results.sort(key=_rank_key, reverse=True)
    ordered: list[tuple[str, tuple[bool, str, int, float] | None, str]] = [
        (u, info, "ok") for u, info in results
    ]
    for u in timed_out:
        ordered.append((u, None, "unprobed"))
    for u in failed:
        ordered.append((u, None, "failed"))
    return ordered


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
    """并发真实吞吐测速择优 + 4 线程动态小分片下载安装包（支持中段热切节点与强 SHA-256 校验）。"""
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
        size_ok = cached_size <= _UNKNOWN_SIZE_LIMIT if asset.size <= 0 else cached_size == asset.size
        if size_ok and compute_sha256(final_path) == expected_sha:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消下载")
            if progress_cb:
                progress_cb(cached_size, cached_size, "已校验本地缓存安装包")
            return final_path

    has_custom_mirror = bool((github_mirror or "").strip())
    prefer_direct = (not has_custom_mirror) and has_system_proxy()
    candidates = build_candidate_urls(
        asset.url,
        github_mirror=github_mirror,
        allow_public_mirrors=True,
        prefer_direct=prefer_direct,
    )

    # 未指定自定义镜像且文件 >= 4 MB 时并发 256 KB 吞吐测速（同时适配系统代理、TUN 网卡与纯国内直连）
    if not has_custom_mirror and len(candidates) > 1 and (asset.size == 0 or asset.size >= _PARALLEL_MIN_BYTES):
        if progress_cb:
            progress_cb(0, asset.size, "正在测速选择最快下载节点...")
        ranked_entries = _rank_candidates_by_speed(
            candidates,
            raw_url=asset.url,
            cancel_event=cancel_event,
        )
    else:
        ranked_entries = [(u, None, "unprobed") for u in candidates]

    # 收集所有已测通的 Range 节点，供并发分片中段遇限流时直接热切（不丢弃已下载分片）
    total_candidates = len(ranked_entries)
    probed_range_pool: list[tuple[int, str, str, str, int]] = []
    for pos_idx, (u, info, p_state) in enumerate(ranked_entries, start=1):
        if p_state == "ok" and info is not None:
            can_r, res_u, p_total, _bps = info
            if can_r and p_total >= _PARALLEL_MIN_BYTES and (asset.size <= 0 or p_total == asset.size):
                probed_range_pool.append(
                    (pos_idx, u, res_u, f"{describe_download_source(u, asset.url)} {pos_idx}/{total_candidates}", p_total)
                )

    independent_only = False
    attempted_candidates: set[str] = set()
    last_error = "未知下载错误"
    for idx, (url, probed_info, _probe_state) in enumerate(ranked_entries, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消下载")
        if url in attempted_candidates:
            continue
        attempted_candidates.add(url)

        # 仅当后续存在真正尚未失败的备选线路时才允许低速切线，绝不掐断最后一条存活线路
        has_viable_more = any(
            ranked_entries[k][2] != "failed" and ranked_entries[k][0] not in attempted_candidates
            for k in range(idx, total_candidates)
        )
        source_name = describe_download_source(url, asset.url)
        source_tag = f"{source_name} {idx}/{total_candidates}"
        if progress_cb:
            progress_cb(0, asset.size, f"正在连接 {source_tag}...")

        part_path = target_root / f"{safe_name}.{uuid.uuid4().hex[:8]}.part"
        try:
            downloaded = 0
            actual_sha = ""
            used_parallel = False

            # 对 >= 4 MB 的安装包优先使用 4 线程动态小分片并发拉取，失败自动降级单流
            if asset.size == 0 or asset.size >= _PARALLEL_MIN_BYTES:
                try:
                    info_tuple = probed_info if probed_info is not None else _probe_range_support(url)
                    can_range, resolved_url, probed_total, _bps = info_tuple
                    size_matches = probed_total <= _UNKNOWN_SIZE_LIMIT if asset.size <= 0 else probed_total == asset.size
                    if can_range and probed_total >= _PARALLEL_MIN_BYTES and size_matches:
                        pool_sources: list[tuple[str, str]] = [(resolved_url, source_tag)]
                        for p_idx, p_cand, p_url, p_label, p_tot in probed_range_pool:
                            if (
                                not independent_only
                                and p_idx > idx
                                and p_cand not in attempted_candidates
                                and p_tot == probed_total
                                and p_url != resolved_url
                            ):
                                pool_sources.append((p_url, p_label))
                        # 仅统计真正超时未测完的备选线路，已探测失败的死链绝不计入
                        unprobed_after = any(
                            ranked_entries[k][2] == "unprobed"
                            and ranked_entries[k][0] not in attempted_candidates
                            for k in range(idx, total_candidates)
                        )
                        tried_resolved: set[str] = set()
                        downloaded, actual_sha = _download_parallel_chunks(
                            pool_sources,
                            total=probed_total,
                            part_path=part_path,
                            has_unprobed_fallbacks=unprobed_after,
                            progress_cb=progress_cb,
                            cancel_event=cancel_event,
                            tried_urls_out=tried_resolved,
                        )
                        used_parallel = True
                        if actual_sha != expected_sha and len(tried_resolved) > 1:
                            # 混合分片无法归因。当前节点从零单流重试，后续节点各自独立校验。
                            independent_only = True
                            used_parallel = False
                            _safe_unlink(part_path)
                except _RangeUnsupported:
                    _safe_unlink(part_path)
                except RuntimeError as exc:
                    if "已取消下载" in str(exc) or "下载过慢" in str(exc):
                        raise
                    if any(
                        tok in str(exc)
                        for tok in ("非 HTTPS", "错误网页", "不是有效的 Windows 安装程序", "HTTP ")
                    ):
                        raise
                    _safe_unlink(part_path)
                except Exception:
                    _safe_unlink(part_path)

            if not used_parallel:
                downloaded, actual_sha = _download_single_stream(
                    url,
                    expected_size=asset.size,
                    part_path=part_path,
                    source_label=source_tag,
                    has_more_candidates=has_viable_more,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                )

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
    expected_sha256: str,
) -> str:
    """生成安全升级脚本：确认旧进程真正退出 -> 静默安装并区分退出码 -> 仅成功时重启新版。"""
    if not is_valid_sha256(expected_sha256):
        raise ValueError("安装包 SHA-256 摘要无效")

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

$exitCode = 0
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
        $exitCode = 2
    }} else {{
        Start-Sleep -Milliseconds 700

        $dirArg = '/DIR="' + $installDir + '"'
        $logArg = '/LOG="' + $innoLog + '"'
        $args = @('/SILENT', '/SP-', '/SUPPRESSMSGBOXES', '/NORESTART', '/RESTARTEXITCODE=3010', '/CLOSEAPPLICATIONS', $logArg, $dirArg)
        Write-Log ("Launching installer: " + $installer + " " + ($args -join ' '))

        # 直接使用 .NET CLR 流式计算 SHA-256，避免父进程为 pwsh 7 时 PSModulePath 污染导致 Get-FileHash 模块加载失败。
        $actualHash = ''
        $sha = [System.Security.Cryptography.SHA256]::Create()
        $fs = $null
        try {{
            $fs = [System.IO.File]::OpenRead($installer)
            $actualHash = [System.BitConverter]::ToString($sha.ComputeHash($fs)).Replace('-', '').ToLowerInvariant()
        }} finally {{
            if ($null -ne $fs) {{ $fs.Dispose() }}
            $sha.Dispose()
        }}
        if ($actualHash -ne '{expected_sha256.strip().lower()}') {{
            Write-Log 'ERROR: Installer SHA-256 mismatch.'
            Show-Alert 'FormulaOCR 更新中止' '安装包 SHA-256 校验不匹配，文件可能已被替换。请重新下载。' 16
            $exitCode = 3
        }} else {{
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
                $exitCode = 1
            }}
        }}
    }}
}} catch {{
    Write-Log ("Updater exception: " + $_.Exception.Message)
    Show-Alert 'FormulaOCR 更新异常' ("自动更新脚本发生异常：`n" + $_.Exception.Message + "`n`n日志：" + $logFile) 16
    $exitCode = 1
}} finally {{
    Remove-Item -Path $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
exit $exitCode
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
        expected_sha256=expected_sha256,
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
