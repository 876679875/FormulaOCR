"""本地配置与识别历史持久化模块。"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

DeviceMode = Literal["auto", "cuda", "cpu"]
CopyFormat = Literal["none", "raw", "inline", "block", "equation"]
OcrMode = Literal["local", "online"]
ReasoningEffort = Literal["default", "none", "low", "medium", "high"]

_VALID_DEVICE_MODES = {"auto", "cuda", "cpu"}
_VALID_COPY_FORMATS = {"none", "raw", "inline", "block", "equation"}
_VALID_OCR_MODES = {"local", "online"}
_VALID_REASONING_EFFORTS = {"default", "none", "low", "medium", "high"}
_CACHED_DATA_DIR: Path | None = None


def get_app_root_dir() -> Path:
    """返回应用根目录：打包后为 exe 所在目录，开发模式为项目根目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_resource_roots() -> list[Path]:
    """返回只读资源查找根目录列表（兼容 PyInstaller _internal 与开发模式）。"""
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        roots.append(exe_dir)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
    else:
        roots.append(Path(__file__).resolve().parents[2])
        roots.append(Path.cwd())
    return roots


def _migrate_legacy_data_if_needed(src_dir: Path, dst_dir: Path) -> None:
    """将旧版安装目录下的 data/ 一次性平滑复制到用户数据目录（不覆写已有文件、不删除源文件）。"""
    if not src_dir.is_dir() or src_dir.resolve() == dst_dir.resolve():
        return
    if (dst_dir / "config.json").exists() or (dst_dir / "history.db").exists():
        return
    if not ((src_dir / "config.json").exists() or (src_dir / "history.db").exists()):
        return
    try:
        for item in src_dir.iterdir():
            if item.name in ("webview2", "webview2-v2"):
                continue
            target = dst_dir / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            elif not target.exists():
                shutil.copy2(item, target)
    except OSError:
        pass


def get_default_data_dir() -> Path:
    """返回应用本地数据目录（进程内首次探测后缓存，避免运行期间目录漂移）。

    打包安装版固定存放在 %LOCALAPPDATA%\\FormulaOCR，适配 C:\\Program Files\\FormulaOCR
    只读安装目录并防止管理员/普通用户数据分裂；开发源码模式仍使用项目内 data/ 目录。
    """
    global _CACHED_DATA_DIR
    if _CACHED_DATA_DIR is not None:
        return _CACHED_DATA_DIR

    if getattr(sys, "frozen", False):
        local_app_data = os.environ.get("LOCALAPPDATA")
        user_dir = (
            Path(local_app_data) / "FormulaOCR"
            if local_app_data
            else Path.home() / ".formula_ocr"
        )
        user_dir.mkdir(parents=True, exist_ok=True)
        _migrate_legacy_data_if_needed(get_app_root_dir() / "data", user_dir)
        _CACHED_DATA_DIR = user_dir
        return user_dir

    base = get_app_root_dir() / "data"
    try:
        base.mkdir(parents=True, exist_ok=True)
        probe = base / f".write_test_{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        _CACHED_DATA_DIR = base
        return base
    except OSError:
        local_app_data = os.environ.get("LOCALAPPDATA")
        fallback = (
            Path(local_app_data) / "FormulaOCR"
            if local_app_data
            else Path.home() / ".formula_ocr"
        )
        fallback.mkdir(parents=True, exist_ok=True)
        _CACHED_DATA_DIR = fallback
        return fallback


def normalize_latex(latex: str) -> str:
    """清理识别结果首尾空白及多余的外层数学定界符。"""
    text = (latex or "").strip()
    if not text:
        return ""
    if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
        text = text[2:-2].strip()
    elif text.startswith("$") and text.endswith("$") and len(text) >= 2:
        # 仅当首尾成对且中间不包含独立定界符时剥离
        inner = text[1:-1]
        if "$" not in inner:
            text = inner.strip()
    elif text.startswith(r"\[") and text.endswith(r"\]") and len(text) >= 4:
        text = text[2:-2].strip()
    elif text.startswith(r"\(") and text.endswith(r"\)") and len(text) >= 4:
        text = text[2:-2].strip()
    return text


def format_latex(latex: str, mode: CopyFormat) -> str:
    """按目标导出模式包装 LaTeX 字符串。"""
    cleaned = normalize_latex(latex)
    if not cleaned:
        return ""
    if mode == "raw":
        return cleaned
    if mode == "inline":
        single_line = re.sub(r"\s*\r?\n\s*", " ", cleaned)
        return f"${single_line}$"
    if mode == "block":
        return f"$$\n{cleaned}\n$$"
    if mode == "equation":
        return f"\\begin{{equation}}\n{cleaned}\n\\end{{equation}}"
    return cleaned


@dataclass
class AppConfig:
    hotkey: str = "Ctrl+Alt+Q"
    device_mode: DeviceMode = "cpu"
    auto_copy_format: CopyFormat = "equation"
    minimize_to_tray: bool = True
    hf_endpoint: str = ""
    model_dir: str = ""
    ocr_mode: OcrMode = "local"
    strip_bold: bool = True
    online_provider: str = "deepseek"
    online_base_url: str = "https://api.deepseek.com"
    online_api_key: str = ""
    online_model: str = "deepseek-flash"
    online_reasoning_effort: ReasoningEffort = "default"
    online_profiles: dict[str, dict[str, str]] = field(default_factory=dict)
    online_timeout: int = 25
    auto_check_update: bool = True
    github_mirror: str = ""
    skipped_version: str = ""

    @classmethod
    def _sanitize_raw(cls, raw: object) -> "AppConfig":
        defaults = cls()
        if not isinstance(raw, dict):
            return defaults

        def _str(key: str, default: str) -> str:
            val = raw.get(key, default)
            return val if isinstance(val, str) else default

        def _bool(key: str, default: bool) -> bool:
            val = raw.get(key, default)
            return val if isinstance(val, bool) else default

        def _int(key: str, default: int, min_val: int = 5, max_val: int = 300) -> int:
            val = raw.get(key, default)
            if isinstance(val, bool):
                return default
            try:
                num = int(val)
            except (TypeError, ValueError):
                return default
            return max(min_val, min(max_val, num))

        device_mode = _str("device_mode", defaults.device_mode)
        if device_mode not in _VALID_DEVICE_MODES:
            device_mode = defaults.device_mode

        auto_copy = _str("auto_copy_format", defaults.auto_copy_format)
        if auto_copy not in _VALID_COPY_FORMATS:
            auto_copy = defaults.auto_copy_format

        ocr_mode = _str("ocr_mode", defaults.ocr_mode)
        if ocr_mode not in _VALID_OCR_MODES:
            ocr_mode = defaults.ocr_mode

        reasoning_effort = _str("online_reasoning_effort", defaults.online_reasoning_effort).strip().lower()
        if reasoning_effort not in _VALID_REASONING_EFFORTS:
            reasoning_effort = defaults.online_reasoning_effort

        hotkey = _str("hotkey", defaults.hotkey).strip() or defaults.hotkey
        online_provider = _str("online_provider", "").strip().lower()
        online_base_url = _str("online_base_url", defaults.online_base_url).strip()
        online_api_key = _str("online_api_key", defaults.online_api_key).strip()
        online_model = _str("online_model", defaults.online_model).strip()

        raw_profiles = raw.get("online_profiles")
        sanitized_profiles: dict[str, dict[str, str]] = {}
        if isinstance(raw_profiles, dict):
            for pid, pdata in raw_profiles.items():
                if not isinstance(pid, str) or not pid.strip() or not isinstance(pdata, dict):
                    continue
                clean_pid = pid.strip().lower()
                p_effort = str(pdata.get("reasoning_effort") or "default").strip().lower()
                if p_effort not in _VALID_REASONING_EFFORTS:
                    p_effort = "default"
                sanitized_profiles[clean_pid] = {
                    "base_url": str(pdata.get("base_url") or "").strip(),
                    "api_key": str(pdata.get("api_key") or "").strip(),
                    "model": str(pdata.get("model") or "").strip(),
                    "reasoning_effort": p_effort,
                }

        # 兼容旧版单 Key 配置：若未显式记录 online_provider 或缺少当前档位，按 URL 推断并回填
        if not online_provider:
            low_url = online_base_url.lower()
            if "deepseek.com" in low_url:
                online_provider = "deepseek"
            elif "generativelanguage.googleapis.com" in low_url:
                online_provider = "gemini"
            elif "anthropic.com" in low_url:
                online_provider = "claude"
            elif "openai.com" in low_url:
                online_provider = "openai"
            elif "dashscope.aliyuncs.com" in low_url:
                online_provider = "dashscope"
            elif "moonshot.cn" in low_url or "moonshot.ai" in low_url:
                online_provider = "kimi"
            elif "bigmodel.cn" in low_url:
                online_provider = "bigmodel"
            elif "volces.com" in low_url:
                online_provider = "volcengine"
            elif "hunyuan.cloud.tencent.com" in low_url:
                online_provider = "hunyuan"
            elif "openrouter.ai" in low_url:
                online_provider = "openrouter"
            elif "siliconflow" in low_url:
                online_provider = "siliconflow"
            else:
                online_provider = "custom" if online_base_url else "deepseek"

        if online_provider not in sanitized_profiles and (online_base_url or online_api_key or online_model):
            sanitized_profiles[online_provider] = {
                "base_url": online_base_url,
                "api_key": online_api_key,
                "model": online_model,
                "reasoning_effort": reasoning_effort,
            }

        if not online_api_key:
            online_api_key = sanitized_profiles.get(online_provider, {}).get("api_key", "")

        return cls(
            hotkey=hotkey,
            device_mode=device_mode,  # type: ignore[arg-type]
            auto_copy_format=auto_copy,  # type: ignore[arg-type]
            minimize_to_tray=_bool("minimize_to_tray", defaults.minimize_to_tray),
            hf_endpoint=_str("hf_endpoint", defaults.hf_endpoint).strip(),
            model_dir=_str("model_dir", defaults.model_dir).strip(),
            ocr_mode=ocr_mode,  # type: ignore[arg-type]
            strip_bold=_bool("strip_bold", defaults.strip_bold),
            online_provider=online_provider,
            online_base_url=online_base_url,
            online_api_key=online_api_key,
            online_model=online_model,
            online_reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            online_profiles=sanitized_profiles,
            online_timeout=_int("online_timeout", defaults.online_timeout),
            auto_check_update=_bool("auto_check_update", defaults.auto_check_update),
            github_mirror=_str("github_mirror", defaults.github_mirror).strip(),
            skipped_version=_str("skipped_version", defaults.skipped_version).strip(),
        )

    @classmethod
    def load(cls, data_dir: Path | None = None) -> "AppConfig":
        root = data_dir or get_default_data_dir()
        cfg_path = root / "config.json"
        if not cfg_path.exists():
            cfg = cls()
            cfg.save(root)
            return cfg
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        return cls._sanitize_raw(raw)

    def save(self, data_dir: Path | None = None) -> Path:
        root = data_dir or get_default_data_dir()
        root.mkdir(parents=True, exist_ok=True)
        cfg_path = root / "config.json"
        tmp_path = root / f"config.{uuid.uuid4().hex[:8]}.tmp"
        data = asdict(self)
        profile = data["online_profiles"].setdefault(self.online_provider, {
            "base_url": self.online_base_url,
            "model": self.online_model,
            "reasoning_effort": self.online_reasoning_effort,
        })
        profile["api_key"] = self.online_api_key
        data["online_api_key"] = ""
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        try:
            with tmp_path.open("w", encoding="utf-8") as fp:
                fp.write(payload)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, cfg_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return cfg_path


@dataclass
class HistoryRecord:
    id: int
    created_at: str
    latex: str
    image_path: str
    device: str
    elapsed_ms: int


class HistoryStore:
    """使用 SQLite 保存公式识别历史及对应截图。"""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or get_default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.data_dir / "history_images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "history.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    latex TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    device TEXT NOT NULL,
                    elapsed_ms INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def resolve_image_path(self, stored_path: str) -> Path | None:
        """解析历史截图路径（新记录存文件名，同时兼容旧版绝对路径）。"""
        raw = (stored_path or "").strip()
        if not raw:
            return None
        path = Path(raw)
        # 旧绝对路径只取文件名，绝不探测原路径（包括网络共享）。
        if path.is_absolute():
            path = Path(path.name)
        if path.anchor or ".." in path.parts:
            return None
        try:
            root = self.images_dir.resolve()
            candidate = (root / path).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                return candidate
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def _safe_delete_image(self, stored_path: str) -> None:
        candidate = self.resolve_image_path(stored_path)
        if candidate is not None:
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass

    def add_record(
        self,
        latex: str,
        image_png_bytes: bytes,
        device: str,
        elapsed_ms: int,
    ) -> HistoryRecord:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.png"
        image_path = self.images_dir / filename
        image_path.write_bytes(image_png_bytes)

        cleaned = normalize_latex(latex)
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO history (created_at, latex, image_path, device, elapsed_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (created_at, cleaned, filename, device, int(elapsed_ms)),
                )
                conn.commit()
                record_id = int(cur.lastrowid)
        except Exception:
            # 写库失败时回收刚写入的截图，避免遗留孤立文件
            try:
                image_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return HistoryRecord(
            id=record_id,
            created_at=created_at,
            latex=cleaned,
            image_path=str(image_path),
            device=device,
            elapsed_ms=int(elapsed_ms),
        )

    def list_records(self, limit: int = 100, keyword: str = "") -> list[HistoryRecord]:
        with self._connect() as conn:
            if keyword.strip():
                like_kw = f"%{keyword.strip()}%"
                rows = conn.execute(
                    """
                    SELECT id, created_at, latex, image_path, device, elapsed_ms
                    FROM history
                    WHERE latex LIKE ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (like_kw, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, created_at, latex, image_path, device, elapsed_ms
                    FROM history
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        records: list[HistoryRecord] = []
        for row in rows:
            item = dict(row)
            resolved = self.resolve_image_path(str(item.get("image_path") or ""))
            item["image_path"] = str(resolved) if resolved is not None else ""
            records.append(HistoryRecord(**item))
        return records

    def update_latex(self, record_id: int, latex: str) -> None:
        cleaned = normalize_latex(latex)
        with self._connect() as conn:
            conn.execute(
                "UPDATE history SET latex = ? WHERE id = ?",
                (cleaned, record_id),
            )
            conn.commit()

    def delete_record(self, record_id: int) -> None:
        self.delete_records([record_id])

    def delete_records(self, record_ids: list[int]) -> int:
        """批量删除指定 ID 的历史记录与对应截图文件，返回实际删除条数。"""
        unique_ids = list(dict.fromkeys(int(i) for i in record_ids))
        if not unique_ids:
            return 0
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT image_path FROM history WHERE id IN ({placeholders})",
                unique_ids,
            ).fetchall()
            cur = conn.execute(
                f"DELETE FROM history WHERE id IN ({placeholders})",
                unique_ids,
            )
            conn.commit()
            deleted = int(cur.rowcount or 0)
        for row in rows:
            if row["image_path"]:
                self._safe_delete_image(str(row["image_path"]))
        return deleted

    def clear(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT image_path FROM history").fetchall()
            conn.execute("DELETE FROM history")
            conn.commit()
        for row in rows:
            if row["image_path"]:
                self._safe_delete_image(str(row["image_path"]))
