"""本地配置与识别历史持久化模块。"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

DeviceMode = Literal["auto", "cuda", "cpu"]
CopyFormat = Literal["none", "raw", "inline", "block", "equation"]
OcrMode = Literal["local", "online"]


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


def get_default_data_dir() -> Path:
    """返回应用本地数据目录，优先存放在应用根目录下的 data/ 目录中。"""
    base = get_app_root_dir() / "data"
    try:
        base.mkdir(parents=True, exist_ok=True)
        # 检查目录可写性，若用户解压到只读目录则自动回退到 LOCALAPPDATA
        probe = base / ".write_test"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return base
    except OSError:
        local_app_data = os.environ.get("LOCALAPPDATA")
        fallback = (
            Path(local_app_data) / "FormulaOCR"
            if local_app_data
            else Path.home() / ".formula_ocr"
        )
        fallback.mkdir(parents=True, exist_ok=True)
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
    online_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    online_api_key: str = ""
    online_model: str = "qwen-vl-max-latest"
    online_timeout: int = 25
    auto_check_update: bool = True
    github_mirror: str = ""
    skipped_version: str = ""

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
        valid_fields = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid_fields)

    def save(self, data_dir: Path | None = None) -> Path:
        root = data_dir or get_default_data_dir()
        root.mkdir(parents=True, exist_ok=True)
        cfg_path = root / "config.json"
        cfg_path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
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
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO history (created_at, latex, image_path, device, elapsed_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (created_at, cleaned, str(image_path), device, int(elapsed_ms)),
            )
            conn.commit()
            record_id = int(cur.lastrowid)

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
        return [HistoryRecord(**dict(row)) for row in rows]

    def update_latex(self, record_id: int, latex: str) -> None:
        cleaned = normalize_latex(latex)
        with self._connect() as conn:
            conn.execute(
                "UPDATE history SET latex = ? WHERE id = ?",
                (cleaned, record_id),
            )
            conn.commit()

    def delete_record(self, record_id: int) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT image_path FROM history WHERE id = ?",
                (record_id,),
            ).fetchone()
            conn.execute("DELETE FROM history WHERE id = ?", (record_id,))
            conn.commit()
        if row and row["image_path"]:
            try:
                Path(row["image_path"]).unlink(missing_ok=True)
            except OSError:
                pass

    def clear(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT image_path FROM history").fetchall()
            conn.execute("DELETE FROM history")
            conn.commit()
        for row in rows:
            if row["image_path"]:
                try:
                    Path(row["image_path"]).unlink(missing_ok=True)
                except OSError:
                    pass
