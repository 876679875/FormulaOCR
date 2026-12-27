"""一键打包脚本：校验版本一致性、构建 PyInstaller 产物、编译 Inno Setup 完整/增量安装包并生成校验清单。"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from formula_ocr import GITHUB_REPO, RUNTIME_REVISION, __version__  # noqa: E402
from formula_ocr.ocr_engine import (  # noqa: E402
    DEFAULT_HF_REPO,
    DEFAULT_LOCAL_MODEL_SUBDIR,
    REQUIRED_MODEL_FILES,
    is_model_dir_complete,
)
from formula_ocr.updater import is_valid_version  # noqa: E402


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def find_iscc() -> Path | None:
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return Path(found)
    candidates = [
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Inno Setup 6" / "ISCC.exe")
    for p in candidates:
        if p.exists():
            return p
    return None


def verify_version_consistency(target_version: str) -> None:
    """强制校验 --version、__init__.py、pyproject.toml 与 version_info.txt 四处版本完全一致。"""
    if not is_valid_version(target_version):
        raise ValueError(f"版本号必须严格符合 X.Y.Z 格式，收到：{target_version!r}")

    if __version__ != target_version:
        raise RuntimeError(
            f"版本不一致：目标版本为 {target_version}，但 src/formula_ocr/__init__.py 中为 {__version__}"
        )

    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_py = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', pyproject_text)
    if not m_py or m_py.group(1) != target_version:
        actual = m_py.group(1) if m_py else "<未找到>"
        raise RuntimeError(
            f"版本不一致：目标版本为 {target_version}，但 pyproject.toml 中为 {actual}"
        )

    ver_info_text = (PROJECT_ROOT / "version_info.txt").read_text(encoding="utf-8")
    parts = tuple(int(x) for x in target_version.split(".")) + (0,)
    expected_tuple = f"({parts[0]}, {parts[1]}, {parts[2]}, {parts[3]})"
    expected_str = f"{target_version}.0"
    if f"filevers={expected_tuple}" not in ver_info_text or f"prodvers={expected_tuple}" not in ver_info_text:
        raise RuntimeError(f"version_info.txt 中的 filevers/prodvers 未同步为 {expected_tuple}")
    if (
        f"StringStruct('FileVersion', '{expected_str}')" not in ver_info_text
        or f"StringStruct('ProductVersion', '{expected_str}')" not in ver_info_text
    ):
        raise RuntimeError(f"version_info.txt 中的 FileVersion/ProductVersion 未同步为 {expected_str}")


def ensure_model_dir(model_dir: Path, allow_download: bool) -> None:
    if is_model_dir_complete(model_dir):
        return
    if not allow_download:
        raise FileNotFoundError(
            f"本地 ONNX 模型不完整（需要 {REQUIRED_MODEL_FILES}）：{model_dir}（可加 --download-model 自动拉取）"
        )
    from huggingface_hub import snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build] Downloading {DEFAULT_HF_REPO} -> {model_dir} ...")
    snapshot_download(
        repo_id=DEFAULT_HF_REPO,
        local_dir=str(model_dir),
        endpoint="https://huggingface.co",
        token=False,
    )
    if not is_model_dir_complete(model_dir):
        raise RuntimeError(f"模型下载后仍缺少必需文件：{REQUIRED_MODEL_FILES}")


def run_cmd(cmd: list[str], cwd: Path = PROJECT_ROOT) -> None:
    print(f"[build] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"命令执行失败（exit={proc.returncode}）：{' '.join(cmd)}")


def read_exe_file_version(exe: Path) -> tuple[int, int, int, int]:
    """从 PE 的 VS_FIXEDFILEINFO 读取四段数字版本。"""
    from ctypes import wintypes as wt

    api = ctypes.WinDLL("version", use_last_error=True)
    api.GetFileVersionInfoSizeW.argtypes = [wt.LPCWSTR, ctypes.POINTER(wt.DWORD)]
    api.GetFileVersionInfoSizeW.restype = wt.DWORD
    api.GetFileVersionInfoW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID]
    api.GetFileVersionInfoW.restype = wt.BOOL
    api.VerQueryValueW.argtypes = [wt.LPCVOID, wt.LPCWSTR, ctypes.POINTER(wt.LPVOID), ctypes.POINTER(wt.UINT)]
    api.VerQueryValueW.restype = wt.BOOL
    size = api.GetFileVersionInfoSizeW(str(exe), None)
    if not size:
        raise ctypes.WinError(ctypes.get_last_error())
    buf = ctypes.create_string_buffer(size)
    if not api.GetFileVersionInfoW(str(exe), 0, size, buf):
        raise ctypes.WinError(ctypes.get_last_error())
    ptr, length = wt.LPVOID(), wt.UINT()
    if not api.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length)) or length.value < 16:
        raise RuntimeError(f"无法读取 EXE FileVersion：{exe}")
    signature, _, ms, ls = ctypes.cast(ptr, ctypes.POINTER(wt.DWORD))[:4]
    if signature != 0xFEEF04BD:
        raise RuntimeError(f"EXE 版本资源无效：{exe}")
    return ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF


def verify_reused_dist(dist_app_dir: Path, target_version: str) -> None:
    actual = read_exe_file_version(dist_app_dir / "FormulaOCR.exe")
    if actual != (*map(int, target_version.split(".")), 0):
        raise RuntimeError(f"复用 EXE FileVersion {'.'.join(map(str, actual))} 与目标版本 {target_version} 不一致")
    marker = dist_app_dir / "_internal" / "runtime_revision.txt"
    if marker.exists() and marker.read_text(encoding="ascii").strip() != str(RUNTIME_REVISION):
        raise RuntimeError("复用产物的运行库版本不一致，请重新构建")
    for resource in ("assets/mathjax/tex-svg-lite.js", "PySide6/Qt6Svg.dll"):
        path = dist_app_dir / "_internal" / resource
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"运行库缺少关键资源：{path}")


def stage_clean_dist(dist_app_dir: Path, staging_dir: Path) -> None:
    """使用白名单方式复制干净的程序文件，绝不删除 dist 中可能属于开发者的 data 目录。"""
    if (dist_app_dir / "data").exists():
        raise RuntimeError(
            f"检测到 {dist_app_dir / 'data'} 存在运行数据目录！为防止误删用户数据或泄露隐私，已终止打包，请先手动备份移走该目录。"
        )
    exe_src = dist_app_dir / "FormulaOCR.exe"
    internal_src = dist_app_dir / "_internal"
    if not exe_src.is_file() or not internal_src.is_dir():
        raise FileNotFoundError(f"打包产物缺少 FormulaOCR.exe 或 _internal：{dist_app_dir}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exe_src, staging_dir / "FormulaOCR.exe")
    shutil.copytree(internal_src, staging_dir / "_internal")
    (staging_dir / "_internal" / "runtime_revision.txt").write_text(str(RUNTIME_REVISION), encoding="ascii")


def extract_changelog_notes(version: str, readme_path: Path | None = None) -> str:
    """从 README.md 的「## 更新日志」中自动提取指定版本（### vX.Y.Z）的详细更新说明。"""
    target_file = readme_path or (PROJECT_ROOT / "README.md")
    if not target_file.is_file():
        return ""
    text = target_file.read_text(encoding="utf-8")
    ver = version.strip().lstrip("vV")
    pattern = re.compile(
        rf"(?ms)^###\s+v?{re.escape(ver)}\s*$\n(.*?)(?=^###\s+|^##\s+|\Z)"
    )
    match = pattern.search(text)
    if not match:
        return ""
    return match.group(1).strip()


def build_manifest(
    *,
    version: str,
    repo: str,
    runtime_revision: int,
    notes: str,
    setup_exe: Path,
    update_exe: Path,
) -> dict:
    tag = f"v{version}"
    base_dl = f"https://github.com/{repo}/releases/download/{tag}"
    return {
        "version": version,
        "tag": tag,
        "runtime_revision": runtime_revision,
        "release_url": f"https://github.com/{repo}/releases/tag/{tag}",
        "notes": notes.strip() or f"FormulaOCR v{version} 正式发布。",
        "installer": {
            "name": setup_exe.name,
            "url": f"{base_dl}/{setup_exe.name}",
            "sha256": compute_sha256(setup_exe),
            "size": setup_exe.stat().st_size,
        },
        "patch": {
            "name": update_exe.name,
            "url": f"{base_dl}/{update_exe.name}",
            "sha256": compute_sha256(update_exe),
            "size": update_exe.stat().st_size,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 FormulaOCR Windows 安装包")
    parser.add_argument("--version", default=__version__, help="发布版本号（须与源码版本一致）")
    parser.add_argument("--notes", default="", help="本次更新说明")
    parser.add_argument("--notes-file", default="", help="从 UTF-8 文本文件读取多行更新说明")
    parser.add_argument("--download-model", action="store_true", help="模型缺失时从 Hugging Face 自动拉取")
    parser.add_argument("--skip-pyinstaller", action="store_true", help="跳过 PyInstaller，直接复用 dist/FormulaOCR")
    parser.add_argument("--update-manifest", action="store_true", help="同步覆写仓库根目录 latest.json")
    parser.add_argument("--print-notes", action="store_true", help="仅从 README.md 提取并打印该版本的更新日志")
    parser.add_argument("--write-notes-file", default="", help="将从 README.md 提取的更新日志直接写入指定 UTF-8 文件")
    args = parser.parse_args()

    version = args.version.strip().lstrip("vV")
    if args.write_notes_file:
        extracted = extract_changelog_notes(version) or f"FormulaOCR v{version} Windows 安装包正式发布。"
        out_notes = Path(args.write_notes_file)
        out_notes.parent.mkdir(parents=True, exist_ok=True)
        out_notes.write_text(extracted, encoding="utf-8")
        return 0
    if args.print_notes:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        extracted = extract_changelog_notes(version)
        print(extracted or f"FormulaOCR v{version} Windows 安装包正式发布。")
        return 0

    verify_version_consistency(version)
    dist_app_dir = PROJECT_ROOT / "dist" / "FormulaOCR"
    if args.skip_pyinstaller:
        verify_reused_dist(dist_app_dir, version)

    notes = args.notes
    if args.notes_file:
        notes = Path(args.notes_file).read_text(encoding="utf-8")
    if not notes.strip():
        notes = extract_changelog_notes(version)

    iscc = find_iscc()
    if iscc is None:
        raise FileNotFoundError(
            "未检测到 Inno Setup 6（ISCC.exe）。可运行 `winget install JRSoftware.InnoSetup` 安装后再试。"
        )

    model_dir = PROJECT_ROOT / "models" / DEFAULT_LOCAL_MODEL_SUBDIR
    output_dir = PROJECT_ROOT / "release_out"

    ensure_model_dir(model_dir, allow_download=args.download_model)

    if not args.skip_pyinstaller:
        if (dist_app_dir / "data").exists():
            raise RuntimeError(
                f"检测到 {dist_app_dir / 'data'} 存在运行数据，为防 PyInstaller 覆盖清空，请先备份移走该目录。"
            )
        run_cmd(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                str(PROJECT_ROOT / "formula_ocr.spec"),
                "--clean",
                "--noconfirm",
            ]
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="formula_ocr_stage_") as tmp_dir:
        staging_dir = Path(tmp_dir) / "FormulaOCR"
        stage_clean_dist(dist_app_dir, staging_dir)

        common_defs = [
            f"/DMyAppVersion={version}",
            f"/DMyRuntimeRevision={RUNTIME_REVISION}",
            f"/DSourceDistDir={staging_dir}",
            f"/DOutputDir={output_dir}",
        ]

        run_cmd(
            [
                str(iscc),
                *common_defs,
                f"/DModelDir={model_dir}",
                str(PROJECT_ROOT / "installer" / "formula_ocr.iss"),
            ]
        )
        run_cmd(
            [
                str(iscc),
                *common_defs,
                str(PROJECT_ROOT / "installer" / "formula_ocr_patch.iss"),
            ]
        )

    setup_exe = output_dir / f"FormulaOCR-v{version}-Setup.exe"
    update_exe = output_dir / f"FormulaOCR-v{version}-Update.exe"
    if not setup_exe.exists() or not update_exe.exists():
        raise FileNotFoundError("Inno Setup 未生成预期的 Setup.exe / Update.exe")

    manifest = build_manifest(
        version=version,
        repo=GITHUB_REPO,
        runtime_revision=RUNTIME_REVISION,
        notes=notes,
        setup_exe=setup_exe,
        update_exe=update_exe,
    )

    sums_lines = [
        f"{manifest['installer']['sha256']}  {setup_exe.name}",
        f"{manifest['patch']['sha256']}  {update_exe.name}",
    ]
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (output_dir / "latest.json").write_text(manifest_text, encoding="utf-8")
    if args.update_manifest:
        (PROJECT_ROOT / "latest.json").write_text(manifest_text, encoding="utf-8")

    print("[build] Done!")
    print(f"  Setup : {setup_exe} ({setup_exe.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  Update: {update_exe} ({update_exe.stat().st_size / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
