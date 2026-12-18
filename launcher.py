"""PyInstaller 独立可执行文件启动入口。"""

from formula_ocr.main import main

if __name__ == "__main__":
    raise SystemExit(main())
