"""Kaggle Dataset にアップロードするコード一式の zip を作る。

使い方(step1_single_point で):
    python kaggle/make_kaggle_zip.py            # kaggle/fmlo_sim_code.zip ができる

outputs/、__pycache__/、kaggle/ 自身は含めない。未コミットの変更もそのまま入る。
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # step1_single_point
OUT = HERE / "fmlo_sim_code.zip"
EXCLUDE_DIRS = {"outputs", "__pycache__", "kaggle", ".pytest_cache"}

n = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_dir() or EXCLUDE_DIRS & set(rel.parts):
            continue
        zf.write(path, Path("step1_single_point") / rel)
        n += 1
print(f"{OUT} ({n} files, {OUT.stat().st_size / 1e6:.2f} MB)")
