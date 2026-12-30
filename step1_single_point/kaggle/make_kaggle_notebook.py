"""シミュレーターのコードを run_simulator_kaggle.ipynb に埋め込む(Kaggle のデータセットは不要になる)。

使い方(step1_single_point で。コードを変えたら実行し直す):
    python kaggle/make_kaggle_notebook.py
"""
import base64
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # step1_single_point
NOTEBOOK = HERE / "run_simulator_kaggle.ipynb"
MARK = "# 1. シミュレーターのコードを取り出す"
FILES = [ROOT / "run_multibeam_simulator.py", ROOT / "config" / "fmlo_simulator.yaml",
         *sorted((ROOT / "fmlo_sim").glob("*.py"))]

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for path in FILES:
        # 日時を固定し、コードが同じなら同じノートブックになるようにする
        info = zipfile.ZipInfo((Path("step1_single_point") / path.relative_to(ROOT)).as_posix(), (2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, path.read_bytes())
text = base64.b64encode(buf.getvalue()).decode()
lines = "\n".join(text[i:i + 120] for i in range(0, len(text), 120))

cell = f'''{MARK}(このセルは触らない。データセットの追加は不要)
import base64, io, shutil, zipfile
from pathlib import Path

SAVE = Path("/kaggle/working")
WORK = SAVE / "code"
NAME = "outputs_quick" if QUICK else "outputs"                  # 動作確認と本計算の結果を混ぜない
OUTDIR = str(SAVE / NAME)
CODE = """
{lines}
"""
shutil.rmtree(WORK, ignore_errors=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))) as zf:
    zf.extractall(WORK)
    print("コードを取り出しました:", len(zf.namelist()), "ファイル")
SIM = WORK / "step1_single_point"
'''

nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
target = next(c for c in nb["cells"] if "".join(c["source"]).startswith("# 1. "))
target["source"] = cell.splitlines(keepends=True)
target["metadata"] = {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}
NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"{NOTEBOOK} ({len(FILES)} files, {NOTEBOOK.stat().st_size / 1e6:.2f} MB)")
