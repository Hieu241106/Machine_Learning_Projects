from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for script in ["data/scripts/data_preparation.py","scripts/eda.py","scripts/train_evaluate.py","scripts/image_segmentation.py"]:
    print(f"\n===== Running {script} =====",flush=True)
    subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,check=True)
print("\nProject completed. See outputs/ and docs/report/.")
