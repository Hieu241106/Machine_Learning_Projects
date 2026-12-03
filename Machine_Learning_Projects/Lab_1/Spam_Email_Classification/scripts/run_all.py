from pathlib import Path
import subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
steps = ["data/scripts/data_preparation.py", "scripts/eda.py", "scripts/train_evaluate.py", "scripts/predict.py"]
if not (ROOT / "data/raw_data/emails.csv").exists():      # no dataset supplied -> create the synthetic demo corpus
    steps.insert(0, "data/scripts/generate_sample_data.py")
for script in steps:
    print(f"\n===== Running {script} =====", flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
print("\nProject completed. See outputs/ and docs/report/.")
