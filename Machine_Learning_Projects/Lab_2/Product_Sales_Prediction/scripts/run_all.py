from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
commands = [
    [sys.executable, str(ROOT/'scripts'/'data_preparation.py')],
    [sys.executable, str(ROOT/'scripts'/'training.py')],
    [sys.executable, str(ROOT/'data'/'scripts'/'eda.py')],
    [sys.executable, str(ROOT/'scripts'/'eval.py')]
]
for command in commands:
    subprocess.run(command,cwd=ROOT,check=True)
