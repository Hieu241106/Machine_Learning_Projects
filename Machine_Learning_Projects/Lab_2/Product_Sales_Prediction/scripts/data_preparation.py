from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.scripts.data_collection import main as collect
from data.scripts.data_processing import main as process
from data.scripts.feature_engineering import main as engineer

if __name__ == '__main__':
    collect()
    process()
    engineer()
