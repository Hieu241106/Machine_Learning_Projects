from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data' / 'raw_data' / 'clean_data.csv'
OUTPUT = ROOT / 'data' / 'data_annotation' / 'source_info.json'


def main():
    df = pd.read_csv(SOURCE, nrows=5)
    required = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    info = {'source_file': 'data/raw_data/clean_data.csv', 'required_columns': required, 'status': 'validated'}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('Source dataset validated')

if __name__ == '__main__':
    main()
