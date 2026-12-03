from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data' / 'raw_data' / 'clean_data.csv'
OUTPUT = ROOT / 'data' / 'data_annotation' / 'processed_transactions.csv'


def main():
    df = pd.read_csv(SOURCE)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df['StockCode'] = df['StockCode'].astype(str).str.strip()
    df['Country'] = df['Country'].fillna('Unknown').astype(str).str.strip()
    df['Description'] = df['Description'].fillna('Unknown').astype(str).str.strip()
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['UnitPrice'] = pd.to_numeric(df['UnitPrice'], errors='coerce')
    df = df.dropna(subset=['InvoiceDate', 'StockCode', 'Quantity', 'UnitPrice'])
    df = df.drop_duplicates()
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df['Sales'] = df['Quantity'] * df['UnitPrice']
    df = df[(df['Sales'] > 0) & (df['Sales'] <= df['Sales'].quantile(0.995))]
    df.to_csv(OUTPUT, index=False)
    print(f'{len(df):,} valid transaction lines saved to {OUTPUT}')

if __name__ == '__main__':
    main()
