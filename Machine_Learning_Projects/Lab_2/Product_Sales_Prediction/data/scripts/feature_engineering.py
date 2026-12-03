from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data' / 'data_annotation' / 'processed_transactions.csv'
OUTPUT = ROOT / 'data' / 'data_annotation' / 'model_data.csv'


def main():
    df = pd.read_csv(SOURCE, parse_dates=['InvoiceDate'])
    df['Date'] = df['InvoiceDate'].dt.floor('D')
    df['Year'] = df['InvoiceDate'].dt.year
    df['Month'] = df['InvoiceDate'].dt.month
    df['Day'] = df['InvoiceDate'].dt.day
    df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
    df['Hour'] = df['InvoiceDate'].dt.hour
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
    df['Quarter'] = df['InvoiceDate'].dt.quarter
    daily = df.groupby(['Date', 'StockCode', 'Country'], as_index=False).agg(
        Sales=('Sales', 'sum'), UnitPrice=('UnitPrice', 'mean'), Year=('Year', 'first'),
        Month=('Month', 'first'), Day=('Day', 'first'), DayOfWeek=('DayOfWeek', 'first'),
        Hour=('Hour', 'mean'), IsWeekend=('IsWeekend', 'first'), Quarter=('Quarter', 'first'),
        Description=('Description', 'first'))
    daily = daily.sort_values(['StockCode', 'Country', 'Date']).reset_index(drop=True)
    groups = daily.groupby(['StockCode', 'Country'], sort=False)['Sales']
    daily['SalesLag1'] = groups.shift(1)
    daily['SalesLag2'] = groups.shift(2)
    daily['SalesRolling3'] = groups.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    daily['ProductCode'] = pd.factorize(daily['StockCode'])[0]
    daily['CountryCode'] = pd.factorize(daily['Country'])[0]
    daily['SalesLag1'] = daily['SalesLag1'].fillna(0)
    daily['SalesLag2'] = daily['SalesLag2'].fillna(0)
    daily['SalesRolling3'] = daily['SalesRolling3'].fillna(0)
    daily.to_csv(OUTPUT, index=False)
    print(f'{len(daily):,} product-day records saved to {OUTPUT}')

if __name__ == '__main__':
    main()
