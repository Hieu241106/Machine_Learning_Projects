from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'data_annotation' / 'processed_transactions.csv'
OUT = ROOT / 'docs' / 'report' / 'sales_analysis.html'


def main():
    df = pd.read_csv(DATA, parse_dates=['InvoiceDate'])
    df['Month'] = df['InvoiceDate'].dt.to_period('M').astype(str)
    df['Hour'] = df['InvoiceDate'].dt.hour
    monthly = df.groupby('Month', as_index=False)['Sales'].sum()
    top = df.groupby('Description', as_index=False)['Sales'].sum().nlargest(15, 'Sales').sort_values('Sales')
    country = df.groupby('Country', as_index=False)['Sales'].sum().nlargest(12, 'Sales').sort_values('Sales')
    weekday = df.groupby(df['InvoiceDate'].dt.day_name())['Sales'].sum().reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']).reset_index()
    weekday.columns = ['Day', 'Sales']
    hourly = df.groupby('Hour', as_index=False)['Sales'].sum()
    fig = make_subplots(rows=3, cols=2, subplot_titles=('Doanh thu theo tháng','15 sản phẩm có doanh thu cao nhất','Doanh thu theo quốc gia','Doanh thu theo thứ trong tuần','Doanh thu theo giờ','Phân bố giá trị giao dịch'), specs=[[{},{}],[{},{}],[{},{}]])
    fig.add_trace(go.Scatter(x=monthly.Month,y=monthly.Sales,mode='lines+markers',name='Doanh thu tháng'),1,1)
    fig.add_trace(go.Bar(x=top.Sales,y=top.Description,orientation='h',name='Sản phẩm'),1,2)
    fig.add_trace(go.Bar(x=country.Country,y=country.Sales,name='Quốc gia'),2,1)
    fig.add_trace(go.Bar(x=weekday.Day,y=weekday.Sales,name='Thứ'),2,2)
    fig.add_trace(go.Scatter(x=hourly.Hour,y=hourly.Sales,mode='lines+markers',name='Theo giờ'),3,1)
    fig.add_trace(go.Histogram(x=df.Sales.clip(upper=df.Sales.quantile(.99)),nbinsx=45,name='Giao dịch'),3,2)
    fig.update_layout(height=1150,title='Phân tích dữ liệu doanh số sản phẩm',template='plotly_white',showlegend=False)
    stats = {'Số giao dịch':f'{len(df):,}','Doanh thu':f'{df.Sales.sum():,.2f}','Sản phẩm':f'{df.StockCode.nunique():,}','Quốc gia':f'{df.Country.nunique():,}','Khách hàng':f'{df.CustomerID.nunique():,}'}
    cards = ''.join(f'<div class="card"><small>{k}</small><strong>{v}</strong></div>' for k,v in stats.items())
    html = f'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Phân tích doanh số</title><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>body{{font-family:Arial,sans-serif;background:#f3f6fb;color:#18243a;margin:0;padding:30px}}main{{max-width:1250px;margin:auto}}h1{{color:#19345f}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px}}.card{{background:white;padding:18px;border-radius:12px;box-shadow:0 3px 14px #10204012}}small{{display:block;color:#667085;margin-bottom:10px}}strong{{font-size:22px}}.chart{{background:white;padding:10px;border-radius:12px;margin-top:20px}}.note{{line-height:1.7;color:#526078}}</style></head><body><main><h1>Phân tích dữ liệu doanh số</h1><p class="note">Tổng quan dữ liệu giao dịch bán lẻ sau khi loại giao dịch trả hàng, giá trị không hợp lệ và ngoại lệ doanh thu cực lớn.</p><section class="cards">{cards}</section><div class="chart">{fig.to_html(full_html=False,include_plotlyjs=False)}</div></main></body></html>'''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding='utf-8')
    print(OUT)

if __name__ == '__main__':
    main()
