from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'model' / 'saved_models'
REPORT_DIR = ROOT / 'docs' / 'report'


def main():
    metrics = json.loads((MODEL_DIR / 'metrics.json').read_text(encoding='utf-8'))
    names = list(metrics)
    metric_names = ['MAE','RMSE','R2']
    fig = make_subplots(rows=1,cols=3,subplot_titles=metric_names)
    for metric, col in zip(metric_names, range(1,4)):
        values = [metrics[name]['test'][metric] for name in names]
        fig.add_trace(go.Bar(x=names,y=values,name=metric,showlegend=False),1,col)
    fig.update_layout(title='So sánh hiệu suất các mô hình trên tập kiểm tra',height=520,template='plotly_white')
    predictions = pd.read_csv(MODEL_DIR / 'test_predictions.csv')
    sample = predictions.sample(min(500,len(predictions)),random_state=42).sort_values('Date')
    scatter = go.Figure()
    scatter.add_trace(go.Scatter(x=sample.Sales,y=sample.PredictedSales,mode='markers',name='Dự đoán'))
    low = min(sample.Sales.min(),sample.PredictedSales.min())
    high = max(sample.Sales.max(),sample.PredictedSales.max())
    scatter.add_trace(go.Scatter(x=[low,high],y=[low,high],mode='lines',name='Dự đoán lý tưởng'))
    scatter.update_layout(title='Giá trị thực tế và giá trị dự đoán',xaxis_title='Doanh số thực tế',yaxis_title='Doanh số dự đoán',template='plotly_white',height=520)
    best = min(metrics,key=lambda name:metrics[name]['test']['RMSE'])
    rows = ''.join(f'<tr><td>{name}</td><td>{v["test"]["MAE"]:,.4f}</td><td>{v["test"]["MSE"]:,.4f}</td><td>{v["test"]["RMSE"]:,.4f}</td><td>{v["test"]["R2"]:.4f}</td></tr>' for name,v in metrics.items())
    html = f'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Đánh giá mô hình</title><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>body{{font-family:Arial,sans-serif;background:#f3f6fb;color:#18243a;padding:30px}}main{{max-width:1250px;margin:auto}}h1{{color:#19345f}}section{{background:white;border-radius:12px;padding:18px;margin:18px 0;box-shadow:0 3px 14px #10204012}}table{{width:100%;border-collapse:collapse}}td,th{{padding:12px;text-align:right;border-bottom:1px solid #e5eaf2}}td:first-child,th:first-child{{text-align:left}}.best{{font-size:20px;color:#176b48;font-weight:bold}}</style></head><body><main><h1>Đánh giá và so sánh mô hình</h1><section><div class="best">Mô hình tốt nhất theo RMSE: {best}</div><p>Đánh giá trên tập kiểm tra theo cách chia dữ liệu theo thời gian, không trộn ngẫu nhiên các mốc thời gian.</p></section><section><h2>Bảng chỉ số đánh giá</h2><table><thead><tr><th>Mô hình</th><th>MAE</th><th>MSE</th><th>RMSE</th><th>R²</th></tr></thead><tbody>{rows}</tbody></table></section><section>{fig.to_html(full_html=False,include_plotlyjs=False)}</section><section>{scatter.to_html(full_html=False,include_plotlyjs=False)}</section></main></body></html>'''
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    (REPORT_DIR/'model_evaluation.html').write_text(html,encoding='utf-8')
    print(REPORT_DIR/'model_evaluation.html')

if __name__ == '__main__':
    main()
