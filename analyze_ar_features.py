import pandas as pd
from pathlib import Path
import plotly.express as px
import json

df = pd.read_csv(r'C:\Users\Vissal\Downloads\New_WEC_Fault_detection\WEC-Sim\demostage\Matlab\dataset_windows\ar_features.csv')

for c in ['severity','bestOrder','residualVar','ar1','ar2','ar3','ar4','ar5','ar6','ar7','ar8','ar9','ar10']:
    df[c] = pd.to_numeric(df[c], errors='coerce')

out = Path('output')
out.mkdir(exist_ok=True)

agg = df.groupby('severity', as_index=False).agg(
    bestOrder_mean=('bestOrder', 'mean'),
    residualVar_mean=('residualVar', 'mean')
)

fig1 = px.scatter(
    agg, x='severity', y='bestOrder_mean',
    trendline='ols',
    labels={'severity': 'Severity', 'bestOrder_mean': 'Best ord'},
    title='Best AR Order vs Severity (windowed RM3 data)'
)
fig1.update_xaxes(title_text='Severity')
fig1.update_yaxes(title_text='Best ord')
fig1.update_layout(
    title={'text': 'Best AR Order vs Severity<br><span style="font-size:18px;font-weight:normal;">Source: ar_features.csv | window-mean trend</span>'}
)
fig1.write_image(out/'severity_vs_bestOrder.png')
with open(out/'severity_vs_bestOrder.png.meta.json', 'w') as f:
    json.dump({'caption': 'Best AR Order vs Severity', 'description': 'Scatter plot with trendline showing mean best AR order by severity level.'}, f)

fig2 = px.scatter(
    agg, x='severity', y='residualVar_mean',
    trendline='ols',
    labels={'severity': 'Severity', 'residualVar_mean': 'Resid var'},
    title='Residual Variance vs Severity (windowed RM3 data)'
)
fig2.update_yaxes(type='log', title_text='Resid var')
fig2.update_xaxes(title_text='Severity')
fig2.update_layout(
    title={'text': 'Residual Variance vs Severity<br><span style="font-size:18px;font-weight:normal;">Source: ar_features.csv | mean values by severity</span>'}
)
fig2.write_image(out/'severity_vs_residualVar.png')
with open(out/'severity_vs_residualVar.png.meta.json', 'w') as f:
    json.dump({'caption': 'Residual Variance vs Severity', 'description': 'Scatter plot with trendline showing mean residual variance by severity level on a logarithmic scale.'}, f)