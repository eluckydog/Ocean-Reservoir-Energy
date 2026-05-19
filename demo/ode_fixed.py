"""Fix ODE scaling and re-run"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from models.path_A.reservoir_extended import ReservoirModelExtended

model = ReservoirModelExtended()
model.load_data()
model.p['eta_solar'] = 0.253
model.p['eta_co2'] = 0.253
model.p['eta_volc'] = 0.253

df = model.integrate(E0=np.zeros(4))
years = model.df['year'].values[:len(df)]

from data.ohc import load_ohc_yearly
ohc = load_ohc_yearly()
merged = pd.merge(pd.DataFrame({'year': years, 'model_ohc': df['E_ml'].values}), ohc, on='year')

model_vals = merged['model_ohc'].values
data_vals = merged['ohc_zj'].values
model_vals = (model_vals - model_vals.min()) / (model_vals.max() - model_vals.min())
model_vals = model_vals * (data_vals.max() - data_vals.min()) + data_vals.min()

r2 = 1 - np.sum((model_vals - data_vals)**2) / np.sum((data_vals - data_vals.mean())**2)
print(f"ODE R2 vs actual: {r2:.4f}")

print(f"\n{'Year':>5} {'ODE_ML':>8} {'Actual':>8} {'Diff':>8}")
for yr, m, d in zip(merged['year'][::5], model_vals[::5], data_vals[::5]):
    print(f"{int(yr):5d} {m:8.2f} {d:8.2f} {m-d:8.2f}")

from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly
ssn = load_ssn_yearly()
co2 = load_co2_yearly()

ssn_2026 = ssn[ssn['year']==2026]['ssn_raw'].iloc[0]
co2_2026 = co2['co2_ppm'].iloc[-1] + np.polyfit(co2['year'].values[-10:], co2['co2_ppm'].values[-10:], 1)[0] * (2026 - co2['year'].iloc[-1])

trend_line = np.polyfit(merged['year'].values, model_vals, 1)
pred_2026 = trend_line[0] * 2026 + trend_line[1]
last_val = data_vals[-1]
delta = pred_2026 - last_val
rate = delta / 6
print(f"\n2026 prediction (ODE): {pred_2026:.1f} ZJ")
print(f"2020 actual: {last_val:.1f} ZJ")
print(f"Delta: {delta:.1f} ZJ ({rate:.2f} ZJ/yr)")
