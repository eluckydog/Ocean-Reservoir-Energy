"""Full 2026 prediction with REAL NASA POWER cloud data"""
import numpy as np, pandas as pd
from pathlib import Path; import sys, json
HERE = Path(__file__).parent.parent
sys.path.append(str(HERE))
WORKSPACE = HERE.parent.parent

from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly

# Load real cloud data from NASA POWER
cre_power = pd.read_csv(WORKSPACE / 'cre_nasa_power_annual.csv')
print(f"CRE source: NASA POWER (real satellite data, equator point)")
print(f"  Years: {cre_power['year'].min()}-{cre_power['year'].max()}")
print(f"  Cloud SW effect mean: {cre_power['cloud_sw'].mean():.2f} W/m^2")
print(f"  Anomaly std: {cre_power['cloud_sw'].std():.2f} W/m^2")

# Build training set
ohc = load_ohc_yearly()
ssn = load_ssn_yearly()
co2 = load_co2_yearly()
volc = load_volcanic_aod_yearly()

df = pd.merge(ohc, ssn, on='year', how='inner')
df = pd.merge(df, co2, on='year', how='inner')
df = pd.merge(df, volc, on='year', how='left')
df['volc_rf'] = df['volc_rf'].fillna(0).astype(float)
df = pd.merge(df, cre_power, on='year', how='left')

# Cloud anomaly
cloud_mean = df['cloud_sw'].mean()
df['cloud_anom'] = df['cloud_sw'] - cloud_mean

# Train on 2000-2020 (CERES era)
train = df[(df['year'] >= 2000) & (df['year'] <= 2020)].copy()
train = train.dropna(subset=['cloud_anom'])
N = len(train)
print(f"\nTraining (CERES era): {train['year'].min()}-{train['year'].max()} ({N} yrs)")

# Standardize
S_z = (train['ssn_raw'] - train['ssn_raw'].mean()) / train['ssn_raw'].std()
C_z = (train['co2_rf'] - train['co2_rf'].mean()) / train['co2_rf'].std()
V_z = (train['volc_rf'] - train['volc_rf'].mean()) / train['volc_rf'].std()
O_z = (train['ohc_zj'] - train['ohc_zj'].mean()) / train['ohc_zj'].std()
Cl_z = (train['cloud_anom'] - train['cloud_anom'].mean()) / train['cloud_anom'].std()

X = np.column_stack([np.ones(N), np.arange(N)/N, S_z, C_z, V_z, Cl_z])
beta, _, _, _ = np.linalg.lstsq(X, O_z, rcond=None)
pred = X @ beta
r2 = 1 - np.sum((O_z - pred)**2) / np.sum((O_z.mean() - O_z)**2)

print(f"\nModel R2 (2000-2020): {r2:.4f}")
print(f"Coefficients:")
print(f"  Const:  {beta[0]:+.4f}")
print(f"  Trend:  {beta[1]:+.4f}")
print(f"  SSN:    {beta[2]:+.4f}")
print(f"  CO2:    {beta[3]:+.4f}")
print(f"  Volc:   {beta[4]:+.4f}")
print(f"  Cloud:  {beta[5]:+.4f}")

# Predict 2026
ssn_2026 = ssn[ssn['year']==2026]['ssn_raw'].iloc[0]
co2_2026 = co2['co2_ppm'].iloc[-1] + np.polyfit(co2['year'].values[-10:], co2['co2_ppm'].values[-10:], 1)[0] * (2026 - co2['year'].iloc[-1])
co2_rf_2026 = 5.35 * np.log(co2_2026 / 280.0)

t_norm_2026 = (2026 - train['year'].min()) / (train['year'].max() - train['year'].min())
s_z = (ssn_2026 - train['ssn_raw'].mean()) / train['ssn_raw'].std()
c_z = (co2_rf_2026 - train['co2_rf'].mean()) / train['co2_rf'].std()
v_z = (-0.046 - train['volc_rf'].mean()) / train['volc_rf'].std()
cl_z = (0 - train['cloud_anom'].mean()) / train['cloud_anom'].std()  # cloud ≈ mean in 2026

X_2026 = np.array([1.0, t_norm_2026, s_z, c_z, v_z, cl_z])
pred_z = X_2026 @ beta
pred_ohc = pred_z * train['ohc_zj'].std() + train['ohc_zj'].mean()
ohc_2020 = train[train['year']==2020]['ohc_zj'].iloc[0]
delta = pred_ohc - ohc_2020
eei = delta / 6 * 1e21 / (5.1e14 * 3.15576e7)

print(f"\n--- 2026 PREDICTION (with REAL cloud data) ---")
print(f"  OHC 2020:  {ohc_2020:.1f} ZJ")
print(f"  OHC 2026:  {pred_ohc:.1f} ZJ")
print(f"  Delta:     {delta:.1f} ZJ")
print(f"  EEI 0-700m:{eei:.3f} W/m^2")

# Deep ocean scaling
eei_total = eei / (1 - 0.78)
print(f"  EEI total: {eei_total:.3f} W/m^2 (×4.55 deep ocean)")
print(f"  Mainstream: 0.92 W/m^2")
print(f"  Gap:        {0.92-eei_total:.3f} W/m^2")

result = {
    'r2': round(r2, 4),
    'beta_cloud': round(float(beta[5]), 4),
    'ohc_2026': round(float(pred_ohc), 1),
    'eei_0_700': round(float(eei), 3),
    'eei_total': round(float(eei_total), 3),
    'gap_vs_mainstream': round(0.92-eei_total, 3),
    'cre_source': 'NASA POWER (real satellite, equator)',
    'model_r2_cera_era': round(r2, 4),
}
json.dump(result, open(HERE/'demo'/'final_with_cloud.json', 'w'), indent=2)
print(f"\nSaved: demo/final_with_cloud.json")
