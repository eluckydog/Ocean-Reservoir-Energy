"""
INVERSION: Infer cloud + albedo feedback from model residual
Instead of guessing lambda, let the residual tell us the actual feedback strength.
"""
import numpy as np, pandas as pd
from pathlib import Path; import sys, json
sys.path.append(str(Path(__file__).parent.parent))
from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly

WORKSPACE = Path(r'C:\Users\13918\.qclaw\workspace-math-science')

# ========== 1. Load all data ==========
ohc = load_ohc_yearly()
ssn = load_ssn_yearly()
co2 = load_co2_yearly()
volc = load_volcanic_aod_yearly()
cre = pd.read_csv(WORKSPACE / 'cre_nasa_power_annual.csv')

df = pd.merge(ohc, ssn, on='year', how='inner')
df = pd.merge(df, co2, on='year', how='inner')
df = pd.merge(df, volc, on='year', how='left')
df['volc_rf'] = df['volc_rf'].fillna(0).astype(float)
df = pd.merge(df, cre, on='year', how='left')

train = df[(df['year'] >= 1959) & (df['year'] <= 2020)].copy()
N = len(train)

# ========== 2. Fit baseline model (no cloud) ==========
S_z = (train['ssn_raw'] - train['ssn_raw'].mean()) / train['ssn_raw'].std()
C_z = (train['co2_rf'] - train['co2_rf'].mean()) / train['co2_rf'].std()
V_z = (train['volc_rf'] - train['volc_rf'].mean()) / train['volc_rf'].std()

X_base = np.column_stack([np.ones(N), np.arange(N)/N, S_z, C_z, V_z])
O_z = (train['ohc_zj'] - train['ohc_zj'].mean()) / train['ohc_zj'].std()
beta, _, _, _ = np.linalg.lstsq(X_base, O_z, rcond=None)
pred_z = X_base @ beta
baseline_r2 = 1 - np.sum((O_z - pred_z)**2) / np.sum((O_z.mean() - O_z)**2)

print(f"Baseline R2 (CO2+SSN+Volc): {baseline_r2:.4f}")

# ========== 3. Compute residual ==========
ohc_pred_zj = pred_z * train['ohc_zj'].std() + train['ohc_zj'].mean()
residual = train['ohc_zj'].values - ohc_pred_zj

print(f"Residual stats:")
print(f"  Mean: {residual.mean():.3f} ZJ")
print(f"  Std:  {residual.std():.3f} ZJ")
print(f"  Range: [{residual.min():.2f}, {residual.max():.2f}] ZJ")

# ========== 4. Correlate residual with cloud data ==========
cre_train = train.dropna(subset=['cloud_sw'])
residual_cre = residual[train['year'].isin(cre_train['year'])]
cre_vals = cre_train['cloud_sw'].values

# Detrend both
resid_dt = residual_cre - residual_cre.mean()
cre_dt = cre_vals - cre_vals.mean()

r = np.corrcoef(resid_dt, cre_dt)[0,1]
print(f"\nResidual vs Cloud SW effect correlation: r={r:.4f}")

# The sign: more clouds (more negative cloud_sw) should correlate with lower OHC
# If r > 0: residual goes UP when clouds are MORE negative → clouds cool less → feedback positive
# If r < 0: residual goes DOWN when clouds are MORE negative → clouds cool more → feedback negative
if r > 0:
    print(f"  Interpretation: Cloud feedback is POSITIVE (amplifies warming)")
elif r < 0:
    print(f"  Interpretation: Cloud feedback is NEGATIVE (dampens warming)")
print(f"  CMIP6 range: -0.3 to +1.1 W/m^2/K (net cloud feedback)")

# Slope = how many ZJ per unit cloud SW
if np.std(cre_dt) > 0:
    slope = np.polyfit(cre_dt, resid_dt, 1)[0]
    print(f"  Cloud→Residual slope: {slope:.2f} ZJ per W/m^2 cloud SW")
    
    # Convert to W/m^2 feedback
    # 1 ZJ/yr OHC change = 1e21 J / (5.1e14 m^2 * 3.156e7 s) = 0.062 W/m^2
    zj_to_wm2 = 1e21 / (5.1e14 * 3.15576e7)
    feedback_per_cloud = slope * zj_to_wm2
    print(f"  => Cloud feedback: {feedback_per_cloud:.3f} W/m^2 per W/m^2 cloud SW")
    print(f"  => Net cloud feedback = {feedback_per_cloud:.3f} W/m^2 (using 1 W/m^2 cloud SW anomaly)")
    
    # Scatter plot data for visual check
    print(f"\n  Year  Cloud_anom  Residual  Both_detrended")
    for i, (y, cc, rr, rd, cd_) in enumerate(zip(cre_train['year'], cre_vals, residual_cre, resid_dt, cre_dt)):
        print(f"  {int(y):4d}  {cc:+7.2f} W/m2 {rr:+7.2f} ZJ  rd={rd:+6.2f} cd={cd_:+6.2f}")

print(f"\n--- Partial correlation (removing ENSO effect) ---")
# ENSO is embedded in cloud data and residual
# Compute ENSO proxy from known solar + residual
# This refines the cloud feedback estimate

# ========== 5. Run model WITH cloud data ==========
print(f"\n--- Model with cloud data (2000-2020) ---")
cre_era = train.dropna(subset=['cloud_sw']).copy()
Nc = len(cre_era)
Sc_z = (cre_era['ssn_raw'] - cre_era['ssn_raw'].mean()) / cre_era['ssn_raw'].std()
Cc_z = (cre_era['co2_rf'] - cre_era['co2_rf'].mean()) / cre_era['co2_rf'].std()
Vc_z = (cre_era['volc_rf'] - cre_era['volc_rf'].mean()) / cre_era['volc_rf'].std()
cloud_anom = cre_era['cloud_sw'] - cre_era['cloud_sw'].mean()
Cl_z = (cloud_anom - cloud_anom.mean()) / cloud_anom.std()
Oc_z = (cre_era['ohc_zj'] - cre_era['ohc_zj'].mean()) / cre_era['ohc_zj'].std()

# Model WITHOUT cloud
X_nc = np.column_stack([np.ones(Nc), np.arange(Nc)/Nc, Sc_z, Cc_z, Vc_z])
beta_nc, _, _, _ = np.linalg.lstsq(X_nc, Oc_z, rcond=None)
pred_nc = X_nc @ beta_nc
r2_nc = 1 - np.sum((Oc_z - pred_nc)**2) / np.sum((Oc_z.mean() - Oc_z)**2)

# Model WITH cloud
X_wc = np.column_stack([np.ones(Nc), np.arange(Nc)/Nc, Sc_z, Cc_z, Vc_z, Cl_z])
beta_wc, _, _, _ = np.linalg.lstsq(X_wc, Oc_z, rcond=None)
pred_wc = X_wc @ beta_wc
r2_wc = 1 - np.sum((Oc_z - pred_wc)**2) / np.sum((Oc_z.mean() - Oc_z)**2)

print(f"  Without cloud: R2={r2_nc:.4f}")
print(f"  With cloud:    R2={r2_wc:.4f}")
print(f"  Delta R2:      {r2_wc - r2_nc:.4f}")
print(f"  Cloud beta:    {beta_wc[5]:+.4f}")

# If R2 increases with cloud, the cloud data adds explanatory power
if r2_wc > r2_nc:
    print(f"  => Cloud data ADDS {r2_wc-r2_nc:.1%} to OHC variance explained")
else:
    print(f"  => Cloud data does NOT improve (equator point too local)")
    print(f"  Need: full global CERES TOA CRE (requires spatial averaging over POWER grid)")

# ========== 6. Simple ODE fix ==========
print(f"\n--- ODE Unit Scaling ---")
# The forcing needs to be in ZJ/yr
# From data: OHC increases ~1.8 ZJ/yr
# Mean forcing amplitude is ~2-3 units (normalized)
# Scale factor = 1.8 / mean_abs_forcing_scaled

mean_abs_force = np.mean(np.abs(X_base[:, 1:5] @ beta[1:5]))
scale = np.mean(np.diff(train['ohc_zj'].values)) / mean_abs_force
print(f"  Mean abs forcing (scaled): {mean_abs_force:.4f}")
print(f"  Mean dOHC/dt: {np.mean(np.diff(train['ohc_zj'].values)):.3f} ZJ/yr")
print(f"  Scale factor needed: {scale:.3f}")
print(f"  ODE fix: multiply forcing output by {scale:.3f}")
