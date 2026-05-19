"""
Ocean Energy Model: 2026 Prediction
Compare with mainstream estimates
"""
import sys, json
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly
from models.path_A.reservoir import MultiReservoirModel
from models.path_B.mixed_layer import MixedLayerModel

HERE = Path(__file__).parent
ROOT = HERE.parent.parent

print("=" * 65)
print("  OCEAN ENERGY MODEL — 2026 PREDICTION")
print("=" * 65)

# ========== 1. Latest Mainstream Estimates ==========
MAINSTREAM = {
    'eei_2023': {
        'value': 0.92,
        'unit': 'W/m^2',
        'source': 'CERES EBAF Ed4.2 (Loeb+2024)',
        'note': '2022-2023 global mean TOA imbalance'
    },
    'eei_2010_2019': {
        'value': 0.79,
        'unit': 'W/m^2',
        'source': 'IPCC AR6 SPM',
        'note': '2010-2019 decadal mean'
    },
    'ohc_0_700_rate': {
        'value': 0.4,
        'unit': 'W/m^2',
        'source': 'NOAA NCEI / von Schuckmann+2023',
        'note': '0-700m warming rate ~10 ZJ/yr'
    },
    'ohc_total_rate': {
        'value': 0.6,
        'unit': 'W/m^2',
        'source': 'von Schuckmann+2023 (ESSD)',
        'note': '0-6000m inclusive: ~15 ZJ/yr'
    },
    'eei_acceleration': {
        'value': 0.03,
        'unit': 'W/m^2/decade',
        'source': 'Hansen+2023 / Loeb+2022',
        'note': 'EEI acceleration since 2000'
    }
}

print("\n--- 1. Mainstream EEI / OHC estimates ---")
for k, v in MAINSTREAM.items():
    print(f"  {k}: {v['value']:.2f} {v['unit']} ({v['source'][:50]})")

# ========== 2. Our Model: Refresh fittings ==========
print("\n--- 2. Our Model Fit (1959-2020) ---")

model = MultiReservoirModel()
model.load_data()

# Linear model on 1959-2020 only
result = model.fit_linear()
print(f"  Linear R2 = {result['r2']:.4f}")
print(f"  Contribution partitioning:")
print(f"    CO2:    β = {result['beta_co2']:+.4f}")
print(f"    Solar:  β = {result['beta_solar']:+.4f}")
print(f"    Volcano: β = {result['beta_volc']:+.4f}")

# ========== 3. Extend to 2026 ==========
print("\n--- 3. Forcing Extension to 2026 ---")

# CO2: Mauna Loa trend ~2.5 ppm/yr
df_co2_all = load_co2_yearly()
last_co2_year = df_co2_all['year'].max()
last_co2_ppm = df_co2_all['co2_ppm'].iloc[-1]
print(f"  Last CO2 obs: {int(last_co2_year)}: {last_co2_ppm:.1f} ppm")

# CO2 projection to 2026: extend at trend rate
trend_rate = np.polyfit(df_co2_all['year'].values[-10:], 
                        df_co2_all['co2_ppm'].values[-10:], 1)[0]
print(f"  CO2 trend (last 10yr): {trend_rate:.2f} ppm/yr")

co2_2026 = last_co2_ppm + trend_rate * (2026 - last_co2_year)
co2_rf_2026 = 5.35 * np.log(co2_2026 / 280.0)
print(f"  CO2 2026 projection: {co2_2026:.1f} ppm (RF={co2_rf_2026:.2f} W/m^2)")

# SSN: 2026 is near solar max of cycle 25
# Cycle 25 max ~2025, so 2026 is decreasing but still high
ssn_all = load_ssn_yearly()
ssn_latest = ssn_all[ssn_all['year'] >= 2020]
print(f"  SSN 2020-2026:")
for _, r in ssn_latest.iterrows():
    print(f"    {int(r['year'])}: SSN={r['ssn_raw']:.0f}")

# Use the SSN we have to project the surface heat flux
ssn_2026 = ssn_latest[ssn_latest['year'] == 2026]
if len(ssn_2026) > 0:
    ssn_2026_val = ssn_2026.iloc[0]['ssn_raw']
else:
    ssn_2026_val = ssn_latest['ssn_raw'].iloc[-1] * 0.9  # rough extrapolation
print(f"  SSN 2026 (used): {ssn_2026_val:.0f}")

# Volcano: no major eruptions since 1991, background ~0.002 AOD
volc_2026 = -23 * 0.002  # -0.046 W/m^2

# ========== 4. ODE Prediction ==========
print("\n--- 4. ODE Prediction: 2021-2026 ---")

# Integrate on original data
df_ode = model.integrate(E0=[0, 0, 0, 0])
df_ode['year_int'] = df_ode['year'].astype(int)

# Get the last model state at 2020
last_state = df_ode[df_ode['year_int'] == 2020]
if len(last_state) > 0:
    E0_2021 = [
        last_state['E_ml'].iloc[0],
        last_state['E_deep'].iloc[0],
        last_state['E_ice'].iloc[0],
        last_state['E_land'].iloc[0],
    ]
else:
    E0_2021 = list(df_ode.iloc[-1][['E_ml','E_deep','E_ice','E_land']].values)
print(f"  2020 final state: E_ml={E0_2021[0]:.3f}, E_deep={E0_2021[1]:.3f}")

# Extrapolation: we can't stretch the ODE futher since it needs forcing data.
# Use linear model for prediction instead.
print("  (ODE uses 1959-2020 data; beyond that needs forcing extrapolation)")

# ========== 5. Linear Prediction for 2026 ==========
print("\n--- 5. Linear Model 2026 Prediction ---")

# Build prediction with extended forcing
ohc = load_ohc_yearly()
ssn = load_ssn_yearly()
co2 = load_co2_yearly()
volc = load_volcanic_aod_yearly()

# Full training set
df = pd.merge(ohc, ssn, on='year', how='inner')
df = pd.merge(df, co2, on='year', how='inner')
df = pd.merge(df, volc, on='year', how='left')
df['volc_rf'] = df['volc_rf'].fillna(0).astype(float)

# Standardize on training
train = df[df['year'] <= 2020].copy()
N = len(train)
S_z = (train['ssn_raw'] - train['ssn_raw'].mean()) / train['ssn_raw'].std()
C_z = (train['co2_rf'] - train['co2_rf'].mean()) / train['co2_rf'].std()
V_z = (train['volc_rf'] - train['volc_rf'].mean()) / train['volc_rf'].std()
O_z = (train['ohc_zj'] - train['ohc_zj'].mean()) / train['ohc_zj'].std()

# Fit
X_train = np.column_stack([
    np.ones(N), np.arange(N)/N, (np.arange(N)/N)**2 - 0.5,
    S_z, C_z, V_z,
])
beta, _, _, _ = np.linalg.lstsq(X_train, O_z, rcond=None)

# Build 2026 features
yr_2026_norm = np.array([(2026 - 1959)/(2020 - 1959)])  # same normalization
yr_2026_sq = yr_2026_norm**2 - 0.5

# SSN 2026
ssn_2026_z = (ssn_2026_val - train['ssn_raw'].mean()) / train['ssn_raw'].std()

# CO2 2026
co2_2026_z = (co2_rf_2026 - train['co2_rf'].mean()) / train['co2_rf'].std()

# Volcanic 2026 (background)
volc_2026_z = (-0.046 - train['volc_rf'].mean()) / train['volc_rf'].std()

X_2026 = np.array([1.0, yr_2026_norm[0], yr_2026_sq[0], 
                   ssn_2026_z, co2_2026_z, volc_2026_z])

# Predict
ohc_pred_z = X_2026 @ beta
ohc_pred_zj = ohc_pred_z * train['ohc_zj'].std() + train['ohc_zj'].mean()

# Current (2020) OHC
ohc_2020 = train['ohc_zj'].iloc[-1]

print(f"  2020 OHC: {ohc_2020:.1f} ZJ")
print(f"  2026 OHC (pred): {ohc_pred_zj:.1f} ZJ")
print(f"  ΔOHC 2020→2026: {ohc_pred_zj - ohc_2020:.1f} ZJ")
print(f"  Implied EEI 2020-2026: {(ohc_pred_zj - ohc_2020)/6/5.1e14*3.15576e7:+.2f} W/m^2")

# ========== 6. Comparison ==========
print("\n--- 6. Comparison with Mainstream ---")
print()
print(f"  {'Quantity':<30} {'Our Model':>12} {'Mainstream':>12} {'Match':>8}")
print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*8}")

# EEI implied from OHC rate
our_model_rate_W = (ohc_pred_zj - ohc_2020) / 6  # ZJ/yr
our_model_eei = our_model_rate_W * 1e21 / (5.1e14 * 3.15576e7)  # convert ZJ/yr to W/m^2
main_eei = MAINSTREAM['eei_2023']['value']

print(f"  {'EEI (W/m^2)':<30} {our_model_eei:>12.2f} {main_eei:>12.2f} ", end='')
print(f"{'*' if abs(our_model_eei-main_eei)<0.3 else ''}")

# OHC 2026 (ZJ)
our_ohc = ohc_pred_zj
print(f"  {'OHC 2026 (ZJ)':<30} {our_ohc:>12.1f} {'--':>12}")

# CO2 forcing
print(f"  {'CO2 RF 2026 (W/m^2)':<30} {co2_rf_2026:>12.2f} {'2.3(IPCC)':>12}")

# ========== 7. Path B: Thermal prediction ==========
print("\n--- 7. Path B: Temperature Prediction (2026) ---")

ml = MixedLayerModel()
ml.load_forcing()
df_b = ml.integrate()
df_b_latest = df_b[df_b['year'] >= 2020]
for _, r in df_b_latest.iterrows():
    print(f"  {int(r['year'])}: T_ml={r['T_ml']:+.3f}C, T_th={r['T_th']:+.3f}C, OHC={r['ohc_zj']:+.1f}ZJ")

# ========== 8. Summary ==========
print("\n" + "=" * 65)
print("  SUMMARY: 2026 Energy Budget Prediction")
print("=" * 65)
print(f"")
print(f"  Mainstream EEI estimate (2023):     {main_eei:.2f} W/m^2")
print(f"  IPCC AR6 decadal mean (2010-2019):  {MAINSTREAM['eei_2010_2019']['value']:.2f} W/m^2")
print(f"  Hansen et al. acceleration:          {MAINSTREAM['eei_acceleration']['value']:.2f} W/m^2/dec")
print(f"")
print(f"  Our multi-reservoir model (R^2={result['r2']:.3f}):")
print(f"  Projected OHC 2026:                 {ohc_pred_zj:.0f} ZJ")
print(f"  Implied ΔOHC 2020-2026:             {ohc_pred_zj-ohc_2020:.0f} ZJ")
print(f"  Implied mean EEI 2020-2026:         {our_model_eei:.2f} W/m^2")
print(f"")
print(f"  Key differences from mainstream:")
diff = abs(our_model_eei - main_eei)
if our_model_eei < main_eei:
    print(f"    Our EEI is {diff:.2f} W/m^2 BELOW mainstream")
    print(f"    Possible reasons:")
    print(f"    1. Missing: cloud feedback, AMOC heat transport, ice albedo")
    print(f"    2. Only 0-700m OHC (misses deep ocean ~30% of total)")
    print(f"    3. No aerosol indirect effect (cooling) causing EEI overestimate")
elif our_model_eei > main_eei:
    print(f"    Our EEI is {diff:.2f} W/m^2 ABOVE mainstream")
    print(f"    Our trend model may be overfitting")
else:
    print(f"    Our EEI matches mainstream within uncertainty")

print(f"\n  Data sources for mainstream comparison:")
print(f"  - Loeb et al. 2024: CERES EBAF Ed4.2")
print(f"  - von Schuckmann et al. 2023: Earth system heat uptake")
print(f"  - IPCC AR6 WG1 SPM: 2010-2019 decadal EEI")
print(f"  - Hansen et al. 2023: EEI acceleration")
print("=" * 65)

# Save
result_dict = {
    'mainstream_eei': main_eei,
    'our_eei_implied': round(our_model_eei, 3),
    'ohc_2026_pred': round(ohc_pred_zj, 1),
    'ohc_2020': round(ohc_2020, 1),
    'delta_ohc_2020_2026': round(float(ohc_pred_zj - ohc_2020), 1),
    'co2_rf_2026': round(co2_rf_2026, 2),
    'ssn_2026': round(ssn_2026_val, 1),
    'model_r2': result['r2'],
}
json.dump(result_dict, open('demo/ohc_2026_prediction.json', 'w'), indent=2)
print("\nSaved: demo/ohc_2026_prediction.json")
