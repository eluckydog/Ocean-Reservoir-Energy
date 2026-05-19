"""Probe deep ocean data and cloud/albedo data availability"""
import pandas as pd, numpy as np
from pathlib import Path

HERE = Path(__file__).parent.parent
ROOT = HERE.parent.parent

# ============ 1. DEEP OCEAN (>700m) ============
print("=" * 50)
print("1. DEEP OCEAN > 700m")
print("=" * 50)

f_2000 = ROOT / 'noaa_ohc_0-2000m_global_monthly.csv'
df_2000 = pd.read_csv(f_2000)
print(f"0-2000m monthly: {df_2000['year'].min()}-{df_2000['year'].max()}, {len(df_2000)} rows")

# Annualize
df_ann_2000 = df_2000.groupby('year')['OHC_0-2000m_10^22J'].mean().reset_index()
df_ann_2000.columns = ['year', 'ohc_2000_10']
df_ann_2000['ohc_2000_zj'] = df_ann_2000['ohc_2000_10'] * 10.0
print(f"  0-2000m annual means ({len(df_ann_2000)} yr):")
print(df_ann_2000.to_string(index=False))

# Load 0-700m
ohc = pd.read_csv(ROOT / 'noaa_ohc_0-700m_yearly.csv', names=['year','ohc_700_10','ohc_700_det'])
ohc['ohc_700_zj'] = ohc['ohc_700_10'] * 10.0

# Merge
merged = pd.merge(ohc, df_ann_2000, on='year', how='inner')
merged['ohc_deep_zj'] = merged['ohc_2000_zj'] - merged['ohc_700_zj']
merged['deep_frac'] = merged['ohc_deep_zj'] / merged['ohc_2000_zj'] * 100

print(f"\nOverlap period ({len(merged)} yr from {merged['year'].min()}):")
print(" year  ohc_700_ZJ  ohc_2000_ZJ  deep_ZJ   deep_%")
for _, r in merged.iterrows():
    print(f" {int(r['year']):4d} {r['ohc_700_zj']:>10.1f} {r['ohc_2000_zj']:>11.1f} {r['ohc_deep_zj']:>7.1f} {r['deep_frac']:>6.1f}%")

# Acceleration test
x = merged['year'].values
y_deep = merged['ohc_deep_zj'].values
p = np.polyfit(x, y_deep, 1)
print(f"\nDeep ocean linear trend: {p[0]:.3f} ZJ/yr = {p[0]/5.1e14/3.15576e7*10**21:.4f} W/m^2")

# Split: early half vs late half
mid = len(merged) // 2
slope1 = np.polyfit(x[:mid] - x[0], y_deep[:mid], 1)[0]
slope2 = np.polyfit(x[mid:] - x[mid], y_deep[mid:], 1)[0]
print(f"Early (n={mid}) rate: {slope1:.3f} ZJ/yr")
print(f"Late  (n={len(merged)-mid}) rate: {slope2:.3f} ZJ/yr")
print(f"Deep acceleration: {slope2-slope1:.3f} ZJ/yr/dec" if slope2 > slope1 else "No acceleration detected")

# ============ 2. CAN WE EXTEND TO 2024-2025? ============
print("\n" + "=" * 50)
print("2. UPDATED OHC DATA CHECK")
print("=" * 50)

# Check if we have newer OHC files
ohc_files = list(ROOT.glob('*ohc*')) + list(ROOT.glob('*OHC*'))
print(f"OHC-related files ({len(ohc_files)}):")
for f in sorted(ohc_files):
    sz = f.stat().st_size
    print(f"  {f.name} ({sz/1024:.0f} KB)")

# ============ 3. CLOUD / ALBEDO DATA CHECK ============
print("\n" + "=" * 50)
print("3. CLOUD DATA CHECK (CERES/ISCCP)")
print("=" * 50)

# Check if any cloud data exists
all_files = list(ROOT.glob('*'))
cloud_files = [f for f in all_files if any(k in f.name.lower() for k in ['cre','ceres','isccp','cloud','albedo','nsidc'])]
print(f"Cloud/albedo files: {len(cloud_files)}")
for f in cloud_files:
    print(f"  {f.name}")
if not cloud_files:
    print("  (none found — need to download or parameterize)")

# ============ 4. WHAT WE CAN BUILD RIGHT NOW ============
print("\n" + "=" * 50)
print("4. BUILD PLAN")
print("=" * 50)
print("""
  A. Deep ocean:  PARSE existing 0-2000m data → add >700m reservoir
     ✓ Data: noaa_ohc_0-2000m_global_monthly.csv (2005-2020)
  
  B. Cloud:       SIMPLIFIED parameterization
     ✗ No direct cloud data → use cloud feedback factor λ_c ≈ +0.3 W/m^2/K
     (CMIP6 median net cloud feedback: +0.5, conservatively use +0.3)
  
  C. Albedo:      SEA ICE proxy
     ✗ No direct NSIDC data → use temperature-albedo parameterization
     α = α_0 - γ·ΔT → feedback = S_0·(dα/dT) ≈ +0.2 W/m^2/K
  
  Result: Extended Path A with λ_feedback * T(t) term
     dE/dt = F_total - E/τ + λ_feedback * T(t)
""")
