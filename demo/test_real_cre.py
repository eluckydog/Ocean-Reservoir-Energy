"""Test model with REAL CERES CRE data"""
import numpy as np, pandas as pd
from pathlib import Path; import sys
sys.path.append(str(Path(__file__).parent.parent))
from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly

WORKSPACE = Path(r'C:\Users\13918\.qclaw\workspace-math-science')

# Load real CERES CRE
cre = pd.read_csv(WORKSPACE / 'cre_ceres_annual.csv')
print(f"REAL CERES CRE loaded: {cre['year'].min()}-{cre['year'].max()}")
print(f"  CRE_net: mean={cre['cre_net'].mean():+.2f}, std={cre['cre_net'].std():+.2f}")

# Load other data
ohc = load_ohc_yearly()
ssn = load_ssn_yearly()
co2 = load_co2_yearly()
volc = load_volcanic_aod_yearly()

df = pd.merge(ohc, ssn, on='year', how='inner')
df = pd.merge(df, co2, on='year', how='inner')
df = pd.merge(df, volc, on='year', how='left')
df['volc_rf'] = df['volc_rf'].fillna(0).astype(float)
df = pd.merge(df, cre[['year','cre_net']], on='year', how='left')
df = df.dropna(subset=['cre_net'])

# Use 2000-2020 for training
train = df[df['year'] <= 2020].copy()
N = len(train)
print(f"\nTraining: {train['year'].min()}-{train['year'].max()} ({N} yrs)")

S = (train['ssn_raw'] - train['ssn_raw'].mean()) / train['ssn_raw'].std()
C = (train['co2_rf'] - train['co2_rf'].mean()) / train['co2_rf'].std()
V = (train['volc_rf'] - train['volc_rf'].mean()) / train['volc_rf'].std()
O = (train['ohc_zj'] - train['ohc_zj'].mean()) / train['ohc_zj'].std()

# CRE anomaly
cre_mean = train['cre_net'].mean()
train['cre_anom'] = train['cre_net'] - cre_mean
Cl_std = train['cre_anom'].std()
Cl = train['cre_anom'] / Cl_std

# Model WITHOUT CRE
X1 = np.column_stack([np.ones(N), np.arange(N)/N, S, C, V])
b1, _, _, _ = np.linalg.lstsq(X1, O, rcond=None)
p1 = X1 @ b1
r2_1 = 1 - np.sum((O - p1)**2) / np.sum((O.mean() - O)**2)

# Model WITH CRE
X2 = np.column_stack([np.ones(N), np.arange(N)/N, S, C, V, Cl])
b2, _, _, _ = np.linalg.lstsq(X2, O, rcond=None)
p2 = X2 @ b2
r2_2 = 1 - np.sum((O - p2)**2) / np.sum((O.mean() - O)**2)

print(f"\nModel comparison:")
print(f"  Without CRE: R2 = {r2_1:.4f}")
print(f"  With CRE:    R2 = {r2_2:.4f}")
print(f"  Delta R2:    {r2_2 - r2_1:.4f}")
print(f"  CRE beta:    {b2[5]:+.4f}")
print(f"  CRE effect:  {b2[5] * Cl_std:.3f} ZJ per 1 W/m^2 CRE_anom")
print(f"  => {b2[5] * Cl_std * 1e21/(5.1e14*3.15576e7):.3f} W/m^2 OHC per W/m^2 CRE")
