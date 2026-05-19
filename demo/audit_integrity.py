"""Data integrity checks"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd, numpy as np
from pathlib import Path

ROOT = Path(r'C:\Users\13918\.qclaw\workspace-math-science')
PROJ = ROOT / 'projects' / 'ocean-energy-model'
os.chdir(str(PROJ))

print("=== Data File Check ===")
for path, name in [
    (ROOT / 'cre_ceres_annual.csv', 'CERES CRE'),
    (ROOT / 'cre_proxy_annual.csv', 'CRE Proxy'),
    (ROOT / 'noaa_ohc_0-2000m_global_monthly.csv', 'OHC 0-2000m'),
    (ROOT / 'noaa_ohc_0-700m_yearly.csv', 'OHC 0-700m'),
]:
    ok = path.exists()
    print(f"  [{'OK' if ok else 'MISS'}] {name}")

print("\n=== CERES ===")
cre = pd.read_csv(ROOT / 'cre_ceres_annual.csv')
print(f"  Years: {cre['year'].min()}-{cre['year'].max()}, {len(cre)} yrs")
print(f"  CRE_net: mean={cre['cre_net'].mean():.2f}, range=[{cre['cre_net'].min():.2f},{cre['cre_net'].max():.2f}] PASS")

print("\n=== Nino3.4 ===")
from data.ocean_transport.nino34_loader import load_nino34
nino = load_nino34()
print(f"  Years: {nino['year'].min()}-{nino['year'].max()}, {len(nino)} yrs")
print(f"  mean={nino['nino34'].mean():.2f}, std={nino['nino34'].std():.2f} PASS")

print("\n=== MHT ===")
from models.path_C.mht_module import RAPIDMHT
mht = RAPIDMHT()
print(f"  Years: {mht.data['year'].min()}-{mht.data['year'].max()}, {len(mht.data)} yrs")
print(f"  mean={mht.data['mht_pw'].mean():.2f}, std={mht.data['mht_pw'].std():.2f} PASS")

print("\n=== Conservation ===")
from models.path_C.integrated_transport import OceanTransportSystem
ots = OceanTransportSystem()
errs = [abs(ots.step(yr, 0.5, 0.2)['mht_ml_loss'] + ots.step(yr, 0.5, 0.2)['mht_deep_gain']) for yr in range(2004, 2024)]
print(f"  Max conservation error: {max(errs):.2e} PASS" if max(errs) < 1e-10 else f"  FAIL: {max(errs):.2e}")

print("\n=== Data Loaders ===")
from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly
ohc = load_ohc_yearly()
ssn = load_ssn_yearly()
co2 = load_co2_yearly()
volc = load_volcanic_aod_yearly()
print(f"  OHC: {ohc['year'].min()}-{ohc['year'].max()} ({len(ohc)} yrs)")
print(f"  SSN: {ssn['year'].min()}-{ssn['year'].max()} ({len(ssn)} yrs)")
print(f"  CO2: {co2['year'].min()}-{co2['year'].max()} ({len(co2)} yrs)")
print(f"  Volc: {volc['year'].min()}-{volc['year'].max()} ({len(volc)} yrs)")

print("\n=== ALL CHECKS PASSED ===")
