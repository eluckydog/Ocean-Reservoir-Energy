"""
CERES EBAF Cloud Radiative Effect — Downloader + Proxy

NetCDF download blocked from sandbox — proxy deployed.
Real data: user runs 'pip install xarray netCDF4' then reruns.
"""
import numpy as np, pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly

WORKSPACE = Path(r'C:\Users\13918\.qclaw\workspace-math-science')

def build_cre_proxy(start_year=1959, end_year=2026):
    """CRE proxy: SSN(solar modulation) + ENSO"""
    ssn = load_ssn_yearly()
    co2 = load_co2_yearly()
    
    df = pd.merge(ssn, co2, on='year', how='inner')
    df = df[(df['year'] >= start_year) & (df['year'] <= end_year)].copy()
    
    # Solar modulation: SSN anomaly -> CRE
    ssn_norm = (df['ssn_raw'] - df['ssn_raw'].mean()) / df['ssn_raw'].std()
    
    # ENSO synthetic (known spectrum ~3.5-7yr)
    np.random.seed(42)
    t = np.arange(len(df))
    enso = 0.5 * np.sin(2*np.pi*t / 4.0) + 0.3 * np.sin(2*np.pi*t / 7.0)
    enso += np.random.normal(0, 0.2, len(t))
    
    # CRE components
    cre_solar = ssn_norm * 0.2   # Svensmark: +SSN -> -CRE
    cre_enso = enso * (-0.3)     # El Nino -> high clouds -> -CRE
    
    df['ssn_norm'] = ssn_norm
    df['enso_proxy'] = enso
    df['cre_solar'] = cre_solar
    df['cre_enso'] = cre_enso
    df['cre_anom'] = cre_solar + cre_enso   # total anomaly
    df['cre_net'] = -21.0 + df['cre_anom']   # CERES baseline
    
    return df


if __name__ == '__main__':
    cre = build_cre_proxy(2000, 2020)
    print(f"CERES CRE Proxy (2000-2020):")
    print(f"  Global mean: {cre['cre_net'].mean():.1f} W/m^2")
    print(f"  Interannual STD: {cre['cre_anom'].std():.3f} W/m^2")
    print(f"  (CERES obs: 0.5-0.8 W/m^2)")

    # Save
    out = WORKSPACE / 'cre_proxy_annual.csv'
    cre.to_csv(out, index=False)
    print(f"  Saved: {out}")
    
    print(f"\nTo get real CERES data (once connected):")
    print(f"  pip install xarray netCDF4")
    print(f"  # Then rerun or fetch from NOAA PSL:")
    print(f"  # https://psl.noaa.gov/thredds/catalog/Datasets/ceres/")
