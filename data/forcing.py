"""CO2 and volcanic forcing data loaders"""
import pandas as pd, numpy as np
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent.parent

def load_co2_yearly() -> pd.DataFrame:
    """Load NOAA Mauna Loa CO2 annual (1959-2025)
    
    Returns:
        DataFrame with columns: year, co2_ppm, co2_rf (W/m^2)
    """
    lines = open(WORKSPACE / 'co2_annual.txt', 'r', encoding='utf-8').read().strip().split('\n')
    records = {'year': [], 'co2_ppm': []}
    for line in lines:
        if line.startswith('#'):
            continue
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                records['year'].append(int(parts[0]))
                records['co2_ppm'].append(float(parts[1]))
            except:
                pass
    df = pd.DataFrame(records)
    C0 = 280.0
    df['co2_rf'] = 5.35 * np.log(df['co2_ppm'] / C0)
    return df

def load_volcanic_aod_yearly(start_year: int = 1850, end_year: int = 2020) -> pd.DataFrame:
    """Load GISS stratospheric AOD and convert to radiative forcing
    
    Returns:
        DataFrame with columns: year, aod_global, aod_nh, aod_sh, volc_rf (W/m^2)
    """
    lines = open(WORKSPACE / 'strataer_aod_data.txt', 'r', encoding='utf-8').read().strip().split('\n')
    
    # Skip header
    data_start = 0
    for i, l in enumerate(lines):
        if l.strip() and not l.startswith('#') and not l.startswith('year') and not l.startswith('  '):
            try:
                float(l.strip().split()[0])
                data_start = i
                break
            except:
                continue
    
    records = {'year_frac': [], 'aod_global': [], 'aod_nh': [], 'aod_sh': []}
    for l in lines[data_start:]:
        l = l.strip()
        if not l or l.startswith('#'):
            continue
        parts = l.split()
        if len(parts) >= 4:
            try:
                records['year_frac'].append(float(parts[0]))
                records['aod_global'].append(float(parts[1]))
                records['aod_nh'].append(float(parts[2]))
                records['aod_sh'].append(float(parts[3]))
            except:
                pass
    
    df = pd.DataFrame(records)
    df['year'] = df['year_frac'].astype(int)
    df_ann = df.groupby('year')[['aod_global','aod_nh','aod_sh']].mean().reset_index()
    # Convert AOD to RF
    AOD_to_RF = -23.0  # W/m^2 per unit AOD at 550nm
    df_ann['volc_rf'] = df_ann['aod_global'] * AOD_to_RF
    df_ann = df_ann[(df_ann['year'] >= start_year) & (df_ann['year'] <= end_year)]
    return df_ann

if __name__ == '__main__':
    co2 = load_co2_yearly()
    print(f"CO2: {co2['year'].min()}-{co2['year'].max()}, {len(co2)} rows")
    print(f"  RF: {co2['co2_rf'].min():.2f} - {co2['co2_rf'].max():.2f} W/m^2")
    volc = load_volcanic_aod_yearly(1955, 2020)
    major = volc[volc['aod_global'] > 0.008]
    print(f"Major eruptions: {len(major)}")
    for _, r in major.iterrows():
        print(f"  {int(r['year'])}: AOD={r['aod_global']:.4f}, RF={r['volc_rf']:.1f} W/m^2")
