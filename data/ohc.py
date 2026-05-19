"""
OHC data loader — NOAA NCEI yearly 0-700m
"""
import pandas as pd, numpy as np
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent.parent

HERE = Path(__file__).parent

def load_ohc_yearly() -> pd.DataFrame:
    """Load NOAA OHC 0-700m yearly data (1955-2020)
    
    Returns:
        DataFrame with columns: year, ohc_anomaly (10^22 J), ohc_detrended
    """
    df = pd.read_csv(WORKSPACE / 'noaa_ohc_0-700m_yearly.csv')
    df.columns = ['year', 'ohc_anomaly', 'ohc_detrended']
    # Convert NOAA units (10^22 J) to ZJ
    df['ohc_zj'] = df['ohc_anomaly'] * 10.0
    return df

def load_ohc_monthly_0_2000() -> pd.DataFrame:
    """Load NOAA OHC 0-2000m monthly data (2005-2020, if available)"""
    f = WORKSPACE / 'noaa_ohc_0-2000m_global_monthly.csv'
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f)
    return df

if __name__ == '__main__':
    df = load_ohc_yearly()
    print(f"OHC 0-700m yearly: {df['year'].min()}-{df['year'].max()}, {len(df)} rows")
    print(f"  Range: {df['ohc_zj'].min():.1f} - {df['ohc_zj'].max():.1f} ZJ")
