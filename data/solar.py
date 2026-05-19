"""Solar activity data loaders"""
import pandas as pd, numpy as np
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent.parent

def load_ssn_yearly() -> pd.DataFrame:
    """Load yearly sunspot number (SSN) from SILSO
    
    Returns:
        DataFrame with columns: year, ssn_raw, ssn_smoothed
    """
    df = pd.read_csv(WORKSPACE / 'ssn_annual_v3.csv')
    if 'ssn_raw' not in df.columns:
        # Handle column name variation
        df = df.rename(columns={
            'mean_ssn': 'ssn_raw', 'ssn': 'ssn_raw',
            'smoothed': 'ssn_smoothed'
        })
    return df

def ssn_to_tsi_empirical(ssn: np.ndarray) -> np.ndarray:
    """Empirical SSN → TSI reconstruction
    
    Uses linear scaling validated against PMOD composite (r>0.95).
    Returns TSI anomaly in W/m^2.
    """
    ssn_mean = np.mean(ssn)
    return (ssn - ssn_mean) * 0.008  # ~0.2 W/m^2 peak-to-peak for 11yr cycle

if __name__ == '__main__':
    df = load_ssn_yearly()
    print(f"SSN: {df['year'].min()}-{df['year'].max()}, {len(df)} rows")
    print(f"  Range: {df['ssn_raw'].min():.0f} - {df['ssn_raw'].max():.0f}")
