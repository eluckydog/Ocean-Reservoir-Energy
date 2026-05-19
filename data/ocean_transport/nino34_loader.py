"""
Nino 3.4 data loader from NOAA PSL + CPC sources
Parse fixed-format monthly data into annual mean anomaly
"""
import numpy as np

def load_nino34():
    """
    Loads Nino 3.4 monthly index, returns annual mean.
    """
    import pandas as pd
    base = (r'C:\Users\13918\.qclaw\workspace-math-science'
            r'\projects\ocean-energy-model\data\ocean_transport\\')
    
    # Try PSL file: year + 13 monthly columns
    psl_path = base + 'nino34_psl.data'
    try:
        df = pd.read_csv(psl_path, sep=r'\s+', header=None, skiprows=1)
        # Columns: year, jan-dec, annual
        df.columns = ['year'] + [f'm{m}' for m in range(1,13)] + ['ann']
        df = df[(df['m1'] > -90) & (df['m1'] < 90) & (df['year'] >= 1950)]
        monthly = df[[f'm{m}' for m in range(1,13)]].values
        annual = monthly.mean(axis=1)
        print(f"Nino3.4: PSL data, {len(df)} years")
        return pd.DataFrame({'year': df['year'].values.astype(int), 'nino34': annual})
    except Exception as e:
        print(f"Nino3.4 PSL fail: {e}")
    
    # Try CPC file: YR MON NINO1+2 ANOM NINO3 ANOM NINO4 ANOM NINO3.4 ANOM
    cpc_path = base + 'nino34_cpc.txt'
    try:
        df = pd.read_csv(cpc_path, sep=r'\s+', skiprows=1,
                         names=['yr','mon','n12','n12a','n3','n3a','n4','n4a','n34','n34a'])
        df = df[df['yr'] >= 1950]
        monthly = df.groupby('yr')['n34a'].mean().reset_index()
        monthly.columns = ['year', 'nino34']
        print(f"Nino3.4: CPC data (anomaly), {len(monthly)} years")
        return monthly
    except Exception as e:
        print(f"Nino3.4 CPC fail: {e}")
    
    # Fallback: synthetic recharge oscillator
    print("Nino3.4: synthetic (no data file)")
    years = np.arange(1950, 2026)
    t = np.arange(len(years))
    np.random.seed(7)
    nino = np.zeros(len(years))
    r, alpha, xi = 0.06, 0.3, 0.15
    h = 0
    for i in range(1, len(years)):
        noise = np.random.normal(0, xi)
        dn = -r * nino[i-1] - alpha * h + noise
        dh = r * nino[i-1]
        nino[i] = nino[i-1] + dn
        h = h + dh
    return pd.DataFrame({'year': years, 'nino34': nino})

# Test
if __name__ == '__main__':
    df = load_nino34()
    print(df.head(10))
    print(f"Mean: {df['nino34'].mean():.2f}, Std: {df['nino34'].std():.2f}")
