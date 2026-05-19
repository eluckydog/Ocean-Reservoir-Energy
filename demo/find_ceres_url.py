"""Download CERES CRE from NASA POWER API and compute cloud modulation"""
import urllib.request, ssl, json, numpy as np, pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

WORKSPACE = Path(r'C:\Users\13918\.qclaw\workspace-math-science')

# NASA POWER global (0,0) - gives single point time series
# CRE_sw = ALLSKY_SFC_SW_DWN - CLRSKY_SFC_SW_DWN
# We need global mean. POWER has a global parameter option.

# Approach: use the POWER API for a single point (0,0) which gives clear-sky vs all-sky
# This gives the cloud shortwave modulation at the equator
# For global mean, we'd need spatial averaging, but let's first see what we get.

params = {
    'parameters': 'ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN',
    'community': 'RE',
    'longitude': 0,
    'latitude': 0,
    'start': 2000,
    'end': 2025,
    'format': 'JSON',
}

url = 'https://power.larc.nasa.gov/api/temporal/monthly/point?' + '&'.join(f'{k}={v}' for k,v in params.items())
print(f'Fetching: {url[:80]}...')

req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
r = urllib.request.urlopen(req, timeout=20, context=ctx)
data = json.loads(r.read().decode('utf-8'))

props = data['properties']['parameter']
allsky = pd.Series(props['ALLSKY_SFC_SW_DWN'])
clrsky = pd.Series(props['CLRSKY_SFC_SW_DWN'])

print(f'All-sky: {len(allsky)} months')
print(f'  Mean: {allsky.mean():.1f} W/m^2')
print(f'  Std:  {allsky.std():.1f} W/m^2')

# compute CRE-like: cloud shortwave effect
cloud_sw_sfc = allsky - clrsky  # negative = clouds reduce SW at surface
print(f'\nCloud SW surface effect:')
print(f'  Mean: {cloud_sw_sfc.mean():.1f} W/m^2')
print(f'  Std:  {cloud_sw_sfc.std():.1f} W/m^2')
print(f'  Range: [{cloud_sw_sfc.min():.1f}, {cloud_sw_sfc.max():.1f}]')

# Monthly -> Annual
years = [int(str(idx)[:4]) for idx in cloud_sw_sfc.index]
months = [int(str(idx)[4:]) for idx in cloud_sw_sfc.index]
df = pd.DataFrame({'year': years, 'month': months, 'cloud_sw': cloud_sw_sfc.values})
df_ann = df.groupby('year')['cloud_sw'].mean().reset_index()

print(f'\nAnnual cloud SW effect (equator):')
for _, r in df_ann.iterrows():
    print(f'  {int(r.year)}: {r.cloud_sw:.1f} W/m^2')

# Also get global mean from NASA POWER 
# POWER has a "Global" community option, but for full global we need spatial
# Let's try: there's no direct global mean from POWER single-point API
# But the equator point gives a reasonable cloud time series

# Save
df_ann.to_csv(WORKSPACE / 'cre_nasa_power_annual.csv', index=False)
print(f'\nSaved: cre_nasa_power_annual.csv')

# Show key statistics for model integration
print(f'\nCRE statistics for model:')
print(f'  Mean: {cloud_sw_sfc.mean():.1f} W/m^2')
print(f'  Anomaly std: {cloud_sw_sfc.std():.1f} W/m^2')
print(f'  vs CERES EBAF global CRE std: ~0.5-0.8 W/m^2') 
print(f'  Note: equator point under-represents full global cloud variability')
