"""Download CERES EBAF TOA global mean CRE via OPeNDAP"""
import xarray as xr, numpy as np, pandas as pd
from pathlib import Path; import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path(r'C:\Users\13918\.qclaw\workspace-math-science')

url = ('https://opendap.larc.nasa.gov/opendap/hyrax/'
       'CERES/EBAF/TOA_Edition4.2.1/'
       'CERES_EBAF-TOA_Edition4.2.1_200003-202602.nc')

print(f"Opening...")
ds = xr.open_dataset(url, engine='netcdf4', decode_times=True, chunks=None)

# Check gtoa variables (global TOA) - these ARE the global means!
print(f"gtoa vars: {[v for v in ds.data_vars if v.startswith('gtoa')]}")
print(f"gtoa shape: {ds['gtoa_sw_all_mon'].shape}")

# Read global means directly - no need for spatial averaging!
gsw_all = ds['gtoa_sw_all_mon'].values  # global mean all-sky SW up (at TOA!)
glw_all = ds['gtoa_lw_all_mon'].values  # global mean all-sky LW up (at TOA!)
gsw_clr = ds['gtoa_sw_clr_c_mon'].values  # global mean clear-sky SW up
glw_clr = ds['gtoa_lw_clr_c_mon'].values  # global mean clear-sky LW up
gnet_all = ds['gtoa_net_all_mon'].values  # global mean net all-sky (SW down - SW up - LW up = inbalance)
gnet_clr = ds['gtoa_net_clr_c_mon'].values  # global mean net clear-sky

# But wait - the TOA upward fluxes are negative (upward positive convention varies)
# In CERES/EBAF: positive = upward (emitted SW reflected, emitted LW)
# All-sky net = SW↓ - SW↑ - LW↑ (the net TOA imbalance)
# CRE = allsky - clearsky of the SAME sign

# For our energy budget: we want the net effect of clouds on TOA fluxes
# CRE = allsky_net - clearsky_net
# But we need to be careful about sign conventions.

# Actually for CRE computation:
# SW CRE = clear_sky_sw_up - all_sky_sw_up (positive = clouds increase SW reflection)
# LW CRE = clear_sky_lw_up - all_sky_lw_up (positive = clouds decrease LW emission)  
# Actually simpler: CRE_net = net_all - net_clr

# Let me just compute directly from the net fluxes
lw_cre = glw_clr - glw_all  # LW CRE (positive = clouds trap LW)
sw_cre = gsw_clr - gsw_all  # SW CRE (positive = clouds reflect more SW)
net_cre = gnet_all - gnet_clr  # Net CRE

# Note: gnet_all IS the EEI (Earth Energy Imbalance) at TOA!
# This is exactly what CERES measures as the planet's energy imbalance

time_vals = pd.to_datetime(ds.time.values)
years = time_vals.year
months = time_vals.month

print(f"\nTime: {years[0]}-{months[0]:02d} to {years[-1]}-{months[-1]:02d} ({len(years)} months)")
print(f"\nGlobal mean TOA fluxes:")
print(f"  All-sky net (EEI): {gnet_all.mean():+.2f} W/m^2")  
print(f"  Clear-sky net:     {gnet_clr.mean():+.2f} W/m^2")
print(f"  CRE net:           {net_cre.mean():+.2f} W/m^2 (cooling={net_cre.mean():+.2f})")
print(f"  CRE lw:            {lw_cre.mean():+.2f} W/m^2 (warming)")
print(f"  CRE sw:            {sw_cre.mean():+.2f} W/m^2 (cooling)")

# Monthly -> Annual
df = pd.DataFrame({
    'year': years, 'month': months,
    'eei': gnet_all,  # Earth Energy Imbalance == net TOA all-sky
    'eei_clr': gnet_clr,
    'cre_sw': sw_cre,
    'cre_lw': lw_cre,
    'cre_net': net_cre,
})
df_ann = df.groupby('year').agg({
    'eei':'mean', 'eei_clr':'mean',
    'cre_sw':'mean', 'cre_lw':'mean', 'cre_net':'mean'
}).reset_index()

print(f"\nAnnual values:")
print(f"{'Year':>5}  {'EEI':>8}  {'CRE_sw':>8}  {'CRE_lw':>8}  {'CRE_net':>8}")
for _, r in df_ann.iterrows():
    print(f"{int(r.year):5d}  {r.eei:>+8.3f}  {r.cre_sw:>+8.2f}  {r.cre_lw:>+8.2f}  {r.cre_net:>+8.2f}")

print(f"\nAnnual statistics:")
print(f"  EEI: mean={df_ann['eei'].mean():+.3f}, std={df_ann['eei'].std():+.3f} W/m^2")
print(f"  CRE_net: mean={df_ann['cre_net'].mean():+.3f}, std={df_ann['cre_net'].std():+.3f} W/m^2")

# Save
df_ann.to_csv(WORKSPACE / 'cre_ceres_annual.csv', index=False, float_format='%.6f')
print(f"\nSaved: cre_ceres_annual.csv ({len(df_ann)} years)")
