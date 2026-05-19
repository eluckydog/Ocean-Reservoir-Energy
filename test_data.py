"""Quick test of all data loaders"""
import sys
sys.path.insert(0, r'C:\Users\13918\.qclaw\workspace-math-science\projects\ocean-energy-model')

from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly

# Test OHC
ohc = load_ohc_yearly()
print(f"OHC: {ohc['year'].min()}-{ohc['year'].max()}, {len(ohc)} rows, {ohc['ohc_zj'].min():.0f}-{ohc['ohc_zj'].max():.0f} ZJ")

# Test SSN
ssn = load_ssn_yearly()
print(f"SSN: {ssn['year'].min()}-{ssn['year'].max()}, {len(ssn)} rows")

# Test CO2
co2 = load_co2_yearly()
print(f"CO2: {co2['year'].min()}-{co2['year'].max()}, RF={co2['co2_rf'].min():.2f}-{co2['co2_rf'].max():.2f}")

# Test Volcanic
volc = load_volcanic_aod_yearly(1955, 2020)
major = volc[volc['aod_global'] > 0.008]
print(f"Volcanic: {len(major)} major events")
for _, r in major.iterrows():
    print(f"  {int(r['year'])}: RF={r['volc_rf']:.1f}")

print("\nAll data loaders OK")
