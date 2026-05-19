"""Test Path A and Path B models"""
import sys
sys.path.insert(0, '.')

print("=" * 50)
print("Path A: Multi-Reservoir Model")
print("=" * 50)
from models.path_A.reservoir import MultiReservoirModel
model = MultiReservoirModel(params={'tau_ml': 5.75, 'tau_deep': 30.0})
model.load_data()
result = model.fit_linear()
print(f"Linear R2 = {result['r2']:.4f}")
print(f"  beta_solar={result['beta_solar']:.4f}")
print(f"  beta_co2={result['beta_co2']:.4f}")
print(f"  beta_volc={result['beta_volc']:.4f}")
df = model.integrate(E0=[0, 0, 0, 0])
print(f"ODE E_total: {df['E_total'].min():.3f} to {df['E_total'].max():.3f}")
print("Path A: OK")

print()
print("=" * 50)
print("Path B: Mixed Layer Model")
print("=" * 50)
from models.path_B.mixed_layer import MixedLayerModel
ml = MixedLayerModel()
ml.load_forcing()
df = ml.integrate()
print(f"T_ml: {df['T_ml'].min():+.3f} to {df['T_ml'].max():+.3f} C")
print(f"T_th: {df['T_th'].min():+.3f} to {df['T_th'].max():+.3f} C")
print(f"OHC: {df['ohc_zj'].min():+.1f} to {df['ohc_zj'].max():+.1f} ZJ")
print("Path B: OK")

print()
print("*** BOTH PATHS WORKING ***")
