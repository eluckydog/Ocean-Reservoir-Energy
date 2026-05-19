"""
ODE dynamics integration: run energy reservoir model from 1959-2026
Shows energy flow between reservoirs with cloud+albedo feedback
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models.path_A.reservoir_extended import ReservoirModelExtended

print("=" * 60)
print("  ODE DYNAMICS: 4-Reservoir Energy Flow (1959-2026)")
print("=" * 60)

model = ReservoirModelExtended()
model.load_data()

# Integrate from 1959 with zero initial state
df_ode = model.integrate(E0=np.zeros(4))

# Match to real years
years_real = model.df['year'].values
df_ode['year'] = years_real[:len(df_ode)]

# First 5 and last 5 rows
print(f"\nTrajectory: {len(df_ode)} steps")
print(f"\n{'Year':>5} {'E_ml':>8} {'E_deep':>8} {'E_ice':>8} {'E_land':>8} {'E_total':>8}")
for _, r in df_ode.iterrows():
    if int(r['year']) % 10 == 0 or int(r['year']) == 2026:
        print(f"{int(r['year']):5d} {r['E_ml']:8.2f} {r['E_deep']:8.2f} {r['E_ice']:8.2f} {r['E_land']:8.2f} {r['E_total']:8.2f}")

print(f"\nFinal state (2026 midpoint):")
print(f"  0-700m:   {df_ode['E_ml'].iloc[-1]:.2f} ZJ (vs lin model ~65)")
print(f"  Deep:     {df_ode['E_deep'].iloc[-1]:.2f} ZJ")
print(f"  Ice:      {df_ode['E_ice'].iloc[-1]:.2f} ZJ")
print(f"  Land:     {df_ode['E_land'].iloc[-1]:.2f} ZJ")
print(f"  Total:    {df_ode['E_total'].iloc[-1]:.2f} ZJ")

# Energy flow analysis
print(f"\n--- Energy Flow Analysis ---")
dE_dt = np.diff(df_ode['E_total'].values)
mean_flow = np.mean(dE_dt)
print(f"Mean dE_total/dt: {mean_flow:.3f} ZJ/yr = {mean_flow/5.1e14/3.15576e7*1e21:.4f} W/m^2")
print(f"(Mainstream CERES EEI: 0.92 W/m^2, our lin model: 0.15 W/m^2 0-700m)")

# Final snapshot of feedback contribution at 2026
final_E = [df_ode['E_ml'].iloc[-1], df_ode['E_deep'].iloc[-1], 
           df_ode['E_ice'].iloc[-1], df_ode['E_land'].iloc[-1]]
T_ml = final_E[0] * 0.05  # ohc_to_T_ml
F_cloud = model.p['lambda_cloud'] * T_ml
F_albedo = model.p['lambda_albedo'] * T_ml
print(f"\nFeedback at end state:")
print(f"  T_ml estimate: {T_ml:.3f} C anomaly")
print(f"  Cloud feedback:   +{F_cloud:.3f} W/m^2")
print(f"  Albedo feedback:  +{F_albedo:.3f} W/m^2")
print(f"  Total feedback:   +{F_cloud+F_albedo:.3f} W/m^2")
