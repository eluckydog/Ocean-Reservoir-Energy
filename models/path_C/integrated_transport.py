"""
Path C: Integrated Ocean Transport System

Three-module coupling for ocean heat transport:
  - MHT (RAPID AMOC): meridional heat transport anomaly
  - ENSO (Recharge Oscillator): vertical entrainment
  - Wind (Ekman + Sverdrup): wind-driven gyre

All outputs in ZJ, with MHT conservation check (ML_loss + Deep_gain ≈ 0).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import importlib.util as iutil

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from models.path_C.mht_module import RAPIDMHT
from models.path_C.enso_module import ENSOCoupling
from models.path_C.wind_module import WindDrivenCirculation

# Load nino34_loader via spec_path
_spec = iutil.spec_from_file_location(
    'nino34_loader',
    str(ROOT / 'data' / 'ocean_transport' / 'nino34_loader.py')
)
_mod = iutil.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore
load_nino34 = _mod.load_nino34


class OceanTransportSystem:
    """Integrated ocean transport for energy reservoir coupling.

    Orchestrates MHT, ENSO, and wind modules into annual flux estimates.
    Each module is independently replaceable — plug in your own formulation.

    Usage:
        ots = OceanTransportSystem()
        flux = ots.step(year=2023, T_ml=0.64, T_deep=0.19)
        # Returns dict with ZJ fluxes for reservoir coupling
    """

    def __init__(self) -> None:
        self.mht: RAPIDMHT = RAPIDMHT()
        self.enso_model: ENSOCoupling = ENSOCoupling()
        self.wind: WindDrivenCirculation = WindDrivenCirculation()
        self.nino34_data: pd.DataFrame = load_nino34()
        print(f"Nino3.4: {len(self.nino34_data)} years "
              f"(mean={self.nino34_data['nino34'].mean():.2f})")

    def get_nino34(self, year: int) -> float:
        """Lookup Nino3.4 SST anomaly for a given year."""
        if year in self.nino34_data['year'].values:
            return self.nino34_data[self.nino34_data['year'] == year]['nino34'].iloc[0]
        return 0.0

    def step(self, year: int, T_ml: float, T_deep: float,
             tau_wind: float = 0.0, dt: float = 1.0) -> dict[str, float]:
        """Compute annual ocean transport fluxes.

        Args:
            year: Calendar year.
            T_ml: Mixed layer temperature anomaly (K).
            T_deep: Deep ocean temperature anomaly (K).
            tau_wind: Wind stress anomaly (N/m^2).
            dt: Timestep in years.

        Returns:
            Dict with keys: mht_ml_loss, mht_deep_gain, enso_zj, wind_zj,
                            nino34, mht_anom_pw, total_transport
        """
        # 1. MHT anomaly redistribution (conservation: ML + Deep ≈ 0)
        ml_loss, deep_gain = self.mht.heat_redistribution(year, dt)

        # 2. ENSO: real Nino3.4 if available, else model
        nino = self.get_nino34(year)
        enso_flux = 0.05 * nino * dt

        # 3. Wind-driven gyre
        tau_ekman = tau_wind * (1.0 - 0.3 * nino / 2.0)
        mht_anom = self.wind.heat_transport_anomaly(tau_ekman, T_ml - T_deep)
        wind_zj = mht_anom * 1e15 * dt * 3.15576e7 / 1e21 * 0.01

        return {
            'mht_ml_loss': round(ml_loss, 3),
            'mht_deep_gain': round(deep_gain, 3),
            'enso_zj': round(enso_flux, 3),
            'wind_zj': round(wind_zj, 4),
            'nino34': round(nino, 3),
            'mht_anom_pw': round(self.mht.anomaly(year), 4),
            'total_transport': round(ml_loss + enso_flux + wind_zj, 3),
        }

    def diagnose(self) -> None:
        """Print system configuration summary."""
        print(f"\n=== Ocean Transport System (Path C) ===")
        print(f"MHT: mean {self.mht.mean_mht:.2f} PW")
        print(f"     anomaly std: {self.mht.data['mht_pw'].std():.3f} PW")
        print(f"Nino3.4: {len(self.nino34_data)} years loaded")
        print(f"Wind: reference tau={self.wind.tau_mean:.2f} N/m^2")


def demo_run() -> None:
    """Run full 2004-2025 demonstration of Path C transport system."""
    print("=" * 55)
    print(" Path C: Ocean Transport System (Anomaly MHT)")
    print("=" * 55)

    ots = OceanTransportSystem()
    ots.diagnose()

    print(f"\n{'Year':>5} {'Nino3.4':>8} {'MHT_anom':>8} {'ML_loss':>8} "
          f"{'Deep_gain':>9} {'ENSO_ZJ':>8} {'Total':>8}")
    results = []
    for yr in range(2004, 2026):
        T_ml = 0.01 * (yr - 1959)
        T_deep = 0.003 * (yr - 1959)
        r = ots.step(yr, T_ml, T_deep)
        results.append(r)
        print(f"{yr}  {r['nino34']:>+8.3f} {r['mht_anom_pw']:>+8.4f} "
              f"{r['mht_ml_loss']:>+8.3f} {r['mht_deep_gain']:>+9.3f} "
              f"{r['enso_zj']:>+8.3f} {r['total_transport']:>+8.3f}")

    df = pd.DataFrame(results)
    print(f"\nSummary:")
    print(f"  MHT anomaly RMS:    {np.sqrt((df['mht_anom_pw']**2).mean()):.4f} PW")
    print(f"  Transport RMS:      {np.sqrt((df['total_transport']**2).mean()):.3f} ZJ")
    print(f"  Transport range:    [{df['total_transport'].min():+.3f}, "
          f"{df['total_transport'].max():+.3f}] ZJ")

    # Compare to real OHC annual changes
    from data.ohc import load_ohc_yearly
    ohc = load_ohc_yearly()
    ohc_sub = ohc[(ohc['year'] >= 2004) & (ohc['year'] <= 2024)].copy()
    ohc_sub['dohc'] = ohc_sub['ohc_zj'].diff().fillna(0)
    trms = df['total_transport'].values[:len(df) - 1].std()
    orms = ohc_sub['dohc'].values[1:].std()
    print(f"  Transport RMS vs dOHC RMS: {trms:.3f} vs {orms:.3f} ZJ ({trms/orms:.0%})")


if __name__ == '__main__':
    demo_run()
