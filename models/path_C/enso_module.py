"""
ENSO Coupling Module — Recharge Oscillator (Jin 1997)

Two-box model coupling SST (T) and thermocline depth (h).
Vertical entrainment of cold water modulates ML heat budget.
A real-ESM intercomparison benchmark.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

class ENSOCoupling:
    """Two-box mixed-layer ENSO model.

    State: T (SST anomaly), h (thermocline depth anomaly).
    Dynamics follow Jin (1997) recharge oscillator:
        dT/dt = -r*T - alpha*h + noise + wind_forcing
        dh/dt = r*T

    Usage:
        enso = ENSOCoupling()
        t_anom = enso.step(dt=1.0, wind_forcing=0.0)
        flux = enso.heat_flux(dt=1.0)  # ZJ entrained from thermocline
    """

    def __init__(self) -> None:
        self.r: float = 1.0 / 18.0          # Damping rate (months^-1)
        self.alpha: float = 0.5              # T-h coupling coefficient
        self.forcing_amp: float = 0.1        # Stochastic forcing amplitude
        self.entrainment_rate: float = 0.05  # ZJ per unit T anomaly
        self.thermocline_sensitivity: float = 0.3
        self.T: float = 0.0                  # SST anomaly
        self.h: float = 0.0                  # Thermocline depth anomaly
        self.nino34_data: pd.DataFrame | None = None
        self._load_nino34()

    def _load_nino34(self) -> None:
        """Try loading NOAA CPC Nino3.4 anomaly data; fallback to synthetic."""
        path = ('C:/Users/13918/.qclaw/workspace-math-science/'
                'projects/ocean-energy-model/data/ocean_transport/nino34_monthly.csv')
        try:
            self.nino34_data = pd.read_csv(path)
            print(f"ENSO: loaded Nino3.4 data ({len(self.nino34_data)} months)")
        except FileNotFoundError:
            print("ENSO: synthetic (no Nino3.4 file)")

    def step(self, dt: float = 1.0, wind_forcing: float = 0.0) -> float:
        """Advance one timestep. Returns T anomaly."""
        noise = np.random.normal(0, self.forcing_amp)
        dT = -self.r * self.T - self.alpha * self.h + noise + wind_forcing
        dh = self.r * self.T
        self.T += dT * dt
        self.h += dh * dt
        return self.T

    def heat_flux(self, dt: float = 1.0) -> float:
        """Vertical entrainment heat flux (ZJ) for reservoir coupling."""
        return self.entrainment_rate * self.T * dt

    def clear(self) -> None:
        """Reset state."""
        self.T = 0.0
        self.h = 0.0
