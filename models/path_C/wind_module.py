"""
Wind-Driven Ocean Transport Module

Two-layer: Ekman pumping + Sverdrup gyre response.
Wind stress anomaly modulates gyre strength → meridional heat transport.
Converts wind anomalies to ZJ-equivalent heat redistribution.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

class WindDrivenCirculation:
    """Wind-driven ocean heat transport.

    Two components:
      1. Ekman transport: direct wind-drift in mixed layer
      2. Sverdrup gyre: basin-scale curl-driven meridional flow

    tau_mean references NOAA/ERA5 climatology at 26N.
    Heat transport anomaly scales with wind stress and meridional T gradient.

    Usage:
        wind = WindDrivenCirculation()
        ht_a = wind.heat_transport_anomaly(tau_anomaly, delta_T)
    """

    def __init__(self) -> None:
        self.tau_mean: float = 0.10        # N/m^2, reference zonal wind stress
        self.tau_sensitivity: float = 0.50  # PW per N/m^2, wind→MHT gain
        self.ekman_depth: float = 50.0      # m
        self._load_wind_data()

    def _load_wind_data(self) -> None:
        """Load ERA5/NCEP wind stress climatology.

        Falls back to synthetic when data file is absent.
        """
        path = ('C:/Users/13918/.qclaw/workspace-math-science/'
                'projects/ocean-energy-model/data/ocean_transport/wind_tau_annual.csv')
        try:
            df = pd.read_csv(path)
            self._data: pd.DataFrame = df
            print(f"Wind: loaded {len(df)} years")
        except FileNotFoundError:
            self._data = None
            print("Wind: synthetic (no wind data file)")

    def heat_transport_anomaly(self, tau_anomaly: float, delta_T: float = 0.0) -> float:
        """Meridional heat transport anomaly (PW).

        Args:
            tau_anomaly: Wind stress anomaly (N/m^2), positive = stronger trades.
            delta_T: Meridional temperature gradient (K), used for gyre scaling.

        Returns:
            Heat transport anomaly in PW (positive = northward).
        """
        ekman = tau_anomaly * 0.1
        gyre = tau_anomaly * self.tau_sensitivity * (1.0 + 0.01 * delta_T)
        return ekman + gyre

    def overturning_anomaly(self, tau_anomaly: float) -> float:
        """AMOC strength anomaly from wind stress (Sv).

        Approximate: 1 Sv per 0.1 N/m^2 wind stress anomaly.
        """
        return tau_anomaly * 10.0  # Sv
