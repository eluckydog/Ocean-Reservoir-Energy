"""Ocean Energy Model — Path C: Ocean Transport

Three independent, swappable modules:

- mht_module: RAPID AMOC MHT anomaly (conservation-guaranteed)
- enso_module: Recharge Oscillator ENSO coupling
- wind_module: Ekman + Sverdrup wind-driven circulation
- integrated_transport: Combined system entry point

Usage:
    from models.path_C import OceanTransportSystem
    ots = OceanTransportSystem()
    flux = ots.step(2023, 0.64, 0.19)
"""
from models.path_C.integrated_transport import OceanTransportSystem

__all__ = ['OceanTransportSystem']
