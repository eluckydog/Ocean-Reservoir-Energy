"""
Path B: Mixed Layer - Thermocline - Deep Ocean thermal model
dT_ml/dt = (F_net - q_pen - w_e*dT) / (rho*cp*h_ml)
"""
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from pathlib import Path
import sys

HERE = Path(__file__).parent.parent.parent
sys.path.append(str(HERE))
from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly

class MixedLayerModel:
    """Three-layer ocean thermal model
    
    Takes normalized forcings, converts to W/m^2 surface flux,
    integrates temperature evolution with Newtonian damping.
    """
    
    RHO = 1025.0       # kg/m^3
    CP = 3985.0        # J/kg/K
    RHO_CP = RHO * CP  # ~4.09e6 J/m^3/K
    
    DEFAULT_PARAMS = {
        'h_ml': 50.0,         # mixed layer depth (m)
        'h_th': 400.0,        # thermocline depth (m)
        'h_deep': 3000.0,     # deep ocean depth (m)
        'w_e': 3.0e-5,        # entrainment (m/s) ~10 m/yr
        'w_up': 4.0e-6,       # upwelling (m/s) ~1 m/yr
        'kappa_v': 1.0e-4,    # vertical diffusivity (m^2/s)
        'amp_solar': 0.2,     # solar 11yr surface amplitude (W/m^2)
        'amp_co2': 2.0,       # CO2 RF trend (W/m^2)
        'amp_volc': 2.0,      # volcanic peak RF (W/m^2)
        'q_pen_frac': 0.45,   # SW fraction penetrating ML
        'tau_restore': 2.0,   # Newtonian cooling (yr)
    }
    
    def __init__(self, params=None):
        self.p = {**self.DEFAULT_PARAMS, **(params or {})}
        self._loaded = False
        
    def load_forcing(self):
        """Load and normalize forcing data"""
        ssn = load_ssn_yearly()
        co2 = load_co2_yearly()
        volc = load_volcanic_aod_yearly()
        
        df = pd.merge(ssn, co2, on='year')
        df = pd.merge(df, volc, on='year', how='left')
        df['volc_rf'] = df['volc_rf'].fillna(0)
        df = df.sort_values('year').reset_index(drop=True)
        
        self.df = df
        self.years = df['year'].values
        self.N = len(self.years)
        
        # Normalized [-1, 1]
        def norm(x):
            mx = max(abs(x.min()), abs(x.max()))
            return x / mx if mx > 0 else x * 0
        
        self.S_n = norm(df['ssn_raw'].values.astype(float))
        self.C_n = norm(df['co2_rf'].values.astype(float))
        self.V_n = norm(df['volc_rf'].values.astype(float))
        
        # Surface heat flux in W/m^2
        self.F_net = (self.S_n * self.p['amp_solar'] +
                      self.C_n * self.p['amp_co2'] +
                      self.V_n * self.p['amp_volc'])
        
        self._loaded = True
        return self
    
    def ode(self, t, T):
        """RHS of three-layer ODE, T = [T_ml, T_th, T_deep] (C)"""
        T_ml, T_th, T_deep = T
        p = self.p
        rho_cp = self.RHO_CP
        
        # Interpolate surface flux
        idx = int(t)
        idx = max(0, min(idx, self.N - 2))
        frac = t - idx
        F = (1-frac)*self.F_net[idx] + frac*self.F_net[min(idx+1,self.N-1)]
        
        # Shortwave penetration (only positive/downward)
        q_pen = max(p['q_pen_frac'] * F, 0) if F > 0 else 0
        
        # Entrainment (mixing with thermocline)
        entr = p['w_e'] * (T_th - T_ml)
        
        # Vertical diffusion through thermocline
        dz = (p['h_ml'] + p['h_th']) * 0.5
        diff_ml = p['kappa_v'] * (T_th - T_ml) / dz / p['h_ml']
        diff_th = p['kappa_v'] * (T_ml - T_th) / dz / p['h_th']
        
        # Upwelling from deep
        upw_th = p['w_up'] * (T_deep - T_th) / p['h_th']
        upw_deep = p['w_up'] * (T_th - T_deep) / p['h_deep']
        
        # Newtonian restoring (longwave back to space)
        tau_s = p['tau_restore'] * 3.15576e7
        
        # --- Rates of change (°C/s) ---
        dT_ml = (F - q_pen) / (rho_cp * p['h_ml']) + entr / p['h_ml']
        dT_ml += diff_ml - T_ml / tau_s
        
        dT_th = q_pen / (rho_cp * p['h_th']) - entr / p['h_th']
        dT_th += diff_th + upw_th
        
        dT_deep = upw_deep
        
        return np.array([dT_ml, dT_th, dT_deep]) * 3.15576e7
    
    def integrate(self, T0=None):
        """Integrate three-layer model"""
        if not self._loaded:
            self.load_forcing()
        
        if T0 is None:
            T0 = np.zeros(3)
        
        t_end = float(self.N - 1)
        t_eval = np.linspace(0, t_end, self.N)
        
        sol = solve_ivp(self.ode, (0, t_end), T0, t_eval=t_eval,
                       method='RK45', rtol=1e-6, atol=1e-8)
        
        df = pd.DataFrame({
            'year': self.years,
            'T_ml': sol.y[0],
            'T_th': sol.y[1],
            'T_deep': sol.y[2],
        })
        
        # OHC proxy (ZJ): depth-weighted temperature * volume
        h_total = self.p['h_ml'] + self.p['h_th'] + self.p['h_deep']
        vol = 5.1e14 * h_total
        df['ohc_zj'] = (df['T_ml'] * self.p['h_ml'] +
                        df['T_th'] * self.p['h_th'] +
                        df['T_deep'] * self.p['h_deep']) * self.RHO_CP * 5.1e14 * 1e-21 / h_total
        return df
    
    def estimate_ohc_from_temp(self, T_anom):
        """Convert whole-column temp anomaly (C) to OHC (ZJ)"""
        vol = 5.1e14 * (self.p['h_ml'] + self.p['h_th'] + self.p['h_deep'])
        return T_anom * self.RHO_CP * vol * 1e-21

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    model = MixedLayerModel()
    model.load_forcing()
    df = model.integrate()
    
    print(f"T_ml range: {df['T_ml'].min():+.3f} to {df['T_ml'].max():+.3f} C")
    print(f"T_deep range: {df['T_deep'].min():+.4f} to {df['T_deep'].max():+.4f} C")
    print(f"OHC: {df['ohc_zj'].min():+.2f} to {df['ohc_zj'].max():+.2f} ZJ")
    
    ohc = load_ohc_yearly()
    merged = pd.merge(df, ohc, on='year')
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    ax = axes[0]
    ax.plot(merged['year'], merged['ohc_zj_x'], 'r-', lw=1, label='Model OHC')
    ax_t = ax.twinx()
    ax_t.plot(merged['year'], merged['ohc_zj_y'], 'b-', alpha=0.4, label='Observed')
    ax.legend(loc='upper left')
    ax_t.legend(loc='upper right')
    ax.set_title('Path B: Mixed Layer Model OHC vs Observed')
    
    ax = axes[1]
    ax.plot(merged['year'], merged['T_ml'], 'r-', lw=1, label='ML')
    ax.plot(merged['year'], merged['T_th'], 'g-', lw=1, alpha=0.7, label='Therm')
    ax.plot(merged['year'], merged['T_deep'], 'b-', lw=1, alpha=0.5, label='Deep')
    ax.axhline(0, color='gray', lw=0.5)
    ax.legend()
    ax.set_title('Layer Temperatures')
    ax.set_xlabel('Year')
    
    plt.tight_layout()
    fig.savefig(HERE / 'demo' / 'mixed_layer_model.png', dpi=100)
    print("Saved: mixed_layer_model.png")
