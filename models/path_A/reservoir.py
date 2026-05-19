"""
┌──────────────────────────────────────────────────┐
│ Path A: 多库能量收支微分方程模型                   │
│ dE_i/dt = ΣF_j→i(t) - E_i/τ_i + ΣC_ik(E_k-E_i)  │
└──────────────────────────────────────────────────┘
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.integrate import solve_ivp
import sys
HERE = Path(__file__).parent.parent.parent
ROOT = HERE / '..' / '..'
sys.path.append(str(HERE))
from data.ohc import load_ohc_yearly
from data.solar import load_ssn_yearly
from data.forcing import load_co2_yearly, load_volcanic_aod_yearly

class MultiReservoirModel:
    """Coupled multi-reservoir energy balance model
    
    Reservoirs: mixed_layer (0-700m), deep_ocean (>700m), ice_latent, land
    Coupling: sequential cascade + lateral exchange
    """
    
    DEFAULT_PARAMS = {
        'tau_ml': 5.75,      # mixed layer relaxation (yr)
        'tau_deep': 30.0,    # deep ocean relaxation (yr)
        'tau_ice': 50.0,     # ice melt timescale (yr)
        'tau_land': 10.0,    # land heat storage (yr)
        'c_ml_deep': 0.02,   # mixed layer → deep coupling
        'c_deep_ice': 0.005, # deep → ice melt coupling
        'c_ml_land': 0.01,   # mixed layer → land coupling
        'ohc_to_temp': 0.15, # OHC (ZJ) → SST (°C) conversion
        'eta_solar': 1.0,    # solar forcing sensitivity
        'eta_co2': 5.0,      # CO2 forcing sensitivity
        'eta_volc': 2.0,     # volcanic forcing sensitivity
    }
    
    def __init__(self, params: dict = None):
        self.p = {**self.DEFAULT_PARAMS, **(params or {})}
        self._data_loaded = False
        
    def load_data(self):
        """Load all forcing data, merge into a single DataFrame"""
        ohc = load_ohc_yearly()
        ssn = load_ssn_yearly()
        co2 = load_co2_yearly()
        volc = load_volcanic_aod_yearly()
        
        # Merge
        df = pd.merge(ohc, ssn, on='year', how='inner')
        df = pd.merge(df, co2, on='year', how='inner')
        df = pd.merge(df, volc, on='year', how='inner')
        df = df.sort_values('year').reset_index(drop=True)
        
        self.df = df
        self.years = df['year'].values
        self.N = len(self.years)
        self._data_loaded = True
        
        # Normalized forcings
        self.S_z = (df['ssn_raw'] - df['ssn_raw'].mean()) / df['ssn_raw'].std()
        self.C_z = (df['co2_rf'] - df['co2_rf'].mean()) / df['co2_rf'].std()
        self.V_z = (df['volc_rf'] - df['volc_rf'].mean()) / df['volc_rf'].std()
        self.O_z = (df['ohc_zj'] - df['ohc_zj'].mean()) / df['ohc_zj'].std()
        
        return self
    
    def forcing_at(self, t: float) -> np.ndarray:
        """Interpolated total forcing vector at time t (years since start)
        
        Returns [F_solar, F_co2, F_volc] in normalized units
        """
        idx = int(t)
        idx = max(0, min(idx, self.N - 2))
        frac = t - idx
        s = (1 - frac) * self.S_z.iloc[idx] + frac * self.S_z.iloc[min(idx+1, self.N-1)]
        c = (1 - frac) * self.C_z.iloc[idx] + frac * self.C_z.iloc[min(idx+1, self.N-1)]
        v = (1 - frac) * self.V_z.iloc[idx] + frac * self.V_z.iloc[min(idx+1, self.N-1)]
        return np.array([s, c, v])
    
    def ode(self, t: float, E: np.ndarray) -> np.ndarray:
        """RHS of the multi-reservoir ODE: dE/dt = ...
        
        E = [E_ml, E_deep, E_ice, E_land]
        F = [F_solar, F_co2, F_volc]
        """
        F = self.forcing_at(t)
        E_ml, E_deep, E_ice, E_land = E
        
        # External forcing (only into mixed layer directly)
        F_total = (self.p['eta_solar'] * F[0] + 
                   self.p['eta_co2'] * F[1] + 
                   self.p['eta_volc'] * F[2])
        
        # Mixed layer: receives external forcing, relaxes on τ_ml
        dE_ml = F_total - E_ml / self.p['tau_ml']
        dE_ml -= self.p['c_ml_deep'] * (E_ml - E_deep)
        dE_ml -= self.p['c_ml_land'] * (E_ml - E_land)
        
        # Deep ocean: receives from mixed layer, relaxes on τ_deep
        dE_deep = self.p['c_ml_deep'] * (E_ml - E_deep)
        dE_deep -= E_deep / self.p['tau_deep']
        dE_deep -= self.p['c_deep_ice'] * (E_deep - E_ice)
        
        # Ice melt: receives from deep ocean, phase change energy sink
        dE_ice = self.p['c_deep_ice'] * (E_deep - E_ice)
        dE_ice -= E_ice / self.p['tau_ice']
        # Ice melt is a net sink (latent heat removed from sensible reservoir)
        dE_ice -= 0.05  # constant sink term (5% of EEI)
        
        # Land: receives from mixed layer
        dE_land = self.p['c_ml_land'] * (E_ml - E_land)
        dE_land -= E_land / self.p['tau_land']
        
        return np.array([dE_ml, dE_deep, dE_ice, dE_land])
    
    def integrate(self, E0: np.ndarray = None, t_end: float = None) -> pd.DataFrame:
        """Integrate the ODE from t=0 to t_end"""
        if not self._data_loaded:
            self.load_data()
        
        if t_end is None:
            t_end = float(self.N - 1)
        if E0 is None:
            E0 = np.zeros(4)
        
        t_span = (0.0, t_end)
        t_eval = np.linspace(0, t_end, max(int(t_end)+1, self.N))
        
        sol = solve_ivp(self.ode, t_span, E0, t_eval=t_eval, 
                       method='RK45', rtol=1e-6, atol=1e-8)
        
        df = pd.DataFrame({
            'year': t_eval,
            'E_ml': sol.y[0],
            'E_deep': sol.y[1],
            'E_ice': sol.y[2],
            'E_land': sol.y[3],
            'E_total': sol.y[0] + sol.y[1] + sol.y[2] + sol.y[3],
        })
        return df
    
    def fit_linear(self) -> dict:
        """Quick linear regression for comparison with ODE"""
        if not self._data_loaded:
            self.load_data()
        
        from scipy import stats
        X = np.column_stack([
            np.ones(self.N),
            np.arange(self.N) / self.N,
            (np.arange(self.N)/self.N)**2 - 0.5,
            self.S_z, self.C_z, self.V_z,
        ])
        beta, _, _, _ = np.linalg.lstsq(X, self.O_z, rcond=None)
        pred = X @ beta
        r2 = 1 - np.sum((self.O_z - pred)**2) / np.sum((self.O_z - self.O_z.mean())**2)
        return {
            'beta_trend': float(beta[1]),
            'beta_solar': float(beta[3]),
            'beta_co2': float(beta[4]),
            'beta_volc': float(beta[5]),
            'r2': float(r2),
            'rmse': float(np.std(self.O_z - pred)),
        }

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    model = MultiReservoirModel()
    model.load_data()
    
    # Linear fit
    result = model.fit_linear()
    print(f"Linear model R² = {result['r2']:.4f}")
    print(f"  β_solar={result['beta_solar']:.4f}, β_co2={result['beta_co2']:.4f}, β_volc={result['beta_volc']:.4f}")
    
    # ODE integration
    df = model.integrate(E0=[0, 0, 0, 0])
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    ax = axes[0]
    ax.plot(model.df['year'], model.O_z, 'b-', alpha=0.3, label='Observed OHC')
    ax.plot(model.df['year'], df['E_total'].values[:model.N], 'k-', lw=1, label='ODE total')
    ax.set_ylabel('Energy (norm)')
    ax.legend()
    ax.set_title('Multi-Reservoir ODE Model')
    
    ax = axes[1]
    for col, label, color in [('E_ml', 'Mixed Layer', 'r'), 
                               ('E_deep', 'Deep', 'b'),
                               ('E_ice', 'Ice', 'c')]:
        ax.plot(df['year'], df[col], color=color, lw=1, label=label)
    ax.set_ylabel('Energy (norm)')
    ax.set_xlabel('Year')
    ax.legend()
    ax.set_title('Reservoir Decomposition')
    
    plt.tight_layout()
    plt.savefig(HERE / 'demo' / 'multi_reservoir_ode.png', dpi=100)
    print("Saved: multi_reservoir_ode.png")
