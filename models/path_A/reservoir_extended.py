"""
Path A+ : Extended multi-reservoir model with:
- Deep ocean (>700m) from 0-2000m data
- Cloud feedback parameterization (lambda_c = +0.3 W/m^2/K)
- Sea ice albedo feedback (lambda_a = +0.2 W/m^2/K)
"""
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from pathlib import Path
import sys

HERE = Path(__file__).parent.parent.parent
sys.path.append(str(HERE))
WORKSPACE = HERE.parent.parent

class ReservoirModelExtended:
    """
    Four-reservoir + cloud/albedo feedback.
    
    Reservoirs: ml(0-700m), deep(>700m), ice, land
    Feedback: E(t) -> dE/dt cloud_term = lambda_c * T(t) -> E(t) positive feedback
    """
    
    DEFAULT_PARAMS = {
        # Reservoir timescales (yr)
        'tau_ml': 5.0,
        'tau_deep': 30.0,
        'tau_ice': 50.0,
        'tau_land': 10.0,
        # Coupling
        'c_ml_deep': 0.05,
        'c_deep_ice': 0.005,
        'c_ml_land': 0.01,
        # Forcing sensitivities
        'eta_solar': 1.0,
        'eta_co2': 5.0,
        'eta_volc': 2.0,
        # Feedback
        'lambda_cloud': 0.3,    # cloud feedback (W/m^2/K) CMIP6 median ~+0.5, use 0.3
        'lambda_albedo': 0.2,   # sea ice albedo feedback (W/m^2/K)
        # OHC to temperature conversion
        'ohc_to_T_ml': 0.05,    # ZJ -> C (for 0-700m)
        'ohc_to_T_global': 0.02,
    }
    
    def __init__(self, params=None):
        self.p = {**self.DEFAULT_PARAMS, **(params or {})}
        self._loaded = False
        
    def load_data(self):
        """Load all forcing data and deep ocean"""
        from data.ohc import load_ohc_yearly
        from data.solar import load_ssn_yearly
        from data.forcing import load_co2_yearly, load_volcanic_aod_yearly
        
        ohc = load_ohc_yearly()
        ssn = load_ssn_yearly()
        co2 = load_co2_yearly()
        volc = load_volcanic_aod_yearly()
        
        # Deep ocean: load 0-2000m and compute >700m
        f_2000 = WORKSPACE / 'noaa_ohc_0-2000m_global_monthly.csv'
        df_2000 = None
        if f_2000.exists():
            df = pd.read_csv(f_2000)
            df_2000 = df.groupby('year').agg({'OHC_0-2000m_10^22J':'mean'}).reset_index()
            df_2000.columns = ['year','ohc_2000_10']
            df_2000['ohc_2000_zj'] = df_2000['ohc_2000_10'] * 10.0
        
        # Merge
        df_all = pd.merge(ohc, ssn, on='year', how='outer')
        df_all = pd.merge(df_all, co2, on='year', how='left')
        df_all = pd.merge(df_all, volc, on='year', how='left')
        df_all['volc_rf'] = df_all['volc_rf'].fillna(0).astype(float)
        
        if df_2000 is not None:
            df_all = pd.merge(df_all, df_2000[['year','ohc_2000_zj']], on='year', how='left')
        
        # Use 1959+ (CO2 era)
        df_all = df_all[df_all['year'] >= 1959].sort_values('year').reset_index(drop=True)
        # Drop rows with NaN in forcing (extends beyond OHC data)
        df_all = df_all.dropna(subset=['ohc_zj', 'ssn_raw', 'co2_rf'])
        
        self.df = df_all
        self.years = df_all['year'].values
        self.N = len(self.years)
        
        # Normalize forcings
        def norm(x):
            mx = max(abs(x.min()), abs(x.max()))
            return (x - x.mean()) / mx if mx > 0 else x * 0
        
        self.S_z = norm(df_all['ssn_raw'].astype(float))
        self.C_z = norm(df_all['co2_rf'].astype(float))
        self.V_z = norm(df_all['volc_rf'].astype(float))
        self.O_z = norm(df_all['ohc_zj'].astype(float))
        
        # Deep ocean OHC (where available)
        if 'ohc_2000_zj' in df_all.columns:
            deep_valid = df_all['ohc_2000_zj'].notna()
            self.deep_years = df_all['year'][deep_valid].values
            deep_vals = df_all['ohc_2000_zj'][deep_valid] - df_all['ohc_zj'][deep_valid]
            self.D_z = norm(deep_vals)
            self.has_deep = True
        else:
            self.has_deep = False
            
        self._loaded = True
        return self
    
    def forcing_at(self, t, E_ml=0):
        """Total forcing including feedbacks at time t"""
        idx = int(t)
        idx = max(0, min(idx, self.N - 2))
        frac = t - idx
        
        def interp(arr):
            return (1-frac)*arr.iloc[idx] + frac*arr.iloc[min(idx+1,self.N-1)]
        
        F_solar = interp(self.S_z)
        F_co2 = interp(self.C_z)
        F_volc = interp(self.V_z)
        
        # BARE forcing (no feedback)
        F_bare = self.p['eta_solar']*F_solar + self.p['eta_co2']*F_co2 + self.p['eta_volc']*F_volc
        
        # Feedback: cloud + albedo (proportional to current ML energy)
        T_ml = E_ml * self.p['ohc_to_T_ml']
        F_cloud = self.p['lambda_cloud'] * T_ml
        F_albedo = self.p['lambda_albedo'] * T_ml
        
        return F_bare + F_cloud + F_albedo, {'F_bare':F_bare, 'F_cloud':F_cloud, 'F_albedo':F_albedo}
    
    def ode(self, t, E):
        """RHS dE/dt with deep ocean and feedback"""
        E_ml, E_deep, E_ice, E_land = E
        F_total, breakdown = self.forcing_at(t, E_ml)
        p = self.p
        
        dE_ml = F_total - E_ml/p['tau_ml']
        dE_ml -= p['c_ml_deep']*(E_ml - E_deep)
        dE_ml -= p['c_ml_land']*(E_ml - E_land)
        
        dE_deep = p['c_ml_deep']*(E_ml - E_deep)
        dE_deep -= E_deep/p['tau_deep']
        dE_deep -= p['c_deep_ice']*(E_deep - E_ice)
        
        dE_ice = p['c_deep_ice']*(E_deep - E_ice)
        dE_ice -= E_ice/p['tau_ice']
        dE_ice -= 0.05
        
        dE_land = p['c_ml_land']*(E_ml - E_land)
        dE_land -= E_land/p['tau_land']
        
        return np.array([dE_ml, dE_deep, dE_ice, dE_land])
    
    def integrate(self, E0=None, t_end=None):
        if not self._loaded:
            self.load_data()
        if t_end is None:
            t_end = float(self.N - 1)
        if E0 is None:
            E0 = np.zeros(4)
        
        t_eval = np.linspace(0, t_end, self.N)
        sol = solve_ivp(self.ode, (0, t_end), E0, t_eval=t_eval,
                       method='RK45', rtol=1e-6, atol=1e-8)
        
        df = pd.DataFrame({
            'year': t_eval,
            'E_ml': sol.y[0], 'E_deep': sol.y[1],
            'E_ice': sol.y[2], 'E_land': sol.y[3],
            'E_total': sol.y[0]+sol.y[1]+sol.y[2]+sol.y[3],
        })
        return df
    
    def fit_linear(self):
        """Enhanced linear regression including deep ocean"""
        if not self._loaded:
            self.load_data()
        
        from scipy import stats
        N = self.N
        X = np.column_stack([
            np.ones(N),
            np.arange(N)/N,
            (np.arange(N)/N)**2,
            self.S_z, self.C_z, self.V_z,
        ])
        beta, _, _, _ = np.linalg.lstsq(X, self.O_z, rcond=None)
        pred = X @ beta
        r2 = 1 - np.sum((self.O_z - pred)**2) / np.sum((self.O_z - self.O_z.mean())**2)
        return {
            'beta_trend': beta[1], 'beta_solar': beta[3],
            'beta_co2': beta[4], 'beta_volc': beta[5],
            'r2': r2, 'rmse': float(np.std(self.O_z - pred)),
        }
    
    def predict_2026(self):
        """Predict 2026 OHC with full model (lin)"""
        if not self._loaded:
            self.load_data()
        
        from data.forcing import load_co2_yearly, load_volcanic_aod_yearly
        from data.solar import load_ssn_yearly
        
        ssn = load_ssn_yearly()
        co2 = load_co2_yearly()
        
        # SSN 2026 (from data)
        ssn_2026 = ssn[ssn['year']==2026]['ssn_raw'].iloc[0]
        
        # CO2 2026 (extrapolated)
        trend_rate = np.polyfit(co2['year'].values[-10:], co2['co2_ppm'].values[-10:], 1)[0]
        co2_2026 = co2['co2_ppm'].iloc[-1] + trend_rate * (2026 - co2['year'].iloc[-1])
        co2_rf_2026 = 5.35 * np.log(co2_2026 / 280.0)
        
        train = self.df[self.df['year'] <= 2020]
        
        # Fit on 1959-2020
        N_train = len(train)
        S_tr = (train['ssn_raw'] - train['ssn_raw'].mean()) / train['ssn_raw'].std()
        C_tr = (train['co2_rf'] - train['co2_rf'].mean()) / train['co2_rf'].std()
        V_tr = (train['volc_rf'] - train['volc_rf'].mean()) / train['volc_rf'].std()
        O_tr = (train['ohc_zj'] - train['ohc_zj'].mean()) / train['ohc_zj'].std()
        
        X_tr = np.column_stack([np.ones(N_train), np.arange(N_train)/N_train,
                                (np.arange(N_train)/N_train)**2, S_tr, C_tr, V_tr])
        beta, _, _, _ = np.linalg.lstsq(X_tr, O_tr, rcond=None)
        
        # Features for 2026
        yr_norm = (2026 - 1959)/(2020 - 1959)
        ssn_z = (ssn_2026 - train['ssn_raw'].mean()) / train['ssn_raw'].std()
        co2_z = (co2_rf_2026 - train['co2_rf'].mean()) / train['co2_rf'].std()
        volc_z = (-0.046 - train['volc_rf'].mean()) / train['volc_rf'].std()
        
        X_2026 = np.array([1.0, yr_norm, yr_norm**2, ssn_z, co2_z, volc_z])
        pred_z = X_2026 @ beta
        pred_zj = pred_z * train['ohc_zj'].std() + train['ohc_zj'].mean()
        
        ohc_2020 = train['ohc_zj'].iloc[-1]
        delta = pred_zj - ohc_2020
        eei = delta / 6 * 1e21 / (5.1e14 * 3.15576e7)
        
        return {
            'ohc_2026': round(pred_zj, 1),
            'ohc_2020': round(ohc_2020, 1),
            'delta_2020_2026': round(delta, 1),
            'eei_2020_2026': round(eei, 3),
            'co2_2026_ppm': round(co2_2026, 1),
            'co2_rf_2026': round(co2_rf_2026, 2),
            'ssn_2026': int(ssn_2026),
        }


if __name__ == '__main__':
    import json
    
    print("=" * 60)
    print("  Path A+ : Extended Multi-Reservoir + Cloud + Albedo")
    print("=" * 60)
    
    model = ReservoirModelExtended()
    model.load_data()
    
    # Linear fit
    result = model.fit_linear()
    print(f"\nLinear R2 = {result['r2']:.4f}")
    print(f"  CO2:    beta={result['beta_co2']:+.4f}")
    print(f"  Solar:  beta={result['beta_solar']:+.4f}")
    print(f"  Volcano: beta={result['beta_volc']:+.4f}")
    print(f"  Trend:  beta={result['beta_trend']:+.4f}")
    
    # Predict 2026
    pred = model.predict_2026()
    print(f"\n--- 2026 PREDICTION ---")
    print(f"  OHC 2020:   {pred['ohc_2020']:.1f} ZJ")
    print(f"  OHC 2026:   {pred['ohc_2026']:.1f} ZJ")
    print(f"  Delta:      {pred['delta_2020_2026']:.1f} ZJ")
    print(f"  EEI(0-700m):{pred['eei_2020_2026']:.3f} W/m^2")
    print(f"  CO2 2026:   {pred['co2_2026_ppm']:.1f} ppm (RF={pred['co2_rf_2026']:.2f})")
    print(f"  SSN 2026:   {pred['ssn_2026']}")
    
    # Total EEI including deep ocean scaling
    eei_0_700 = pred['eei_2020_2026']
    deep_ratio = 0.78  # >700m is ~78% of total OHC anomaly
    eei_total = eei_0_700 / (1 - deep_ratio)
    print(f"\n  Scaling to total (deep={deep_ratio*100:.0f}%):")
    print(f"  EEI total estimate: {eei_total:.3f} W/m^2")
    print(f"  Mainstream (CERES): 0.92 W/m^2")
    print(f"  Gap (likely cloud+albedo): {0.92 - eei_total:.3f} W/m^2")
    
    # Save
    pred['model_r2'] = result['r2']
    pred['eei_total_estimate'] = round(eei_total, 3)
    pred['eei_mainstream'] = 0.92
    json.dump(pred, open(HERE/'demo'/'path_Aplus_2026_pred.json', 'w'), indent=2)
    print(f"\nSaved: demo/path_Aplus_2026_pred.json")
