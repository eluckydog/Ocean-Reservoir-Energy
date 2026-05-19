"""
Search and download cloud data for the energy reservoir model
"""
try:
    import urllib.request
    import numpy as np
    import json
    from pathlib import Path
    
    WORKSPACE = Path(r'C:\Users\13918\.qclaw\workspace-math-science')
    
    # ========== Approach 1: Try CERES EBAF via OPeNDAP ==========
    print("=== Approach 1: Direct CERES EBAF URLs ===")
    
    # Try several known paths for CERES data
    test_urls = [
        # Monthly EBAF NC files
        "https://asdc.larc.nasa.gov/data/CERES/EBAF/EBAF_Layer3_Monthly/Ed4.2/",
        # Try a simpler global means product
        "https://ceres-tool.larc.nasa.gov/ordertool/product/ebaf4-2-lite",
    ]
    
    for u in test_urls:
        try:
            req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
            r = urllib.request.urlopen(req, timeout=5)
            print(f"  OK: {u[:60]}... ({r.status})")
            print(f"  First 200 chars: {r.read(200).decode('utf-8', errors='replace')[:200]}")
        except Exception as e:
            detail = str(e)[:100]
            print(f"  FAIL: {u[:60]}... -> {detail}")
    
    # ========== Approach 2: Try ERA5 monthly means via CDS ==========
    print("\n=== Approach 2: Alternative data sources ===")
    
    alt_urls = [
        "https://github.com/ecmwf/cdsapi/raw/master/README.md",
        "https://psl.noaa.gov/data/gridded/tables/cloud.html",
        "https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc:C00934",
    ]
    
    for u in alt_urls:
        try:
            req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
            r = urllib.request.urlopen(req, timeout=5)
            print(f"  OK: {u[:60]}... ({r.status})")
        except Exception as e:
            detail = str(e)[:80]
            print(f"  FAIL: {u[:60]}... -> {detail}")
    
    # ========== Approach 3: Try to construct CRE from known relationships ==========
    print("\n=== Approach 3: Known CERES climatology ===")
    print("""
    From CERES EBAF Ed4.2:
    - Global mean CRE_net ≈ -21.0 W/m² (net cooling by clouds)
    - CRE_sw ≈ -47 W/m² (shortwave shading)
    - CRE_lw ≈ +26 W/m² (longwave greenhouse)
    - Interannual variability: ±0.5-1.0 W/m²
    - ENSO modulation: El Niño -> more high clouds -> weaker net CRE
    """)
    
    # ========== Approach 4: Build synthetic CRE from SSN + ENSO ==========
    print("=== Approach 4: Proxy-based CRE reconstruction ===")
    print("""
    Best available option without direct CERES download:
    CRE(t) ≈ -21 + α·SSN_norm(t) + β·Nino34(t) + ε(t)
    
    This leverages what we already have: SSN (solar modulation of cloud)
    and ENSO (known cloud feedback pathway).
    
    Would need to calibrate α, β from literature:
    - α ≈ 0.15-0.3 (Svensmark-type: higher SSN -> fewer low clouds)
    - β ≈ 0.5-1.0 (ENSO: El Niño -> more high cloud -> less net cooling)
    """)
    
except Exception as e:
    print(f"Setup error: {e}")
