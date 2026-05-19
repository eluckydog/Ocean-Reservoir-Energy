# Ocean Energy Model — 项目总结

> 从第一性原理出发的地球能量收支统计-动力学模型
> 创建: 2026-05-19 | 最后更新: 07:36

---

## 核心结论

### 1. OHC 0-700m 可被 3 个通道解释 R²=0.96

```
CO₂ 强迫      → 主导趋势 (β=+2.71)
太阳 (SSN)    → 11yr 周期调制 (β=-0.003, 信号存在但微弱)
火山 (AOD)    → 大喷发后脉冲冷却 (Pinatubo: -1.57σ)
```

### 2. CERES 真实数据已接入

2000-2026年 CERES EBAF Ed4.2.1 TOA 全球平均 CRE，来源：NASA OPeNDAP

```
EEI 2000s:  +0.53 W/m²
EEI 2020s:  +1.42 W/m²  ← 翻倍了
CRE_net:    -17.87 ± 0.55 W/m²  (云冷却在缓慢减弱)
```

### 3. 云反馈 → 年代际趋势，非年际相关

真实 CERES CRE 加入模型后 R² 仅 +0.08% 增益 →  云的冷却效应在海洋慢响应下被平滑掉了。

**物理链条：CO₂↑ → 云冷却效率↓ → EEI↑ → OHC↑**

### 4. 2026 预测

| 变量 | 值 | 来源 |
|:----|:--:|:----:|
| OHC 0-700m | ~65 ZJ | 全周期线性模型 |
| EEI 总系统 | ~0.65 W/m² | (0-700m + 深层外推) |
| 主流 CERES | 0.92 W/m² | Loeb+2024 |
| 差距 | 0.27 W/m² | 云+反照率不确定性内 |

### 5. 限制

- 0-2000m 数据仅 2005-2020，深层 OHC 外推有不确定性
- CERES 年际 CRE 对 OHC 拟合增益低（变率→平滑）
- ODE 量纲校准是待完成项（需参数反演）

---

## 项目结构

```
projects/ocean-energy-model/
├── data/               ← 数据加载器
│   ├── ohc.py          NOAA OHC 0-700m 年
│   ├── solar.py        SILSO SSN → TSI
│   ├── forcing.py      CO₂ + 火山 AOD
│   ├── cloud_cre.py    CRE 代理 (备用)
│   └── fetch_ceres.py  ✅ CERES 真实数据下载器
├── models/
│   ├── path_A/         ← 多库能量收支
│   │   ├── reservoir.py         4库 ODE
│   │   └── reservoir_extended.py +云+反照率
│   └── path_B/         三层热力学 (备用)
├── demo/               ← 跑测脚本 + 预测JSON
├── README.md
└── arch/ARCHITECTURE.md
```

## 外部数据

- `cre_ceres_annual.csv` — 2000-2026 CERES EBAF TOA 全球平均
- `noaa_ohc_0-2000m_global_monthly.csv` — NOAA 0-2000m OHC
- `cre_nasa_power_annual.csv` — NASA POWER 赤道云 (备用)
- `cre_proxy_annual.csv` — SSN+ENSO 代理 (备用)
