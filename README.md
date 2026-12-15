# freebird-autonomous-tanker-captain
Autonomous AI-based vessel navigation and collision avoidance system for safe tanker passage through the Istanbul Strait – EGETHON 2026 (3rd Place).
<div align="center">

# 🚢 Freebird · AI Captain of the Bosphorus

**An AI captain that takes a tanker through the Istanbul Strait from south to north, behaving like a real captain, with zero collisions**

*Bosphorus Tanker Hackathon · December 12, 2026*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Ensemble-9ACD32)
![scikit--learn](https://img.shields.io/badge/scikit--learn-MLP-F7931E?logo=scikitlearn&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-3D%20Bridge%20View-000000?logo=threedotjs)
![Offline](https://img.shields.io/badge/runs-offline-success)

<img width="1918" height="1013" alt="Ekran görüntüsü 2026-12-12 133933" src="https://github.com/user-attachments/assets/0ae83a1b-c558-4c6e-9801-cd7c26fcca18" />

![Uploading Ekran görüntüsü 2026-12-12 133933.png…]()

</div>

---

## 📌 Summary

| | Result |
|---|---|
| 🛡️ **Safety** | **No** collisions, groundings or physics violations in **7 of 7** final scenarios; the baseline captain collides in 4 of 7 |
| 🧠 **Model** | Ensemble (0.6 LightGBM + 0.4 MLP), selected from 5 algorithms × 2 data sources |
| 📈 **Similarity** | Criteria 1–3 score on never-seen ships: **validation 4.70 / test 4.40** (out of 15, baseline = 0) |
| ⏱️ **Arrival time** | Error reduced by 1.5× to 9× on open scenarios (acik_02: 277 s → 31 s) |
| 🔁 **Reproducibility** | Deterministic: running the same scenario twice gives byte-identical tracks |

We treated the problem as a **machine learning project**: data → preprocessing → model comparison → safety layer → visualization.

---

## 🗺️ How it works

```
scenario.json
    │
    ▼
kod/calistir.py ── every 30 s ──►  Model (Ensemble)  ──►  Safety layer  ──►  ilerlet()
    │                                predicts Δcourse,     steer aside if
    │                                Δspeed (kaptan.py)    danger (guvenlik.py)
    ▼
cikti/iz_*.csv + cpa_*.csv  ──►  kontrol.py (same checks as the official scorer)
    │
    └──►  gorsel/gorsel_veri.py  ──►  gorsel/gorunum/index.html  (3D bridge + 2D map)
```

---

## 🧹 Preprocessing: built to prevent data leakage

The raw 53-day AIS dataset (15 million records) was never used directly. Every step followed the same rule: **measure → decide → document.**

1. **Cleaning:** ITU invalid codes (sog 102.3, lat 91…), duplicate records, impossible speeds
2. **Kinematic consistency:** mismatch between position-derived speed and reported SOG dropped from 5.6% to 1.9%
3. **Passage segmentation:** between the 41.02° N / 41.22° N gates; our extracted passages matched the organizers' catalog exactly in 53 passages
4. **Quality filter and 30 s resampling:** same step as the scenarios; course interpolated circularly
5. **Anomaly labeling:** errors were labeled before removal (3.26 M records in the general dataset, 11 anomaly types)
6. **Ship-based split:** the same tanker **never** appears in both training and test; open scenarios excluded from training
7. **Shared feature code:** features are computed by the same function in training and simulation (`kaptan.py`, `cpa.py`)

> 💡 **Finding:** tankers longer than 200 m spend **58%** of their time left of the separation line, following deep water. The model learned this from real captains.

![Anomalies](grafikler/08_anomali_turleri.png)

---

## 🧠 Model comparison

We evaluated models not by one-step error but **in closed loop with the official scoring formula**: each model starts from a real starting point and sails to the exit on its own decisions. (kNN looked good on one-step error but ran aground in 5 passages in closed loop.)

![Model comparison](grafikler/01_model_karsilastirma.png)

**Key findings**
1. **Ensemble wins:** validation 4.70, test 4.40. The two scores are close, so the model is not overfitting.
2. **Less but clean data works:** LightGBM (Huber loss) trained on only 28 clean passages scores 4.69.
3. **Extra features matter:** pre-entry 300 s speed and 200 m+ reference curves raise LightGBM from 3.38 to 4.17 (≈ 23%).
4. **Selection used validation only;** the test set was never used for model selection.

| Model | Hyperparameters |
|---|---|
| LightGBM | 31 leaves, learning rate 0.05, 400 trees, min 40 samples/leaf, subsample 0.8 / 0.9 |
| MLP | 64-64 neurons, L2 1e-3, early stopping, standardization |
| Ensemble | 0.6 LightGBM + 0.4 MLP: the MLP smooths the step-like decisions of the trees |

---

## 🛡️ Safety layer

Traffic is replayed from real AIS records and other ships do not give way. At every step we look 2 minutes ahead with the model's decision:
- **No danger:** the model's decision is applied **unchanged** (most steps).
- **Danger:** only **lateral avoidance**; speed is not touched (speed intervention increased arrival error from 70 s to 440 s).
- Traffic velocity is computed from position change over the last 2 minutes, not from reported COG (some ships report wrong courses).
- Grounding is checked 3 minutes ahead against the scorer's forbidden area (land and water shallower than 10 m).

![Closest approach in finals](grafikler/05_finaller_en_yakin_gecis.png)

**A deliberate trade-off:** the model alone follows the real track more closely but can collide. A collision zeroes route, time and speed scores for that final, so we chose safety.

| | acik_01 route error | acik_03 route error |
|---|---|---|
| Model alone | 95 m | 49 m |
| Model + safety layer | 107 m | 118 m |

We tried and measured four avoidance approaches:

| Approach | Finals failing the rule | Finals with hull overlap |
|---|---|---|
| Baseline (no avoidance) | 4/7 | 5/7 |
| **Point distance + parameter search (selected)** | **0/7** | 3/7 (one step, ≤ 3 m) |
| Hull (length × beam) distance | 1–5/7 | 2–6/7 |
| Dynamic ship domain + smooth rudder | 1–3/7 | 2–4/7 |

---

## 📊 Comparison with the baseline

![Errors on open scenarios](grafikler/02_acik_hatalar_baseline_vs_model.png)

![Speed and lateral position profile](grafikler/04_profil_acik_02.png)

---

## 🎯 CPA/TCPA and risk score

- **CPA/TCPA** is an exact implementation of rule 8.4 (`kod/cpa.py`); the example rows in the rules are reproduced exactly (e.g. 0.308 nm / 194.3 s).
- **Risk score (0–100):** per ship, based on closest-approach distance, time to it and ship length, combined with proximity to shallow water. ≥ 70 **ALARM**, ≥ 40 **WARNING**.

![CPA and risk](grafikler/06_cpa_risk_zaman_final_07.png)

---

## 🎥 3D bridge view and 2D map

Offline Three.js viewer:
- Bow, shores and bridges from the captain's point of view
- AR labels with CPA, TCPA and **distance to hull**
- Ships drawn by type and real dimensions (tanker, cargo, ferry, tug, pleasure craft)
- Bird's-eye inset, 2D map, live CPA table and time chart
- Ships with position jumps flagged as **⚠ AIS jump**

![Passing under the bridge](docs/kopru_alti.jpg)

<details>
<summary>🌌 Bonus: gothic "Starry Night" theme (<code>index_gotik.html</code>)</summary>

![Gothic theme](docs/gotik.jpg)

</details>

---

## ⚙️ Setup and usage

```bash
pip install -r kod/requirements.txt
```

```bash
# 1) Training table and model comparison (best model saved under kod/modeller/)
python egitim_seti.py --paket . --cikis egitim_seti.parquet
python kod/model_egit.py

# 2) Safety parameter search (optional; result in kod/guvenlik_ayar.json)
python guvenlik_ayar_ara.py

# 3) Run all scenarios and check
python calistir_hepsi.py
python kontrol.py finaller cikti

# 4) Visualization
python gorsel/gorsel_veri.py finaller/final_01.json cikti
# Open in Chrome: gorsel/gorunum/index.html?senaryo=final_01

# 5) Presentation charts
python grafikler.py
```

## 📁 Project structure

```
kod/
  calistir.py        simulation loop (decision = model + safety)
  kaptan.py          shared feature code (training = simulation)
  model_egit.py      5 algorithms × 2 data sources comparison
  guvenlik.py        lateral avoidance and grounding check
  cpa.py · risk.py   CPA/TCPA (rule 8.4) and risk score
gorsel/              3D/2D viewer and video recording
grafikler.py         presentation charts
egitim_seti.py       training table
guvenlik_ayar_ara.py safety parameter search
calistir_hepsi.py    all scenarios + summary
```

> ⚠️ The competition data package (AIS, map, scenarios) belongs to the organizers and is not included in this repository. Place the package in the root folder to run the code.

---

## 🔍 Honest limitations and next steps

- The safety layer trades some route similarity for safety (a deliberate choice).
- The scorer measures point-to-point distance; hull-aware avoidance was tried but performed worse in dense small-craft traffic.
- Avoidance has limits with small craft whose positions suddenly jump.
- **Next steps:** a model that sees traffic and learns avoidance from real captains; connecting the prepared augmentation set (52,860 rows) to the model; an under-keel clearance (draft vs. depth) check.

---

<div align="center">

**Freebird** · Yaşar University, Computer Engineering

</div>
