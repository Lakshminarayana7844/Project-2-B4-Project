# B4 Mini Project 2 · Group A — Motor Bearing RUL & Uncertainty Prediction

**Team Members:** Neeraj Bhuma, Lakshmi Narayana Reddy Mandi, Naga Sai Priyanka  
**Dataset:** IEEE PHM 2012 PRONOSTIA Bearing Benchmark  

## Repository Structure (4 Folders)
1. **`01_Data/`** — Dataset folder guide & instructions to clone the raw 3.5 GB PRONOSTIA dataset.
2. **`02_Notebooks/`** — Five sequential, strict 79-char PEP-8 notebooks (`01` to `05`) + `path_utils.py`:
   - `01_eda_and_data_quality.ipynb` — Dataset audit, `;` delimiter & `Bearing1_1` frozen-clock fix.
   - `02_feature_extraction.ipynb` — Time-domain, FFT bands, `1.0x` own-start scaling & causal rolling (`0.0` leakage).
   - `03_hypothesis_and_baseline_rul.ipynb` — Anti-leakage LOBO proof, H1–H3 ablations, & point baseline.
   - `04_uncertainty_rul_and_h4.ipynb` — **PG-CQR Hybrid** (`0.2319` PHM Score, `46.0 min` MAE, `11/11` coverage, `65.8%` H4 shrinkage).
   - `05_manager_dashboard.ipynb` — Production Manager Green/Yellow/Red triage & offline HTML dashboard.
3. **`03_Outputs_and_Dashboard/`** — Extracted features, model evaluation CSVs, and `production_manager_dashboard.html`.
4. **`04_Report_and_Presentation/`** — 16-slide 3-member presentation (`B4_Mini_Project2_Presentation_3_Members.pptx`) & speaker notes.
