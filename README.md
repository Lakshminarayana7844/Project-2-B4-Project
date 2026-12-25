# B4 Mini Project 2 · Group A — Motor Bearing RUL & Uncertainty Prediction

**Team Members:** Neeraj Bhuma, Lakshmi Narayana Reddy Mandi, Naga Sai Priyanka  
**Dataset:** IEEE PHM 2012 PRONOSTIA Bearing Benchmark  

## Reproducibility & Setup
Install pinned dependencies from `requirements.txt` and rebuild all notebooks and outputs with a single command (`Restart & Run All` verified):
```bash
pip install -r requirements.txt
python reproduce_pipeline.py
```

## Team Contributions
| Member | Notebooks / Module Owned | Report & Presentation |
|---|---|---|
| **Neeraj Bhuma** | `01_eda_and_data_quality.ipynb`, `02_feature_extraction.ipynb`, H5 rolling check | Sections 2–3, Slides 2–6 |
| **Lakshmi Narayana Reddy Mandi** | `bearing_pipeline.py`, `03_hypothesis_and_baseline_rul.ipynb`, 5-seed `1D-CNN + LSTM`, `04_uncertainty_rul_and_h4.ipynb` | Abstract, Sections 1, 4–5, Slides 7–11 |
| **Naga Sai Priyanka** | `05_manager_dashboard.ipynb`, RUL-bin & sensitivity checks | Sections 6–7, Slides 12–17 |

## Repository Structure (4 Folders)
1. **`01_Data/`** — Dataset folder guide & instructions to clone the raw PRONOSTIA dataset.
2. **`02_Notebooks/`** — Shared module `bearing_pipeline.py`, `path_utils.py`, and 5 runnable PEP-8 notebooks (`01`–`05`):
   - `01_eda_and_data_quality.ipynb` — Dataset audit, sampling/windowing justification, `;` delimiter & `Bearing1_1` frozen-clock repair.
   - `02_feature_extraction.ipynb` — Dual-axis time-domain + FFT bands, `1.0x` own-start scaling & causal rolling (`0.000000` truncation leakage).
   - `03_hypothesis_and_baseline_rul.ipynb` — Anti-leakage LOBO check, H1–H3 & H5 accept/reject tests, naive baselines, classical models, 5-seed `1D-CNN + LSTM` (`Test11 MAE 69.85 ± 5.66 min`, `PHM 0.0923 ± 0.0232`), RUL-bin errors, and parameter sensitivity.
   - `04_uncertainty_rul_and_h4.ipynb` — **PG-CQR Hybrid** (`0.2319` PHM Score, `46.0 min` MAE, `57.9 min` RMSE, `100.0%` `11/11` coverage, `65.8%` H4 interval shrinkage).
   - `05_manager_dashboard.ipynb` — Production Manager Green/Yellow/Red triage & offline HTML dashboard.
3. **`03_Outputs_and_Dashboard/`** — Extracted features, model & sensitivity CSVs, and `production_manager_dashboard.html`.
4. **`04_Report_and_Presentation/`** — APA-cited technical report (`B4_Mini_Project2_Report.docx` / `.pdf`), presentation (`B4_Mini_Project2_Presentation_3_Members.pptx`), and speaker notes.
