# Raw Dataset Download (`01_Data`)

The raw IEEE PHM 2012 PRONOSTIA dataset (`3.5 GB`, `102,000+` tiny vibration/temperature CSV files) exceeds GitHub's repository size limit, so only `Dataset_Folders_Simple_Guide.pdf` is tracked here.

All extracted feature matrices (`features_learning_set.csv` and `features_test_set.csv`) and outputs are already committed inside `../03_Outputs_and_Dashboard/`, so **Notebooks `03`, `04`, and `05` run out-of-the-box without downloading the raw data**.

To re-run Notebooks `01` and `02` from raw sensor files:
```bash
cd 01_Data
git clone https://github.com/wkzs111/phm-ieee-2012-data-challenge-dataset.git
```
