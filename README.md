# Weather Observatory | CMSE 881

An interactive Streamlit dashboard for hourly weather exploration and rainfall classification using a 30-feature XGBoost model trained on historical Brazilian weather-station data.

## Features

- Select a country, state/province and city, or search a city manually.
- Retrieve recent hourly numerical weather estimates from Open-Meteo (no API key for the public non-commercial endpoint).
- Display the selected location's local time, including daylight saving time where applicable.
- Construct the exact 30 model features in the original training-column order. The model's hour and month remain in UTC.
- Show estimated same-hour rain probability, input completeness, and exportable CSV data.

## Project structure

```text
.
├── CSE881.ipynb                # Original EDA, preprocessing, model comparison, saved results
├── weather.py                  # Streamlit dashboard and inference
├── train_xgboost_30.py         # Standalone XGBoost training and model export
├── requirements.txt            # App and training dependencies
├── requirements-notebook.txt   # Additional notebook dependencies
├── processed/                  # Local processed data (not tracked)
├── tests/test_weather.py       # Offline feature and time-zone tests
├── .streamlit/config.toml       # Dashboard theme
└── .gitignore
```

The trained artifact, `rain_xgboost_30.json`, must be placed in the repository root. **Neither the trained model nor the original datasets are included in this source package.** Weather retrieval works without the model; ML probabilities appear only after a compatible model is supplied.

## Quick start

Python 3.11 or 3.12 is recommended. Run commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then:

```bash
python -m pip install -r requirements.txt
python -m streamlit run weather.py
```

## Train or export the model

### Option A: Export the existing notebook model

If the original notebook's XGBoost cell has already been run and `xgb_m` is still in memory, run the following in the notebook with the repository root as working directory:

```python
xgb_m.save_model("rain_xgboost_30.json")
```

### Option B: Retrain from processed samples

Copy the original `train_sample.parquet` and `test_sample.parquet` into `processed/`. Then run:

```bash
python train_xgboost_30.py
```

The script uses the notebook's exact 30-feature schema and XGBoost hyperparameters (300 trees, learning rate 0.1, max depth 6, subsample 0.8, colsample_bytree 0.8, histogram tree method, seed 654). It prints ROC-AUC and average precision and writes `rain_xgboost_30.json`.

For a different processed-data directory, run `python train_xgboost_30.py --data-dir PATH`.

### Option C: Recreate processed data from the raw dataset

Install the notebook dependencies and open the notebook:

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab CSE881.ipynb
```

Obtain the original Brazilian dataset from the project team/source. Place these five original CSVs next to `CSE881.ipynb`:

```text
central_west.csv
north.csv
northeast.csv
south.csv
southeast.csv
```

Start at the Brazilian-data section (the code cell beginning `from pathlib import Path` immediately after “From this cell onward, we would be working with our proper dataset”) and execute the preprocessing cells through `Train/test split, Models that does not take NaN, and Models that take NaN`. Do not run the earlier US-data exploration unless its separate inputs are available. The export creates the sample Parquet files in `processed/`. Then use Option B. The full notebook's feature-importance section additionally expects `columns_description.csv` from the original dataset.

The raw dataset contains tens of millions of rows; preprocessing requires substantial RAM and disk space. Large files are excluded from Git. If `combined_typed.parquet` is corrupted, delete that cache only after confirming the source CSVs are available, then rerun the data-loading cell.

## Original experiment results

These are saved notebook results, not measurements from the live API or a retraining run in this package.

| Model | ROC-AUC | Average precision |
| --- | ---: | ---: |
| XGBoost | 0.945 | 0.722 |
| HistGradientBoosting | 0.942 | 0.710 |
| Random Forest | 0.941 | 0.704 |
| Logistic Regression | 0.923 | 0.646 |
| SVM (RBF) | 0.899 | 0.638 |
| kNN (k=50) | 0.907 | 0.607 |
| Neural Net (MLP) | 0.939 | 0.702 |

Training and test samples in the original experiment contain 500,000 and 200,000 rows, respectively, from chronological splits.

## Model inputs

| Category | Features |
| --- | --- |
| Atmospheric observations (7) | HUM, TEMP, DEW, PRES, RAD, GUST, WSPD |
| Time and geography (5) | hour, month, latitude, longitude, height |
| Wind (5) | wdir_sin, wdir_cos, wind_u, wind_v, gust_minus_speed |
| Moisture (2) | dewpoint_gap, spec_humidity |
| Historical precipitation (3) | rain_lag1, rain_last3h, precip_lag1 |
| Weather changes (8) | pres_change_1h, pres_change_3h, pres_change_12h, hum_change_1h, hum_change_3h, temp_change_1h, temp_change_3h, rad_change_1h |

The UI maps its short names to the original Portuguese column names where necessary. Historical features use exact hourly UTC timestamps. XGBoost handles remaining missing values natively. The local `datetime` column is for display/export only, not a model feature.

## Limitations

- The target is precipitation above 0.1 mm in the **same hour**; this is not a next-hour forecast.
- The model was trained on Brazilian station measurements. Live API weather estimates, including precipitation and radiation, differ from those measurements; live calibration and generalization outside Brazil have not been validated.
- The original offline cleaning uses interpolation with future values and estimates nighttime missingness on the full dataset. This may inflate reported evaluation scores. The UI avoids future-value interpolation; this creates a preprocessing mismatch that should be evaluated before operational use.
- The original notebook tunes some reported classification metrics using the test set. Use a separate validation set for threshold selection in a future revision.
- This project is educational and is not an official weather-warning service.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic hourly API-shaped data and a tiny synthetic XGBoost model; they do not verify live API access or the accuracy of a real trained model.

## Publish on GitHub

Create an empty repository and, from this folder, run:

```bash
git init
git add .
git commit -m "Initial CMSE 881 weather dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Alternatively, upload the contents of the folder using GitHub's web interface (including hidden configuration files). Add the real model JSON once trained, provided you have permission to distribute it. GitHub stores the source code; it does not run Streamlit by itself. To deploy on Streamlit Community Cloud, connect the repository, choose `weather.py` as the app entry point, and include the real model JSON in the repository. Review dataset/model redistribution rights before making the repository public. No project license has been assigned in this package.

## Data and software

Original analysis: `CSE881.ipynb` (Brazilian regional weather datasets supplied separately).

Live weather estimates: [Open-Meteo](https://open-meteo.com/). Machine learning: [XGBoost](https://xgboost.readthedocs.io/). Dashboard: [Streamlit](https://streamlit.io/).
