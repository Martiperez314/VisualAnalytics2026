# Barcelona road safety

Forecasting and explaining traffic accidents per district and time.
Visual Analytics final project (UPF), by Mauro Paniagua Suetta and Martí Pérez Rodríguez.

* **Q1.** How many accidents can each district expect in a given month, weekday and time slot?
* **Q2.** Which factors explain that number the most?

We use 16 years of Guàrdia Urbana records (2010 to 2025, about 141,000 accidents). We train four
regression models (Ridge, Decision Tree, Random Forest, LightGBM) and explain them with SHAP in a
Streamlit app.

## Project structure

```
VisualAnalytics2026/
├── app/                      Streamlit web app (the presentation)
│   ├── Home.py               entry point: problem, questions, approach
│   ├── utils.py              shared loaders, district map, styling
│   └── pages/
│       ├── 1_The_data.py     map of accidents over the years, hour and weekday heatmap
│       ├── 2_Which_model.py  comparison of the four models on 2023 to 2025
│       ├── 3_Forecast.py     forecast map for any situation + SHAP waterfall (local XAI)
│       └── 4_Why.py          global SHAP: importance, beeswarm, dependence (global XAI)
├── src/                      reusable Python code
│   ├── config.py             paths, district names, train/test years, features
│   ├── cleaning.py           reads the 16 yearly files and cleans them
│   ├── features.py           builds the modelling table and encodes it
│   ├── models.py             the four models, RandomizedSearchCV, metrics, saving
│   ├── train.py              runs the hyperparameter search from the terminal
│   └── xai.py                SHAP explanations grouped per original factor
├── notebooks/
│   ├── 01_cleaning_eda.ipynb cleaning, exploratory analysis, modelling table
│   └── 02_models.ipynb       training, evaluation, saving the models
├── data/
│   ├── raw/                  accidents_2010.csv ... accidents_2025.csv (Open Data BCN)
│   ├── processed/            accidents_clean.csv, model_table.csv, test_predictions.csv
│   └── geo/                  districts.geojson and barris.geojson, boundaries (CartoBCN)
├── models/                   trained models (.joblib), test metrics, best parameters
├── reports/                  report.tex (3 pages), study_report.tex, figures/
├── .streamlit/config.toml    app theme
└── requirements.txt
```

## Run it locally

Requires Python 3.10 or newer.

```bash
# 1. create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install the libraries
pip install -r requirements.txt

# 3. launch the app (data and trained models are already in the repo)
streamlit run app/Home.py
```

The app opens at http://localhost:8501. Go through the pages in order: The data, Which model,
Forecast, Why. The district map needs no internet; the "Every accident" 3D map loads a base map
from the internet.

## Rebuild everything from the raw files (optional)

Everything the app needs is already generated. To recreate it:

```bash
pip install jupyter
# 1. clean the data and build the modelling table (about 1 minute)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_cleaning_eda.ipynb

# 2. hyperparameter search, 20 random combinations x 5 folds per model (about 2 minutes)
python -m src.train

# 3. refit, evaluate on 2023 to 2025 and save the models
jupyter nbconvert --to notebook --execute --inplace notebooks/02_models.ipynb
```

Step 2 can be skipped: the best parameters are saved in `models/search/` and the notebook reuses them
(`RETRAIN = False`). You can also open the notebooks in Jupyter or VS Code and run them cell by cell.

## Deploy online (Streamlit Community Cloud)

1. Push the repository to GitHub (all files, including `data/`, `models/` and `.streamlit/`).
2. Go to https://share.streamlit.io, sign in with GitHub and click **Create app**.
3. Choose the repository `VisualAnalytics2026`, branch `main` and main file path `app/Home.py`.
4. Click **Deploy**. Streamlit installs `requirements.txt` and gives you a public link in a few minutes.

Every new push to `main` updates the app automatically.

## Build the reports

```bash
cd reports
pdflatex report.tex
pdflatex study_report.tex
```

Or upload the `reports/` folder (with `figures/`) to Overleaf.

## Data source

Ajuntament de Barcelona, Open Data BCN: *Accidents gestionats per la Guàrdia Urbana a la ciutat de
Barcelona*, 2010 to 2025. District and neighbourhood (barri) boundaries: CartoBCN via
[martgnz/bcn-geodata](https://github.com/martgnz/bcn-geodata) (CC BY).
