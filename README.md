# MindScope

**Leakage-free, explainable screening of mental-health severity from lifestyle and behavioural indicators.**

MindScope trains and evaluates machine-learning models on a **synthetic** dataset of 50,000 participants
to predict mental-health condition severity (Minimal, Mild, Moderate, Severe) from lifestyle features.

> **Disclaimer:** the dataset is artificially generated and does **not** come from real people.
> Results describe relationships built into the generator, not real clinical findings. This project is for
> research practice and education only, and is **not** a diagnostic tool or medical advice.

## Highlights

- **Target-leakage audit.** Severity is a deterministic function of GAD-7 and PHQ-9, so these two columns are removed before modelling (CV accuracy 1.00 with them vs 0.56 without).
- **Two tasks:** (A) binary high-risk screening (Moderate/Severe vs Minimal/Mild) and (B) four-level ordinal severity grading.
- **Eight models** compared with stratified cross-validation, Holm-corrected hypothesis tests, pairwise significance tests and bootstrap 95% confidence intervals.
- **Explainability** with SHAP and permutation importance.

## Key results (hold-out test set)

| Task | Best model | Main metrics |
|---|---|---|
| A: binary screening | Logistic Regression | Accuracy 0.739, ROC-AUC 0.824, F1 0.767, MCC 0.482 |
| B: ordinal grading | Logistic Regression | Accuracy 0.565, QWK 0.536, Within-1 accuracy 0.985 |

Top SHAP features: Mood-Stress gap, Sleep, Social interaction, Stress level, Mood rating.
Full tables are in `results/tables/` and figures in `results/figures/` (PNG + PDF).

## Repository structure

```
MindScope/
├── data/
│   ├── mental_health_dataset.csv   # synthetic dataset (50,000 x 17)
│   └── DATA_DICTIONARY.md                # column descriptions
├── src/
│   ├── generate_dataset.py               # regenerates the dataset (seeded)
│   └── mindscope_pipeline.py             # full analysis pipeline
├── notebooks/
│   └── mindscope_pipeline.ipynb          # same pipeline as a notebook, with outputs
├── results/
│   ├── tables/                           # Table1 to Table13 (CSV)
│   ├── figures/                          # Fig1 to Fig11 (PNG + PDF)
│   ├── summary.json                      # headline metrics
│   └── console_output.txt                # log of a full run
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

```bash
git clone https://github.com/<your-username>/MindScope.git
cd MindScope
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the full pipeline (writes tables, figures and `summary.json` into `results/`):

```bash
python src/mindscope_pipeline.py
```

Or open the notebook:

```bash
jupyter notebook notebooks/mindscope_pipeline.ipynb
```

Regenerate the dataset (optional; the same seed reproduces the included CSV exactly):

```bash
python src/generate_dataset.py                     # 50,000 rows, seed 42
python src/generate_dataset.py --rows 5000 --seed 7
```

## License

Code and data are released under the MIT License (see `LICENSE`). The dataset is synthetic.
