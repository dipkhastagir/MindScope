"""Generate the synthetic MindScope mental-health dataset.

Usage:
    python src/generate_dataset.py                 # 50,000 rows -> data/mental_health_dataset.csv
    python src/generate_dataset.py --rows 5000 --seed 7
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n: int = 50_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 66, n)
    gender = rng.choice(["Female", "Male", "Non-binary"], n, p=[0.50, 0.46, 0.04])
    occupation = rng.choice(["Student", "Employed", "Self-employed", "Unemployed", "Retired"], n,
                            p=[0.2, 0.5, 0.12, 0.1, 0.08])
    sleep = np.clip(rng.normal(6.8, 1.3, n), 3, 10).round(1)
    exercise = np.clip(rng.gamma(2, 1.3, n), 0, 10).round(1)
    screen = np.clip(rng.normal(6.5, 2.5, n), 1, 14).round(1)
    social = np.clip(rng.normal(5.5, 2.5, n), 0, 10).round(0).astype(int)
    caffeine = rng.integers(0, 6, n)
    stress = np.clip(rng.normal(5, 2, n) + (6.8 - sleep) * 0.6 + (screen - 6.5) * 0.1 - exercise * 0.15,
                     1, 10).round(0).astype(int)
    anxiety = np.clip(rng.normal(8, 3, n) + stress * 0.9 - social * 0.3 + (6.8 - sleep) * 0.8,
                      0, 21).round(0).astype(int)
    depression = np.clip(rng.normal(6, 3.5, n) + stress * 0.6 - exercise * 0.3 - social * 0.35
                         + (6.8 - sleep) * 0.8, 0, 27).round(0).astype(int)
    therapy = rng.choice(["Yes", "No"], n, p=[0.28, 0.72])
    medication = rng.choice(["Yes", "No"], n, p=[0.18, 0.82])
    family_hx = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    mood = np.clip(8 - depression * 0.15 - anxiety * 0.1 + rng.normal(0, 1, n), 1, 10).round(0).astype(int)
    severity = np.where((anxiety >= 15) | (depression >= 20), "Severe",
               np.where((anxiety >= 10) | (depression >= 15), "Moderate",
               np.where((anxiety >= 5) | (depression >= 10), "Mild", "Minimal")))
    return pd.DataFrame({
        "participant_id": [f"P{i:05d}" for i in range(1, n + 1)],
        "age": age, "gender": gender, "occupation": occupation,
        "sleep_hours": sleep, "exercise_hours_per_week": exercise, "screen_time_hours": screen,
        "social_interaction_score_0_10": social, "caffeine_cups_per_day": caffeine,
        "stress_level_1_10": stress, "anxiety_score_gad7": anxiety, "depression_score_phq9": depression,
        "mood_rating_1_10": mood, "family_history": family_hx, "in_therapy": therapy,
        "on_medication": medication, "condition_severity": severity,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or Path(__file__).resolve().parents[1] / "data" / "mental_health_dataset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(a.rows, a.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")
