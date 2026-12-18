"""Audit the saved holdout predictions using only the Python standard library."""
import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def report():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE daily (data TEXT PRIMARY KEY, fotovoltaica_kwh REAL NOT NULL);
        CREATE TABLE predictions (data TEXT, model TEXT, prediction_kwh REAL NOT NULL,
                                  PRIMARY KEY (data, model));
    """)
    with (ROOT / "daily.csv").open() as f:
        db.executemany("INSERT INTO daily VALUES (:data, :fotovoltaica_kwh)", csv.DictReader(f))
    path = ROOT / "results/fotovoltaica_diaria_horas_sol_model_predictions.csv"
    with path.open() as f:
        db.executemany("INSERT INTO predictions VALUES (:data, :model, :prediction_kwh)",
                       csv.DictReader(f))
    expected = {r[0] for r in db.execute("SELECT data FROM daily WHERE data >= '2026-01-01'")}
    observed = {r[0] for r in db.execute(
        "SELECT data FROM predictions WHERE model = 'HistGradientBoosting'")}
    if not expected or expected != observed:
        raise ValueError(f"Check holdout dates: {expected ^ observed}")
    cursor = db.execute((ROOT / "errors.sql").read_text())
    print(" | ".join(col[0] for col in cursor.description))
    for row in cursor:
        print(" | ".join(map(str, row)))
    db.close()


if __name__ == "__main__":
    report()
