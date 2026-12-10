"""Compare one-day-ahead rental forecasts on chronological holdout data."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent


def save(report, data):
    """Write the evidence consumed by the checks and portfolio charts."""
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (PROJECT_DIR / "web-data.json").write_text(
        json.dumps(data, separators=(",", ":")), encoding="utf-8"
    )
    print(json.dumps(report["summary"], indent=2))


def errors(rentals, p):
    return {
        "mae": round(float(np.mean(np.abs(rentals - p))), 2),
        "rmse": round(float(np.sqrt(np.mean((rentals - p) ** 2))), 2),
        "wape_pct": round(float(np.abs(rentals - p).sum() / rentals.sum() * 100), 2),
    }


def run_forecast():
    daily_counts = pd.read_csv(PROJECT_DIR / "data/day.csv")
    rentals = daily_counts.cnt.to_numpy(float)
    assert (
        len(daily_counts) == 731
        and daily_counts.dteday.is_unique
        and not daily_counts.isna().any().any()
    )
    assert (daily_counts.casual + daily_counts.registered == daily_counts.cnt).all()
    dates = pd.to_datetime(daily_counts.dteday)
    n = len(daily_counts)
    features = []
    for t in range(7, n):
        date = dates.iloc[t]
        day = date.dayofyear
        features.append(
            [
                t / 365,
                np.sin(2 * np.pi * day / 365.25),
                np.cos(2 * np.pi * day / 365.25),
                *[int(date.weekday() == i) for i in range(6)],
                int(daily_counts.holiday.iloc[t]),
                int(daily_counts.workingday.iloc[t]),
                rentals[t - 1],
                rentals[t - 7],
                float(rentals[t - 7 : t].mean()),
            ]
        )
    features = np.array(features)
    target = rentals[7:]
    day_indices = np.arange(7, n)
    training_mask = day_indices < 547
    validation_mask = (day_indices >= 547) & (day_indices < 639)
    test_mask = day_indices >= 639

    def ridge(mask, alpha):
        training_mean = features[mask].mean(0)
        training_std = features[mask].std(0)
        training_std[training_std == 0] = 1
        scaled_features = np.c_[
            np.ones(mask.sum()), (features[mask] - training_mean) / training_std
        ]
        penalty_matrix = np.eye(scaled_features.shape[1]) * alpha
        penalty_matrix[0, 0] = 0
        coefficients = np.linalg.solve(
            scaled_features.T @ scaled_features + penalty_matrix, scaled_features.T @ target[mask]
        )
        return np.maximum(
            0,
            np.c_[np.ones(len(features)), (features - training_mean) / training_std] @ coefficients,
        )

    predictions = {
        "Seasonal naive (7 days)": rentals[day_indices - 7],
        "Trailing 7-day mean": np.array([rentals[t - 7 : t].mean() for t in day_indices]),
    }
    for alpha in [1, 10, 100]:
        predictions[f"Calendar + lag ridge (alpha={alpha})"] = ridge(training_mask, alpha)
    validation = {
        k: errors(target[validation_mask], v[validation_mask]) for k, v in predictions.items()
    }
    selected_model = min(validation, key=lambda k: validation[k]["mae"])
    if "ridge" in selected_model:
        alpha = int(selected_model.split("=")[1][:-1])
        predictions[selected_model] = ridge(training_mask | validation_mask, alpha)
    test_metrics = {
        k: errors(target[test_mask], v[test_mask])
        for k, v in predictions.items()
        if "ridge" not in k or k == selected_model
    }
    rows = [
        {
            "date": str(daily_counts.dteday.iloc[t]),
            "actual": int(rentals[t]),
            "forecast": round(float(predictions[selected_model][t - 7]), 1),
            "baseline": int(rentals[t - 7]),
        }
        for t in day_indices[test_mask]
    ]
    report = {
        "summary": {
            "records": 731,
            "test_days": 92,
            "selected_model": selected_model,
            "test": test_metrics[selected_model],
        },
        "validation": validation,
        "test_metrics": test_metrics,
        "splits": {
            "train": "2011-01-08 to " + daily_counts.dteday.iloc[546],
            "validation": daily_counts.dteday.iloc[547] + " to " + daily_counts.dteday.iloc[638],
            "test": daily_counts.dteday.iloc[639] + " to " + daily_counts.dteday.iloc[730],
        },
        "protocol": "One day ahead, with previous observed days available. Model choice uses validation MAE only. Selected ridge refit on train+validation; test used once for reporting.",
        "excluded_features": ["casual", "registered", "same-day observed weather"],
        "limitations": [
            "Calendar and demand history only; no weather forecasts.",
            "Daily rentals are service demand, not simultaneous fleet occupancy.",
            "No claim of measured operational savings.",
        ],
        "source": "Fanaee-T, H. (2013). Bike Sharing. UCI. DOI: 10.24432/C5W894. CC BY 4.0.",
        "checks": {
            "no_missing": True,
            "unique_dates": True,
            "component_counts_match": True,
            "chronological_disjoint_splits": True,
        },
    }
    save(report, {"report": report, "rows": rows})


if __name__ == "__main__":
    run_forecast()
