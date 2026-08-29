import json

import joblib

import config
from ml.features import FEATURE_COLUMNS, day_of_week, single_row

_cache = {"model": None, "model_seen_at": None,
          "metrics": None, "metrics_seen_at": None}


def _mtime(path):
    return path.stat().st_mtime if path.exists() else None


def load_model():
    changed_at = _mtime(config.MODEL_PATH)
    if changed_at is None:
        return None
    if _cache["model"] is None or _cache["model_seen_at"] != changed_at:
        _cache["model"] = joblib.load(config.MODEL_PATH)
        _cache["model_seen_at"] = changed_at
    return _cache["model"]


def load_metrics():
    changed_at = _mtime(config.METRICS_PATH)
    if changed_at is None:
        return None
    if _cache["metrics"] is None or _cache["metrics_seen_at"] != changed_at:
        _cache["metrics"] = json.loads(config.METRICS_PATH.read_text())
        _cache["metrics_seen_at"] = changed_at
    return _cache["metrics"]


def model_ready():
    return config.MODEL_PATH.exists()


def trained_categories():
    model = load_model()
    if model is None:
        return {name: [] for name in FEATURE_COLUMNS}

    encoder = model.named_steps["encode"].named_transformers_["one_hot"]
    return {name: values.tolist()
            for name, values in zip(FEATURE_COLUMNS, encoder.categories_)}


def hour_ranges(hours):
    if not hours:
        return []

    ranges = []
    start = previous = hours[0]
    for hour in hours[1:]:
        if hour == previous + 1:
            previous = hour
            continue
        ranges.append((start, previous))
        start = previous = hour
    ranges.append((start, previous))

    return [f"{low:02d}:00" if low == high else f"{low:02d}:00-{high:02d}:00"
            for low, high in ranges]


def best_model_summary():
    report = load_metrics()
    if report is None:
        return None

    name = report["selection"]["best_model"]
    for model in report["models"]:
        if model["name"] == name:
            return {"name": name, "test": model["test"],
                    "trained_at": report["trained_at"]}
    return None


def training_coverage():
    known = trained_categories()
    trained_hours = known["hour"]
    missing = [hour for hour in range(config.MIN_HOUR, config.MAX_HOUR + 1)
               if hour not in trained_hours]
    return {
        "locations": known["location"],
        "hours": trained_hours,
        "days_of_week": known["day_of_week"],
        "missing_hour_ranges": hour_ranges(missing),
        "missing_hour_count": len(missing),
    }


def predict_noise(location_name, on_date, hour):
    model = load_model()
    if model is None:
        return None

    features = single_row(location_name, on_date, hour)
    level = float(model.predict(features)[0])

    known = trained_categories()
    given = {name: features[name].iloc[0] for name in FEATURE_COLUMNS}
    unseen = [name for name in FEATURE_COLUMNS if given[name] not in known[name]]

    trained_hours = known["hour"]
    return {
        "noise_db": level,
        "location": location_name,
        "date": on_date,
        "hour": int(hour),
        "day_of_week": day_of_week(on_date),
        "unseen": unseen,
        "trained_hours": trained_hours,
        "untrained_hour_ranges": hour_ranges(
            [h for h in range(config.MIN_HOUR, config.MAX_HOUR + 1)
             if h not in trained_hours]
        ),
    }