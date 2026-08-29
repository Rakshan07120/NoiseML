import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

import config
from models import Location, NoiseRecord, db

FEATURE_COLUMNS = ["location", "hour", "day_of_week"]
TARGET_COLUMN = "noise_db"

# Keeps day names consistent across different system locales.
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]


def day_of_week(a_date):
    return DAY_NAMES[a_date.weekday()]


def load_training_frame():
    rows = (
        db.session.query(
            Location.name.label("location"),
            NoiseRecord.recorded_date,
            NoiseRecord.hour,
            NoiseRecord.noise_db,
        )
        .join(Location, NoiseRecord.location_id == Location.id)
        .order_by(NoiseRecord.id)
        .all()
    )

    frame = pd.DataFrame(
        rows, columns=["location", "recorded_date", "hour", "noise_db"]
    )
    if frame.empty:
        return frame

    frame = frame.dropna(subset=["location", "recorded_date", "hour", "noise_db"])
    frame = frame[frame["noise_db"].between(config.MIN_NOISE_DB, config.MAX_NOISE_DB)]
    frame = frame[frame["hour"].between(config.MIN_HOUR, config.MAX_HOUR)]

    frame["hour"] = frame["hour"].astype(int)
    frame["day_of_week"] = frame["recorded_date"].map(day_of_week)

    return frame[FEATURE_COLUMNS + [TARGET_COLUMN]]


def single_row(location_name, on_date, hour):
    return pd.DataFrame(
        [{
            "location": location_name,
            "hour": int(hour),
            "day_of_week": day_of_week(on_date),
        }],
        columns=FEATURE_COLUMNS,
    )


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("one_hot", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLUMNS),
        ]
    )


def encoded_column_names(pipeline):
    return list(pipeline.named_steps["encode"].get_feature_names_out())