import pandas as pd

from models import Location, NoiseRecord, db
from suitability import is_suitable

# Monday first instead of alphabetical order.
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]


def load_readings():
    rows = (
        db.session.query(
            NoiseRecord.recorded_date,
            NoiseRecord.hour,
            NoiseRecord.noise_db,
            NoiseRecord.source,
            Location.name.label("location"),
            Location.category,
        )
        .join(Location, NoiseRecord.location_id == Location.id)
        .all()
    )

    frame = pd.DataFrame(
        rows,
        columns=["recorded_date", "hour", "noise_db", "source", "location", "category"],
    )
    if frame.empty:
        return frame

    dates = pd.to_datetime(frame["recorded_date"])
    frame["day_of_week"] = dates.dt.day_name()
    frame["is_weekend"] = dates.dt.weekday >= 5

    return frame


def overall(frame):
    described = frame["noise_db"].describe()

    hourly_means = frame.groupby("hour")["noise_db"].mean()
    source_counts = frame["source"].value_counts().sort_index()

    return {
        "readings": int(described["count"]),
        "locations": int(frame["location"].nunique()),
        "days": int(frame["recorded_date"].nunique()),
        "date_from": frame["recorded_date"].min(),
        "date_to": frame["recorded_date"].max(),
        "first_hour": int(frame["hour"].min()),
        "last_hour": int(frame["hour"].max()),
        "mean": float(described["mean"]),
        "median": float(frame["noise_db"].median()),
        "std": float(described["std"]),
        "min": float(described["min"]),
        "lower_quartile": float(described["25%"]),
        "upper_quartile": float(described["75%"]),
        "max": float(described["max"]),
        "quietest_hour": int(hourly_means.idxmin()),
        "noisiest_hour": int(hourly_means.idxmax()),
        "sources": list(source_counts.items()),
    }


def by_location(frame):
    grouped = frame.groupby(["location", "category"])["noise_db"].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )

    hourly = frame.groupby(["location", "hour"])["noise_db"].mean()
    grouped["quietest_hour"] = hourly.groupby("location").idxmin().str[1]
    grouped["noisiest_hour"] = hourly.groupby("location").idxmax().str[1]

    return grouped.sort_values("mean").reset_index().to_dict("records")


def by_hour(frame):
    grouped = frame.groupby("hour")["noise_db"].agg(
        ["count", "mean", "median", "min", "max"]
    )
    return grouped.reset_index().to_dict("records")


def by_day_of_week(frame):
    grouped = frame.groupby("day_of_week")["noise_db"].agg(
        ["count", "mean", "median", "min", "max"]
    )
    grouped = grouped.reindex(DAY_ORDER)
    return grouped.reset_index().to_dict("records")


def by_category(frame):
    grouped = frame.groupby("category").agg(
        locations=("location", "nunique"),
        count=("noise_db", "count"),
        mean=("noise_db", "mean"),
        min=("noise_db", "min"),
        max=("noise_db", "max"),
    )
    return grouped.sort_values("mean").reset_index().to_dict("records")


def weekday_vs_weekend(frame):
    means = frame.pivot_table(
        index="location", columns="is_weekend", values="noise_db", aggfunc="mean"
    )

    if False not in means.columns or True not in means.columns:
        return []

    means = means.rename(columns={False: "weekday", True: "weekend"})
    means["change"] = means["weekend"] - means["weekday"]
    return means.sort_values("change").reset_index().to_dict("records")


def location_by_hour(frame):
    pivot = frame.pivot_table(
        index="location", columns="hour", values="noise_db", aggfunc="mean"
    ).sort_index()

    hours = [int(hour) for hour in pivot.columns]

    rows = []
    for location, values in pivot.iterrows():
        rows.append({
            "location": location,
            "cells": [
                None if pd.isna(value) else
                {"mean": float(value), "suitable": is_suitable(float(value))}
                for value in values
            ],
        })

    return {"hours": hours, "rows": rows}


def analyse():
    frame = load_readings()
    if frame.empty:
        return None

    return {
        "overall": overall(frame),
        "by_location": by_location(frame),
        "by_hour": by_hour(frame),
        "by_day_of_week": by_day_of_week(frame),
        "by_category": by_category(frame),
        "weekday_vs_weekend": weekday_vs_weekend(frame),
        "location_by_hour": location_by_hour(frame),
    }