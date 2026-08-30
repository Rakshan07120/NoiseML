import csv
import math
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import config

START_DATE = date(2026, 7, 1)
END_DATE = date(2026, 7, 30)

FIRST_HOUR = 6
LAST_HOUR = 23

MEASUREMENT_SPREAD_DB = 2.5
QUIET_FLOOR_DB = 25.0

LOCATIONS = [
    {
        "name": "Central Library",
        "category": "Library",
        "description": "Ground floor silent reading hall",
        "base_db": 38.0,
        "peaks": [(11, 3.0, 6.0), (17, 3.0, 5.0)],
    },
    {
        "name": "Lecture Hall B",
        "category": "Classroom",
        "description": "Seats 120, used for first-year lectures",
        "base_db": 42.0,
        "peaks": [(10, 2.5, 18.0), (14, 2.5, 16.0)],
    },
    {
        "name": "Computer Lab 2",
        "category": "Computer Lab",
        "description": "40 machines, open access",
        "base_db": 43.0,
        "peaks": [(15, 4.0, 10.0)],
    },
    {
        "name": "Main Cafeteria",
        "category": "Cafeteria",
        "description": "Central dining hall",
        "base_db": 50.0,
        "peaks": [(8, 1.5, 14.0), (13, 1.8, 26.0), (20, 1.8, 18.0)],
    },
    {
        "name": "Hostel Common Room",
        "category": "Hostel",
        "description": "Shared television and games room, Block C",
        "base_db": 45.0,
        "peaks": [(8, 2.0, 8.0), (21, 3.0, 18.0)],
    },
    {
        "name": "Main Gate Roadside",
        "category": "Roadside",
        "description": "Pavement beside the main road, outside the gate",
        "base_db": 63.0,
        "peaks": [(9, 2.0, 12.0), (18, 2.0, 14.0)],
    },
    {
        "name": "Sports Ground",
        "category": "Sports Ground",
        "description": "Open ground, athletics track and football pitch",
        "base_db": 46.0,
        "peaks": [(7, 2.0, 12.0), (17, 2.5, 22.0)],
    },
    {
        "name": "Admin Corridor",
        "category": "Other",
        "description": "First floor corridor outside the administration offices",
        "base_db": 41.0,
        "peaks": [(11, 3.0, 8.0)],
    },
]

WEEKEND_ADJUSTMENT_DB = {
    "Library": -4.0,
    "Classroom": -9.0,
    "Computer Lab": -6.0,
    "Cafeteria": -3.0,
    "Hostel": +4.0,
    "Roadside": -6.0,
    "Sports Ground": +5.0,
    "Other": -5.0,
}

MISSING_FRACTION = 0.015
IMPOSSIBLE_FRACTION = 0.005
DUPLICATE_COUNT = 25

IMPOSSIBLE_VALUES = [0.0, -12.4, 15.0, 250.0, 999.9]


def busyness(hour, peaks):
    return sum(
        height * math.exp(-0.5 * ((hour - centre) / width) ** 2)
        for centre, width, height in peaks
    )


def build_rows(rng):
    rows = []
    day_count = (END_DATE - START_DATE).days + 1

    for day_offset in range(day_count):
        current_date = START_DATE + timedelta(days=day_offset)

        is_weekend = current_date.weekday() >= 5

        for location in LOCATIONS:
            weekend_change = (
                WEEKEND_ADJUSTMENT_DB[location["category"]] if is_weekend else 0.0
            )

            for hour in range(FIRST_HOUR, LAST_HOUR + 1):
                level = (
                    location["base_db"]
                    + busyness(hour, location["peaks"])
                    + weekend_change
                    + rng.normal(0.0, MEASUREMENT_SPREAD_DB)
                )
                level = max(level, QUIET_FLOOR_DB)

                rows.append({
                    "location_name": location["name"],
                    "category": location["category"],
                    "description": location["description"],
                    "recorded_date": current_date.isoformat(),
                    "hour": hour,
                    "noise_db": f"{level:.1f}",
                    "source": "synthetic",
                    "notes": "",
                })

    return rows


def spoil_rows(rows, rng):
    row_count = len(rows)
    missing_count = round(row_count * MISSING_FRACTION)
    impossible_count = round(row_count * IMPOSSIBLE_FRACTION)

    chosen = rng.choice(
        row_count,
        size=missing_count + impossible_count,
        replace=False,
    )
    missing_positions = chosen[:missing_count]
    impossible_positions = chosen[missing_count:]

    for position in missing_positions:
        rows[position]["noise_db"] = ""

    for position in impossible_positions:
        rows[position]["noise_db"] = f"{rng.choice(IMPOSSIBLE_VALUES):.1f}"

    untouched = sorted(set(range(row_count)) - set(chosen.tolist()))
    duplicate_positions = rng.choice(
        untouched,
        size=DUPLICATE_COUNT,
        replace=False,
    )

    duplicates = [dict(rows[position]) for position in duplicate_positions]

    report = {
        "clean": row_count - missing_count - impossible_count,
        "missing": missing_count,
        "impossible": impossible_count,
        "duplicated": DUPLICATE_COUNT,
    }
    return rows + duplicates, report


def main():
    rng = np.random.default_rng(config.RANDOM_STATE)

    rows = build_rows(rng)
    generated_count = len(rows)

    rows, report = spoil_rows(rows, rng)

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["location_name", "category", "description", "recorded_date",
                  "hour", "noise_db", "source", "notes"]

    with open(config.DATASET_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    day_count = (END_DATE - START_DATE).days + 1
    hours_per_day = LAST_HOUR - FIRST_HOUR + 1

    print(f"Wrote {config.DATASET_CSV}")
    print()
    print(f"  {len(LOCATIONS)} locations x {day_count} days x {hours_per_day} hours"
          f" = {generated_count} readings generated")
    print(f"  {START_DATE} to {END_DATE}, "
          f"{FIRST_HOUR:02d}:00 to {LAST_HOUR:02d}:00 each day")
    print(f"  random seed {config.RANDOM_STATE}, so this file is reproducible")
    print()
    print("  Deliberately bad rows, for scripts/seed_db.py to deal with:")
    print(f"    {report['missing']:>4} with no reading at all")
    print(f"    {report['impossible']:>4} with an impossible value")
    print(f"    {report['duplicated']:>4} exact duplicates appended at the end")
    print(f"    {report['clean']:>4} usable rows out of {len(rows)} in the file")
    print()
    print("  This data is generated, not measured.")
    print()
    print("Next:  python scripts/seed_db.py")


if __name__ == "__main__":
    main()