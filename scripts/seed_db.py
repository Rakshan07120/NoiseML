import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from app import app
from models import Location, NoiseRecord, db


def load_and_clean():
    frame = pd.read_csv(config.DATASET_CSV)
    report = {"read": len(frame)}

    before = len(frame)
    frame = frame.drop_duplicates(keep="first")
    report["duplicates"] = before - len(frame)

    frame["recorded_date"] = pd.to_datetime(frame["recorded_date"], errors="coerce")
    frame["noise_db"] = pd.to_numeric(frame["noise_db"], errors="coerce")
    frame["hour"] = pd.to_numeric(frame["hour"], errors="coerce")

    before = len(frame)
    frame = frame.dropna(subset=["location_name", "recorded_date", "hour", "noise_db"])
    report["blank"] = before - len(frame)

    before = len(frame)
    frame = frame[
        frame["noise_db"].between(config.MIN_NOISE_DB, config.MAX_NOISE_DB)
    ]
    report["out_of_range_level"] = before - len(frame)

    before = len(frame)
    frame = frame[frame["hour"].between(config.MIN_HOUR, config.MAX_HOUR)]
    report["out_of_range_hour"] = before - len(frame)

    frame["hour"] = frame["hour"].astype(int)
    report["kept"] = len(frame)
    return frame, report


def insert(frame):
    location_details = (
        frame[["location_name", "category", "description"]]
        .drop_duplicates(subset=["location_name"])
        .sort_values("location_name")
    )

    id_for_name = {}
    for row in location_details.itertuples(index=False):
        description = row.description if isinstance(row.description, str) else None
        location = Location(
            name=row.location_name,
            category=row.category,
            description=description,
        )
        db.session.add(location)
        db.session.flush()
        id_for_name[row.location_name] = location.id

    records = [
        NoiseRecord(
            location_id=id_for_name[row.location_name],
            recorded_date=row.recorded_date.date(),
            hour=row.hour,
            noise_db=float(row.noise_db),
            source=row.source if isinstance(row.source, str) else "synthetic",
            notes=row.notes if isinstance(row.notes, str) else None,
        )
        for row in frame.itertuples(index=False)
    ]

    db.session.add_all(records)
    db.session.commit()

    return len(id_for_name), len(records)


def main():
    force = "--force" in sys.argv

    if not config.DATASET_CSV.exists():
        print(f"{config.DATASET_CSV} does not exist.")
        print("Run this first:  python data/generate_dataset.py")
        return 1

    with app.app_context():
        existing_locations = Location.query.count()
        existing_records = NoiseRecord.query.count()

        if existing_locations or existing_records:
            if not force:
                print(f"The database already holds {existing_locations} location(s) "
                      f"and {existing_records} reading(s).")
                print("Loading on top of that would duplicate everything. Either:")
                print("  python scripts/reset_db.py       # empty it first")
                print("  python scripts/seed_db.py --force  # replace what is there")
                return 1

            for location in Location.query.all():
                db.session.delete(location)
            db.session.commit()

            print(f"Removed {existing_locations} existing location(s) "
                  f"and {existing_records} reading(s).\n")

        frame, report = load_and_clean()
        location_count, record_count = insert(frame)

    dropped = report["read"] - report["kept"]

    print(f"Read {report['read']} rows from {config.DATASET_CSV}")
    print()
    print(f"  dropped {dropped} row(s):")
    print(f"    {report['duplicates']:>4} exact duplicate(s)")
    print(f"    {report['blank']:>4} with a blank reading, date or hour")
    print(f"    {report['out_of_range_level']:>4} with a level outside "
          f"{config.MIN_NOISE_DB:g}-{config.MAX_NOISE_DB:g} dB")
    print(f"    {report['out_of_range_hour']:>4} with an hour outside "
          f"{config.MIN_HOUR}-{config.MAX_HOUR}")
    print()
    print(f"  inserted {location_count} location(s) and {record_count} reading(s)")
    print()
    print("  All of these readings are generated, not measured. They are stored")
    print("  with source='synthetic' so they stay distinguishable from real ones.")
    print()
    print("Next:  python app.py     and look at the dashboard")
    return 0


if __name__ == "__main__":
    sys.exit(main())