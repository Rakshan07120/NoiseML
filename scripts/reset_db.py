import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from app import app
from models import db, Location, NoiseRecord


def main():
    force = "--force" in sys.argv

    with app.app_context():
        if config.DATABASE_PATH.exists() and not force:
            try:
                n_locations = Location.query.count()
                n_records = NoiseRecord.query.count()
            except Exception:
                n_locations = n_records = 0

            if n_locations or n_records:
                print(f"{config.DATABASE_PATH} currently holds "
                      f"{n_locations} location(s) and {n_records} noise record(s).")
                answer = input("Delete all of it and recreate empty tables? [y/N] ")
                if answer.strip().lower() not in ("y", "yes"):
                    print("Cancelled. Nothing was changed.")
                    return

        db.drop_all()
        db.create_all()

        print(f"Database ready:  {config.DATABASE_PATH}")
        print(f"Tables created:  {', '.join(sorted(db.metadata.tables))}")
        print(f"Rows:            {Location.query.count()} locations, "
              f"{NoiseRecord.query.count()} noise records")


if __name__ == "__main__":
    main()