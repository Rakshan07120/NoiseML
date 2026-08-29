import os
import sys
import tempfile
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SCRATCH_DATABASE = Path(tempfile.mkdtemp(prefix="noiseml-tests-")) / "test.db"
os.environ["NOISEML_DATABASE"] = str(SCRATCH_DATABASE)

import pytest

import config
from app import app as flask_app
from models import Location, NoiseRecord, db

assert config.DATABASE_PATH == SCRATCH_DATABASE, "tests are not using a scratch database"

SAMPLE_READINGS = [
    ("Quiet Room", date(2026, 7, 6), 9, 40.0, "synthetic"),
    ("Quiet Room", date(2026, 7, 6), 10, 42.0, "synthetic"),
    ("Quiet Room", date(2026, 7, 11), 9, 44.0, "manual"),
    ("Loud Road", date(2026, 7, 6), 9, 60.0, "synthetic"),
    ("Loud Road", date(2026, 7, 6), 10, 70.0, "synthetic"),
    ("Loud Road", date(2026, 7, 6), 11, 66.0, "synthetic"),
    ("Loud Road", date(2026, 7, 11), 9, 80.0, "synthetic"),
]

SAMPLE_LOCATIONS = [
    ("Quiet Room", "Library"),
    ("Loud Road", "Roadside"),
]


@pytest.fixture
def app():
    flask_app.config["TESTING"] = True
    flask_app.config["WTF_CSRF_ENABLED"] = False

    with flask_app.app_context():
        db.create_all()
        yield flask_app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def locations(app):
    for name, category in SAMPLE_LOCATIONS:
        db.session.add(Location(name=name, category=category))
    db.session.commit()
    return {location.name: location.id for location in Location.query.all()}


@pytest.fixture
def readings(locations):
    for name, recorded_date, hour, level, source in SAMPLE_READINGS:
        db.session.add(NoiseRecord(
            location_id=locations[name],
            recorded_date=recorded_date,
            hour=hour,
            noise_db=level,
            source=source,
        ))
    db.session.commit()
    return locations