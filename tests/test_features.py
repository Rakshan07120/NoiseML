from datetime import date

import pytest

import config
from ml.features import (DAY_NAMES, FEATURE_COLUMNS, TARGET_COLUMN,
                         build_preprocessor, day_of_week, load_training_frame,
                         single_row)
from models import Location, NoiseRecord, db
from scripts.seed_db import insert, load_and_clean

MONDAY = date(2026, 7, 6)
SATURDAY = date(2026, 7, 11)


def test_day_of_week_names_known_dates():
    assert day_of_week(MONDAY) == "Monday"
    assert day_of_week(SATURDAY) == "Saturday"


def test_day_of_week_agrees_with_the_calendar_all_week():
    for offset in range(7):
        a_date = date(2026, 7, 6 + offset)
        assert day_of_week(a_date) == DAY_NAMES[a_date.weekday()]


def test_training_frame_is_empty_when_there_are_no_readings(app):
    assert load_training_frame().empty


def test_training_frame_has_only_the_features_and_the_target(readings):
    frame = load_training_frame()
    assert list(frame.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert "recorded_date" not in frame.columns


def test_training_frame_keeps_every_usable_reading(readings):
    assert len(load_training_frame()) == 7


def test_training_frame_derives_the_day_of_the_week(readings):
    counts = load_training_frame()["day_of_week"].value_counts()
    assert counts["Monday"] == 5
    assert counts["Saturday"] == 2


def test_training_frame_gives_the_hour_as_a_whole_number(readings):
    assert load_training_frame()["hour"].dtype == int


def test_single_row_matches_the_training_columns():
    row = single_row("Quiet Room", MONDAY, 9)
    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1


def test_single_row_fills_in_the_three_features():
    row = single_row("Quiet Room", SATURDAY, 14).iloc[0]
    assert row["location"] == "Quiet Room"
    assert row["hour"] == 14
    assert row["day_of_week"] == "Saturday"


def test_single_row_converts_the_hour_from_a_string():
    assert single_row("Quiet Room", MONDAY, "14").iloc[0]["hour"] == 14


def test_encoder_sets_one_column_per_feature_for_a_known_row(readings):
    encoder = build_preprocessor().fit(load_training_frame()[FEATURE_COLUMNS])
    encoded = encoder.transform(single_row("Quiet Room", MONDAY, 9))
    assert encoded.sum() == 3


def test_encoder_zeroes_an_unknown_location_instead_of_failing(readings):
    encoder = build_preprocessor().fit(load_training_frame()[FEATURE_COLUMNS])
    encoded = encoder.transform(single_row("Somewhere New", MONDAY, 9))
    assert encoded.sum() == 2


def test_encoder_zeroes_an_unknown_hour_instead_of_failing(readings):
    encoder = build_preprocessor().fit(load_training_frame()[FEATURE_COLUMNS])
    encoded = encoder.transform(single_row("Quiet Room", MONDAY, 3))
    assert encoded.sum() == 2


MESSY_CSV = """location_name,category,description,recorded_date,hour,noise_db,source,notes
Quiet Room,Library,Reading room,2026-07-06,9,40.0,synthetic,
Quiet Room,Library,Reading room,2026-07-06,9,40.0,synthetic,
Quiet Room,Library,Reading room,2026-07-06,10,,synthetic,blank level
Quiet Room,Library,Reading room,2026-07-06,,45.0,synthetic,blank hour
Quiet Room,Library,Reading room,2026-07-06,11,250.0,synthetic,impossible level
Quiet Room,Library,Reading room,2026-07-06,99,45.0,synthetic,impossible hour
Loud Road,Roadside,Main gate,2026-07-06,9,70.0,synthetic,
"""


@pytest.fixture
def messy_csv(tmp_path, monkeypatch):
    path = tmp_path / "messy.csv"
    path.write_text(MESSY_CSV)
    monkeypatch.setattr(config, "DATASET_CSV", path)
    return path


def test_cleaning_counts_every_reason_a_row_was_dropped(messy_csv):
    frame, report = load_and_clean()

    assert report["read"] == 7
    assert report["duplicates"] == 1
    assert report["blank"] == 2
    assert report["out_of_range_level"] == 1
    assert report["out_of_range_hour"] == 1
    assert report["kept"] == 2
    assert len(frame) == 2


def test_cleaning_keeps_the_rows_that_are_usable(messy_csv):
    frame, _ = load_and_clean()
    assert sorted(frame["noise_db"]) == [40.0, 70.0]
    assert frame["hour"].dtype == int


def test_seeding_stores_each_location_once(app, messy_csv):
    frame, _ = load_and_clean()
    location_count, record_count = insert(frame)

    assert (location_count, record_count) == (2, 2)
    assert Location.query.count() == 2
    assert NoiseRecord.query.count() == 2
    assert NoiseRecord.query.first().location.name in {"Quiet Room", "Loud Road"}


def test_the_table_rejects_an_impossible_hour(locations):
    db.session.add(NoiseRecord(
        location_id=locations["Quiet Room"],
        recorded_date=MONDAY, hour=99, noise_db=45.0, source="manual",
    ))
    with pytest.raises(Exception):
        db.session.commit()
    db.session.rollback()


def test_the_table_rejects_an_impossible_level(locations):
    db.session.add(NoiseRecord(
        location_id=locations["Quiet Room"],
        recorded_date=MONDAY, hour=9, noise_db=250.0, source="manual",
    ))
    with pytest.raises(Exception):
        db.session.commit()
    db.session.rollback()