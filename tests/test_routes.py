from datetime import date, timedelta

import config
from models import Location, NoiseRecord, db

MONDAY = date(2026, 7, 6)

PAGES = ["/", "/about", "/analysis", "/predict", "/evaluate", "/locations", "/records"]


def test_every_page_loads_on_an_empty_database(client):
    for path in PAGES:
        assert client.get(path).status_code == 200, path


def test_every_page_loads_with_readings(client, readings):
    for path in PAGES:
        assert client.get(path).status_code == 200, path


def test_a_missing_page_gives_404(client):
    assert client.get("/no-such-page").status_code == 404


def test_dashboard_shows_the_summary_figures(client, readings):
    html = client.get("/").get_data(as_text=True)

    assert "Quietest location" in html
    assert "Noisiest location" in html
    assert "Quiet Room" in html and "Loud Road" in html
    assert "42.0 dB average" in html
    assert "69.0 dB average" in html
    assert "synthetic: 6" in html and "manual: 1" in html


def test_dashboard_counts_locations_and_readings(client, readings):
    html = client.get("/").get_data(as_text=True)
    assert ">2</span>" in html
    assert ">7</span>" in html


def test_dashboard_offers_the_loading_commands_when_empty(client):
    html = client.get("/").get_data(as_text=True)
    assert "The database is empty" in html
    assert "scripts/seed_db.py" in html


def test_location_list_shows_each_location_with_its_average(client, readings):
    html = client.get("/locations").get_data(as_text=True)
    assert "Quiet Room" in html
    assert "Loud Road" in html
    assert "69.0" in html


def test_location_can_be_added(client, app):
    response = client.post(
        "/locations/add",
        data={"name": "  New Hall  ", "category": "Library", "description": " quiet "},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert "Location &#39;New Hall&#39; added." in response.get_data(as_text=True)

    location = Location.query.filter_by(name="New Hall").one()
    assert location.category == "Library"
    assert location.description == "quiet"


def test_duplicate_location_name_is_rejected(client, locations):
    response = client.post(
        "/locations/add",
        data={"name": "Quiet Room", "category": "Library", "description": ""},
    )
    assert response.status_code == 200
    assert "A location with this name already exists." in response.get_data(as_text=True)
    assert Location.query.filter_by(name="Quiet Room").count() == 1


def test_location_without_a_name_is_rejected(client, app):
    response = client.post(
        "/locations/add",
        data={"name": "", "category": "Library", "description": ""}
    )
    assert "Please enter a name." in response.get_data(as_text=True)
    assert Location.query.count() == 0


def test_location_can_be_edited(client, locations):
    response = client.post(
        f"/locations/{locations['Quiet Room']}/edit",
        data={"name": "Quiet Room", "category": "Hostel", "description": "moved"},
        follow_redirects=True,
    )
    assert "updated" in response.get_data(as_text=True)

    location = db.session.get(Location, locations["Quiet Room"])
    assert location.category == "Hostel"


def test_deleting_a_location_deletes_its_readings(client, readings):
    response = client.post(
        f"/locations/{readings['Loud Road']}/delete", follow_redirects=True
    )
    assert "Deleted &#39;Loud Road&#39; and 4 reading(s)." in response.get_data(as_text=True)

    assert Location.query.count() == 1
    assert NoiseRecord.query.count() == 3


def test_deleting_a_location_that_is_not_there_gives_404(client, app):
    assert client.post("/locations/999/delete").status_code == 404


def test_record_can_be_added(client, locations):
    response = client.post(
        "/records/add",
        data={
            "location_id": locations["Quiet Room"],
            "recorded_date": "2026-07-06",
            "hour": 14,
            "noise_db": 47.5,
            "source": "manual",
            "notes": "",
        },
        follow_redirects=True,
    )
    assert "Noise record added." in response.get_data(as_text=True)

    record = NoiseRecord.query.one()
    assert (record.hour, record.noise_db, record.source) == (14, 47.5, "manual")
    assert record.notes is None


def test_midnight_is_accepted(client, locations):
    client.post(
        "/records/add",
        data={
            "location_id": locations["Quiet Room"],
            "recorded_date": "2026-07-06",
            "hour": 0,
            "noise_db": 33.0,
            "source": "manual",
            "notes": "",
        },
        follow_redirects=True,
    )
    assert NoiseRecord.query.one().hour == 0


def test_an_impossible_hour_is_rejected(client, locations):
    response = client.post(
        "/records/add",
        data={
            "location_id": locations["Quiet Room"],
            "recorded_date": "2026-07-06",
            "hour": 99,
            "noise_db": 45.0,
            "source": "manual",
            "notes": "",
        },
    )
    assert response.status_code == 200
    assert NoiseRecord.query.count() == 0


def test_an_impossible_level_is_rejected(client, locations):
    response = client.post(
        "/records/add",
        data={
            "location_id": locations["Quiet Room"],
            "recorded_date": "2026-07-06",
            "hour": 9,
            "noise_db": 250.0,
            "source": "manual",
            "notes": "",
        },
    )
    assert response.status_code == 200
    assert NoiseRecord.query.count() == 0


def test_a_future_reading_is_rejected(client, locations):
    response = client.post(
        "/records/add",
        data={
            "location_id": locations["Quiet Room"],
            "recorded_date": str(date.today() + timedelta(days=1)),
            "hour": 9,
            "noise_db": 45.0,
            "source": "manual",
            "notes": "",
        },
    )
    assert "A measured reading cannot have a future date." in response.get_data(as_text=True)
    assert NoiseRecord.query.count() == 0


def test_adding_a_record_with_no_locations_sends_you_to_add_one(client, app):
    response = client.get("/records/add", follow_redirects=True)
    assert "Add at least one location" in response.get_data(as_text=True)
    assert "Add location" in response.get_data(as_text=True)


def test_record_can_be_edited(client, readings):
    record = NoiseRecord.query.filter_by(noise_db=40.0).one()
    response = client.post(
        f"/records/{record.id}/edit",
        data={
            "location_id": record.location_id,
            "recorded_date": "2026-07-06",
            "hour": 9,
            "noise_db": 41.0,
            "source": "sensor",
            "notes": "corrected",
        },
        follow_redirects=True,
    )
    assert "updated" in response.get_data(as_text=True)

    record = db.session.get(NoiseRecord, record.id)
    assert (record.noise_db, record.source, record.notes) == (41.0, "sensor", "corrected")


def test_record_can_be_deleted(client, readings):
    record = NoiseRecord.query.first()
    response = client.post(f"/records/{record.id}/delete", follow_redirects=True)
    assert "deleted" in response.get_data(as_text=True)
    assert NoiseRecord.query.count() == 6


def test_deleting_a_record_keeps_you_on_the_filtered_list(client, readings):
    record = NoiseRecord.query.filter_by(noise_db=80.0).one()
    location_id = readings["Loud Road"]

    response = client.post(
        f"/records/{record.id}/delete", data={"location": str(location_id)}
    )
    assert response.status_code == 302
    assert f"location={location_id}" in response.headers["Location"]


def test_a_missing_record_gives_404(client, app):
    assert client.get("/records/999/edit").status_code == 404


def test_records_can_be_filtered_by_location(client, readings):
    html = client.get(
        f"/records?location={readings['Quiet Room']}"
    ).get_data(as_text=True)
    assert "40.0" in html
    assert "80.0" not in html


def test_pagination_splits_a_long_list(client, locations):
    per_page = config.RECORDS_PER_PAGE

    for index in range(per_page + 1):
        db.session.add(NoiseRecord(
            location_id=locations["Quiet Room"],
            recorded_date=MONDAY,
            hour=index % 24,
            noise_db=40.0 + index,
            source="synthetic",
        ))

    db.session.commit()

    first = client.get("/records").get_data(as_text=True)
    assert "page=2" in first

    second = client.get("/records?page=2")
    assert second.status_code == 200


def test_a_page_beyond_the_end_is_empty_rather_than_404(client, readings):
    assert client.get("/records?page=99").status_code == 200


def test_pages_quote_the_configured_threshold(client, readings):
    threshold = f"{config.STUDY_NOISE_THRESHOLD_DB:g}"

    for path in ["/", "/about", "/analysis", "/predict"]:
        assert threshold in client.get(path).get_data(as_text=True), path


def test_changing_the_threshold_changes_the_pages(client, readings, monkeypatch):
    monkeypatch.setattr(config, "STUDY_NOISE_THRESHOLD_DB", 65.0)

    html = client.get("/").get_data(as_text=True)
    assert "65" in html
    assert "Study threshold (dB)" in html


def test_the_about_page_says_the_data_is_synthetic(client):
    html = client.get("/about").get_data(as_text=True)
    assert "synthetic" in html
    assert "not</em> measured with a sound-level meter" in html