from datetime import date

from flask import Flask, flash, redirect, render_template, request, url_for
from flask_wtf import CSRFProtect
from sqlalchemy import func

import config
from analysis import analyse
from forms import LocationForm, NoiseRecordForm, PredictionForm
from ml.predict import (best_model_summary, load_metrics, model_ready,
                        predict_noise, training_coverage)
from models import Location, NoiseRecord, db
from suitability import is_suitable

app = Flask(__name__)

app.config.from_object(config)

config.INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
db.init_app(app)

CSRFProtect(app)


@app.context_processor
def inject_shared_values():
    return {
        "threshold": config.STUDY_NOISE_THRESHOLD_DB,
        "threshold_text": f"{config.STUDY_NOISE_THRESHOLD_DB:g}",
        "today": date.today(),
        "is_suitable": is_suitable,
    }


def existing_charts():
    if not config.CHARTS_DIR.exists():
        return set()
    return {path.name for path in config.CHARTS_DIR.glob("*.png")}


def dashboard_stats():
    average_db = db.session.query(func.avg(NoiseRecord.noise_db)).scalar()
    avg_db = func.avg(NoiseRecord.noise_db).label("avg_db")
    by_location = (
        db.session.query(Location.name, avg_db)
        .join(NoiseRecord, NoiseRecord.location_id == Location.id)
        .group_by(Location.id)
        .order_by(avg_db)
        .all()
    )
    by_source = (
        db.session.query(NoiseRecord.source, func.count(NoiseRecord.id))
        .group_by(NoiseRecord.source)
        .order_by(NoiseRecord.source)
        .all()
    )
    return {
        "location_count": Location.query.count(),
        "record_count": NoiseRecord.query.count(),
        "average_db": average_db,
        "quietest": {"name": by_location[0][0], "avg_db": by_location[0][1]} if by_location else None,
        "noisiest": {"name": by_location[-1][0], "avg_db": by_location[-1][1]} if by_location else None,
        "by_source": by_source,
    }


@app.route("/")
def index():
    return render_template("index.html", stats=dashboard_stats(),
                           charts=existing_charts())


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/analysis")
def analysis():
    return render_template("analysis.html", analysis=analyse(),
                           charts=existing_charts())


@app.route("/predict", methods=["GET", "POST"])
def predict():
    locations = Location.query.order_by(Location.name).all()
    form = PredictionForm(target_date=date.today())
    form.location_id.choices = [(loc.id, loc.name) for loc in locations]
    result = None
    if locations and model_ready() and form.validate_on_submit():
        location = db.get_or_404(Location, form.location_id.data)
        result = predict_noise(location.name, form.target_date.data, form.hour.data)
    return render_template(
        "predict.html",
        form=form,
        result=result,
        ready=model_ready(),
        have_locations=bool(locations),
        coverage=training_coverage(),
        best=best_model_summary(),
    )


@app.route("/evaluate")
def evaluate():
    return render_template(
        "evaluate.html",
        report=load_metrics(),
        chart_exists=(config.CHARTS_DIR / "actual_vs_predicted.png").exists(),
    )


@app.route("/locations")
def locations_list():
    rows = (
        db.session.query(
            Location,
            func.count(NoiseRecord.id),
            func.avg(NoiseRecord.noise_db),
        )
        .outerjoin(NoiseRecord, NoiseRecord.location_id == Location.id)
        .group_by(Location.id)
        .order_by(Location.name)
        .all()
    )
    return render_template("locations.html", rows=rows)


@app.route("/locations/add", methods=["GET", "POST"])
def location_add():
    form = LocationForm()
    if form.validate_on_submit():
        location = Location(
            name=form.name.data.strip(),
            category=form.category.data,
            description=(form.description.data or "").strip() or None,
        )
        db.session.add(location)
        db.session.commit()
        flash(f"Location '{location.name}' added.", "success")
        return redirect(url_for("locations_list"))
    return render_template("location_form.html", form=form, heading="Add location")


@app.route("/locations/<int:location_id>/edit", methods=["GET", "POST"])
def location_edit(location_id):
    location = db.get_or_404(Location, location_id)
    form = LocationForm(obj=location, original_name=location.name)
    if form.validate_on_submit():
        location.name = form.name.data.strip()
        location.category = form.category.data
        location.description = (form.description.data or "").strip() or None
        db.session.commit()
        flash(f"Location '{location.name}' updated.", "success")
        return redirect(url_for("locations_list"))
    return render_template(
        "location_form.html", form=form, heading=f"Edit '{location.name}'", location=location
    )


@app.route("/locations/<int:location_id>/delete", methods=["POST"])
def location_delete(location_id):
    location = db.get_or_404(Location, location_id)
    name = location.name
    reading_count = len(location.records)
    db.session.delete(location)
    db.session.commit()
    flash(f"Deleted '{name}' and {reading_count} reading(s).", "success")
    return redirect(url_for("locations_list"))


@app.route("/records")
def records_list():
    location_id = request.args.get("location", type=int)
    page = request.args.get("page", 1, type=int)
    query = NoiseRecord.query
    if location_id:
        query = query.filter_by(location_id=location_id)
    query = query.order_by(
        NoiseRecord.recorded_date.desc(),
        NoiseRecord.hour.desc(),
        NoiseRecord.id.desc(),
    )
    pagination = query.paginate(
        page=page, per_page=config.RECORDS_PER_PAGE, error_out=False
    )
    return render_template(
        "records_list.html",
        pagination=pagination,
        locations=Location.query.order_by(Location.name).all(),
        selected_location_id=location_id,
    )


@app.route("/records/add", methods=["GET", "POST"])
def record_add():
    locations = Location.query.order_by(Location.name).all()
    if not locations:
        flash("Add at least one location before recording noise levels.", "error")
        return redirect(url_for("location_add"))
    form = NoiseRecordForm(recorded_date=date.today(), source="manual")
    form.location_id.choices = [(loc.id, loc.name) for loc in locations]
    if form.validate_on_submit():
        record = NoiseRecord(
            location_id=form.location_id.data,
            recorded_date=form.recorded_date.data,
            hour=form.hour.data,
            noise_db=form.noise_db.data,
            source=form.source.data,
            notes=(form.notes.data or "").strip() or None,
        )
        db.session.add(record)
        db.session.commit()
        flash("Noise record added.", "success")
        return redirect(url_for("records_list"))
    return render_template("record_form.html", form=form, heading="Add noise record", mic_calibration_offset=config.MIC_CALIBRATION_OFFSET_DB)


@app.route("/records/<int:record_id>/edit", methods=["GET", "POST"])
def record_edit(record_id):
    record = db.get_or_404(NoiseRecord, record_id)
    form = NoiseRecordForm(obj=record)
    form.location_id.choices = [
        (loc.id, loc.name) for loc in Location.query.order_by(Location.name).all()
    ]
    if form.validate_on_submit():
        record.location_id = form.location_id.data
        record.recorded_date = form.recorded_date.data
        record.hour = form.hour.data
        record.noise_db = form.noise_db.data
        record.source = form.source.data
        record.notes = (form.notes.data or "").strip() or None
        db.session.commit()
        flash(f"Record #{record.id} updated.", "success")
        return redirect(url_for("records_list"))
    return render_template(
        "record_form.html", form=form, heading=f"Edit record #{record.id}", record=record,
        mic_calibration_offset=config.MIC_CALIBRATION_OFFSET_DB
    )


@app.route("/records/<int:record_id>/delete", methods=["POST"])
def record_delete(record_id):
    record = db.get_or_404(NoiseRecord, record_id)
    db.session.delete(record)
    db.session.commit()
    flash(f"Record #{record_id} deleted.", "success")
    return redirect(url_for("records_list", location=request.form.get("location") or None))


if __name__ == "__main__":
    app.run(debug=True)