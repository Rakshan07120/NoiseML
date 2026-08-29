from datetime import date

from flask_wtf import FlaskForm
from wtforms import DateField, FloatField, IntegerField, SelectField, StringField
from wtforms.validators import InputRequired, Length, NumberRange, Optional, ValidationError

import config
from models import Location


class LocationForm(FlaskForm):

    name = StringField(
        "Location name",
        validators=[InputRequired(message="Please enter a name."), Length(max=100)],
    )
    category = SelectField(
        "Category",
        choices=[(c, c) for c in config.LOCATION_CATEGORIES],
        validators=[InputRequired()],
    )
    description = StringField(
        "Description (optional)",
        validators=[Optional(), Length(max=255)],
    )

    def __init__(self, *args, original_name=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.original_name = original_name

    def validate_name(self, field):
        new_name = (field.data or "").strip()
        if new_name and new_name == (self.original_name or ""):
            return
        if Location.query.filter_by(name=new_name).first():
            raise ValidationError("A location with this name already exists.")


class NoiseRecordForm(FlaskForm):

    location_id = SelectField("Location", coerce=int, validators=[InputRequired()])

    recorded_date = DateField("Date", validators=[InputRequired()])

    hour = IntegerField(
        f"Hour of day ({config.MIN_HOUR}-{config.MAX_HOUR})",
        validators=[
            InputRequired(message="Please enter an hour between 0 and 23."),
            NumberRange(min=config.MIN_HOUR, max=config.MAX_HOUR),
        ],
    )

    noise_db = FloatField(
        "Noise level (dB)",
        validators=[
            InputRequired(message="Please enter a noise level."),
            NumberRange(min=config.MIN_NOISE_DB, max=config.MAX_NOISE_DB),
        ],
    )

    source = SelectField(
        "Source",
        choices=[(s, s) for s in config.NOISE_SOURCES],
        validators=[InputRequired()],
    )

    notes = StringField(
        "Notes (optional)",
        validators=[Optional(), Length(max=255)],
    )

    def validate_recorded_date(self, field):
        if field.data and field.data > date.today():
            raise ValidationError("A measured reading cannot have a future date.")


class PredictionForm(FlaskForm):

    location_id = SelectField("Location", coerce=int, validators=[InputRequired()])

    target_date = DateField("Date", validators=[InputRequired()])

    hour = IntegerField(
        f"Hour of day ({config.MIN_HOUR}-{config.MAX_HOUR})",
        validators=[
            InputRequired(message="Please enter an hour between 0 and 23."),
            NumberRange(min=config.MIN_HOUR, max=config.MAX_HOUR),
        ],
    )