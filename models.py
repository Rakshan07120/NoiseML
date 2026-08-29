import sqlite3
from datetime import datetime

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import CheckConstraint, event
from sqlalchemy.engine import Engine

import config

db = SQLAlchemy()


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, connection_record):
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


class Location(db.Model):
    __tablename__ = "locations"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False, unique=True)
    category = db.Column(db.String(50), nullable=False)
    description = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.now)

    records = db.relationship(
        "NoiseRecord",
        back_populates="location",
        cascade="all, delete-orphan",
    )

    def __repr__(self):
        return f"<Location {self.id} {self.name!r} ({self.category})>"


class NoiseRecord(db.Model):
    __tablename__ = "noise_records"

    __table_args__ = (
        CheckConstraint(
            f"hour >= {config.MIN_HOUR} AND hour <= {config.MAX_HOUR}",
            name="ck_noise_records_hour",
        ),
        CheckConstraint(
            f"noise_db >= {config.MIN_NOISE_DB} AND noise_db <= {config.MAX_NOISE_DB}",
            name="ck_noise_records_noise_db",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    location_id = db.Column(
        db.Integer,
        db.ForeignKey("locations.id"),
        nullable=False,
        index=True,
    )
    recorded_date = db.Column(db.Date, nullable=False)
    hour = db.Column(db.Integer, nullable=False)
    noise_db = db.Column(db.Float, nullable=False)
    source = db.Column(db.String(20), nullable=False, default="synthetic")
    notes = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.now)

    location = db.relationship("Location", back_populates="records")

    def __repr__(self):
        return (
            f"<NoiseRecord {self.id} loc={self.location_id} "
            f"{self.recorded_date} h={self.hour} {self.noise_db}dB>"
        )


# Day-of-week is derived from recorded_date instead of being stored separately.