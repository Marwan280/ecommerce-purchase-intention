"""Flask entry point for session validation and model scoring."""

import pickle

from flask import Flask, render_template, request

from src.config import load_config, repo_path
from src.data import CATEGORY_CODES, CHOICES, COUNTS, RATES, SESSION_COLUMNS, session_frame
from src.predict import load_pipeline, predict_purchase
from src.segmentation import assign_segment


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

FIELD_GROUPS = {
    "Page activity": {
        "Administrative": "Administrative pages",
        "Administrative_Duration": "Administrative duration",
        "Informational": "Information pages",
        "Informational_Duration": "Information duration",
        "ProductRelated": "Product pages",
        "ProductRelated_Duration": "Product duration",
    },
    "Session metrics": {
        "BounceRates": "Bounce rate",
        "ExitRates": "Exit rate",
        "SpecialDay": "Special day proximity",
    },
    "Visit context": {
        "Month": "Month",
        "VisitorType": "Visitor type",
        "Weekend": "Day type",
    },
    "Device and acquisition": {
        "OperatingSystems": "Operating system code",
        "Browser": "Browser code",
        "Region": "Region code",
        "TrafficType": "Traffic source code",
    },
}
FORM_CHOICES = {
    "Month": {month: month for month in CHOICES["Month"]},
    "VisitorType": {value: value.replace("_", " ") for value in CHOICES["VisitorType"]},
    "Weekend": {"false": "Weekday", "true": "Weekend"},
}


def parse_session(values):
    """Convert browser-submitted strings into the types expected by session_frame."""
    session = {}
    for column in SESSION_COLUMNS:
        raw_value = values.get(column, "")
        try:
            if column in FORM_CHOICES:
                if raw_value not in FORM_CHOICES[column]:
                    raise ValueError
                session[column] = raw_value == "true" if column == "Weekend" else raw_value
            elif column in COUNTS or column in CATEGORY_CODES:
                session[column] = int(raw_value)
            else:
                session[column] = float(raw_value)
        except ValueError as exc:
            label = next(fields[column] for fields in FIELD_GROUPS.values() if column in fields)
            raise ValueError(f"Enter a valid value for {label.lower()}.") from exc

    session_frame(session)
    return session


@app.route("/", methods=["GET", "POST"])
def index():
    artifacts = load_config()["artifacts"]
    purchase_path = repo_path(artifacts["purchase_pipeline"])
    segment_path = repo_path(artifacts["segment_pipeline"])
    ready = purchase_path.is_file() and segment_path.is_file()
    values = {
        column: next(iter(FORM_CHOICES[column])) if column in FORM_CHOICES
        else "1" if column in CATEGORY_CODES else "0"
        for column in SESSION_COLUMNS
    }
    result = None
    message = None
    error = None
    status = 200

    if request.method == "POST":
        values = request.form
        try:
            session = parse_session(values)
        except ValueError as exc:
            error = str(exc)
            status = 400
        else:
            if ready:
                try:
                    probability = predict_purchase(load_pipeline(purchase_path), session)
                    segment = assign_segment(load_pipeline(segment_path), session)
                    result = {"probability": f"{probability:.1%}", "segment": segment}
                except (
                    OSError, pickle.UnpicklingError, EOFError, ImportError,
                    AttributeError, TypeError, ValueError,
                ):
                    app.logger.exception("Session scoring failed")
                    error = "Scoring is temporarily unavailable. The fitted pipelines could not score this session."
                    status = 503
            else:
                message = "Session inputs are valid. Purchase and segment scoring are waiting for the fitted pipelines."

    return render_template(
        "index.html",
        groups=FIELD_GROUPS,
        choices=FORM_CHOICES,
        integer_columns=COUNTS + CATEGORY_CODES,
        category_codes=CATEGORY_CODES,
        rate_columns=RATES,
        values=values,
        ready=ready,
        result=result,
        message=message,
        error=error,
    ), status
