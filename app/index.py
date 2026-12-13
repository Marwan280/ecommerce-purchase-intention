"""Flask entry point for session validation and model scoring."""

import json
import pickle
from pathlib import Path

from flask import Flask, abort, render_template, request, send_file
from werkzeug.datastructures import MultiDict

from app.scoring import open_scoring_model, scoring_artifact
from src.bonus.assistant import (
    EXAMPLE_QUESTIONS, MAX_QUESTION_LENGTH, SOURCES, answer_question, load_evidence,
)
from src.bonus.what_if import compare_sessions
from src.config import load_config, repo_path
from src.data import (
    CATEGORY_CODES, CHOICES, COUNTS, MAX_SESSION_NUMBER, RATES, SESSION_COLUMNS, SessionFieldError,
    session_frame,
)
from src.predict import predict_purchase
from src.segmentation import assign_segment


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

PAGE_TYPES = {
    "Administrative": "Administrative",
    "Informational": "Information",
    "ProductRelated": "Product",
}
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
FIELD_LABELS = {column: label for fields in FIELD_GROUPS.values() for column, label in fields.items()}
FORM_CHOICES = {
    "Month": {month: month for month in CHOICES["Month"]},
    "VisitorType": {value: value.replace("_", " ") for value in CHOICES["VisitorType"]},
    "Weekend": {"false": "Weekday", "true": "Weekend"},
}
INTEGER_COLUMNS = COUNTS + CATEGORY_CODES
SCORERS = {
    "probability": ("purchase_pipeline", predict_purchase),
    "segment": ("segment_pipeline", assign_segment),
}
SCORING_ERRORS = (
    OSError, pickle.UnpicklingError, EOFError, ImportError, AttributeError,
    KeyError, OverflowError, TypeError, ValueError,
)
WHAT_IF_FIELDS = (
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "VisitorType", "Weekend",
)
SCENARIOS = {
    "product-browsing": (
        "More product browsing", {"ProductRelated": "30", "ProductRelated_Duration": "900"},
    ),
    "lower-exits": ("Lower bounce and exit rates", {"BounceRates": "0.005", "ExitRates": "0.015"}),
    "new-visitor": ("New visitor", {"VisitorType": "New_Visitor"}),
}


def parse_session(values: MultiDict[str, str]) -> dict[str, object]:
    """Convert browser fields to native values and apply the shared session contract."""
    if set(values).difference(SESSION_COLUMNS):
        raise ValueError("The form contains unexpected fields. Reload it and try again.")

    session = {}
    for column in SESSION_COLUMNS:
        submitted = values.getlist(column)
        if len(submitted) != 1 or not submitted[0].strip():
            raise SessionFieldError(column, "requires one value.")

        raw_value = submitted[0].strip()
        if column in FORM_CHOICES:
            if raw_value not in FORM_CHOICES[column]:
                raise SessionFieldError(column, "must be selected from the list.")
            session[column] = raw_value == "true" if column == "Weekend" else raw_value
            continue

        try:
            session[column] = int(raw_value) if column in INTEGER_COLUMNS else float(raw_value)
        except ValueError as exc:
            kind = "a whole number" if column in INTEGER_COLUMNS else "a number"
            raise SessionFieldError(column, f"must be entered as {kind}.") from exc

    session_frame(session)
    return session


def example_form_values() -> dict[str, str]:
    example = json.loads(Path(__file__).with_name("example_session.json").read_text(encoding="utf-8"))
    return {
        column: str(value).lower() if column == "Weekend" else str(value)
        for column, value in example.items()
    }


def session_activity(session: dict[str, object]) -> dict[str, list[dict]]:
    """Summarize the submitted session in two views with independent scales."""
    views = {}
    for title, suffix in (("Pages visited", ""), ("Time spent", "_Duration")):
        values = [session[column + suffix] for column in PAGE_TYPES]
        maximum = max(values)
        views[title] = [
            {
                "label": label,
                "value": f"{value:,.2f}".rstrip("0").rstrip(".") if suffix else f"{value:,}",
                "width": round(value / maximum * 100, 2) if maximum else 0,
            }
            for label, value in zip(PAGE_TYPES.values(), values, strict=True)
        ]
    return views


@app.route("/", methods=["GET", "POST"])
def index():
    artifacts = load_config()["artifacts"]
    model_paths = {
        name: scoring_artifact(artifacts[artifact])
        for name, (artifact, _) in SCORERS.items()
    }
    available = {name for name, path in model_paths.items() if path.is_file()}
    sample = request.method == "GET" and request.args.get("example") == "1"
    values = example_form_values() if sample else {}
    results = {}
    purchase_cutoff = None
    purchase_prediction = None
    segment_profile = None
    segment_profiles = []
    model_errors = set()
    activity = None
    field_error = None
    form_error = None
    status = 200

    if request.method == "POST":
        values = request.form
        try:
            session = parse_session(values)
        except SessionFieldError as exc:
            field_error = exc.column
            form_error = f"The {FIELD_LABELS[field_error].lower()} field {exc.detail}"
            status = 400
        except ValueError as exc:
            form_error = str(exc)
            status = 400
        else:
            activity = session_activity(session)
            for name in available:
                _, score = SCORERS[name]
                try:
                    pipeline, metadata = open_scoring_model(name, model_paths[name])
                    value = score(pipeline, session)
                    if name == "probability":
                        if metadata is not None:
                            purchase_cutoff = metadata["threshold"]
                            purchase_prediction = value >= purchase_cutoff
                        results[name] = f"{value:.1%}"
                    else:
                        if metadata is not None:
                            profiles = metadata["clusters"]
                            segment_profile = profiles[str(value)]
                            segment_profiles = sorted(profiles.values(), key=lambda row: row["cluster"])
                        results[name] = value
                except SCORING_ERRORS:
                    app.logger.exception("%s pipeline could not score the session", name)
                    model_errors.add(name)
            if model_errors and not results:
                status = 503

    return render_template(
        "index.html",
        groups=FIELD_GROUPS,
        labels=FIELD_LABELS,
        choices=FORM_CHOICES,
        integer_columns=INTEGER_COLUMNS,
        category_codes=CATEGORY_CODES,
        rate_columns=RATES,
        max_session_number=MAX_SESSION_NUMBER,
        values=values,
        sample=sample,
        available=available,
        results=results,
        purchase_cutoff=purchase_cutoff,
        purchase_prediction=purchase_prediction,
        segment_profile=segment_profile,
        segment_profiles=segment_profiles,
        model_errors=model_errors,
        activity=activity,
        field_error=field_error,
        form_error=form_error,
    ), status


@app.route("/assistant", methods=["GET", "POST"])
def assistant():
    question = ""
    answer = None
    question_error = None
    if request.method == "POST":
        questions = request.form.getlist("question")
        if len(questions) != 1 or not questions[0].strip():
            question_error = "Enter one question about the project."
        elif len(questions[0]) > MAX_QUESTION_LENGTH:
            question_error = f"Use {MAX_QUESTION_LENGTH} characters or fewer."
        else:
            question = questions[0].strip()
            answer = answer_question(question, load_evidence())

    return render_template(
        "assistant.html", question=question, answer=answer, question_error=question_error,
        examples=EXAMPLE_QUESTIONS, max_length=MAX_QUESTION_LENGTH, sources=SOURCES,
    ), 400 if question_error else 200


@app.get("/assistant/evidence/<source_id>")
def assistant_evidence(source_id):
    if source_id not in SOURCES:
        abort(404)
    path = repo_path(SOURCES[source_id][1])
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="text/plain; charset=utf-8")


@app.route("/what-if", methods=["GET", "POST"])
def what_if():
    model_path = scoring_artifact(load_config()["artifacts"]["purchase_pipeline"])
    model_available = model_path.is_file()
    original = example_form_values()
    values = {column: original[column] for column in WHAT_IF_FIELDS}
    result = None
    error = None
    status = 200

    if request.method == "GET":
        scenario = SCENARIOS.get(request.args.get("scenario"))
        if scenario:
            values.update(scenario[1])
    else:
        form = request.form
        submitted_original = MultiDict(
            (field.removeprefix("original."), value)
            for field, value in form.items(multi=True) if field.startswith("original.")
        )
        try:
            if submitted_original:
                unexpected = set(form) - {f"original.{field}" for field in submitted_original} - set(WHAT_IF_FIELDS)
                if unexpected:
                    raise ValueError("The comparison contains unexpected fields.")
                original_session = parse_session(submitted_original)
                original = submitted_original.to_dict()
                values = {column: form.get(column, "") for column in WHAT_IF_FIELDS}
                modified = submitted_original.copy()
                for column in WHAT_IF_FIELDS:
                    modified.setlist(column, form.getlist(column))
                modified_session = parse_session(modified)

                if model_available:
                    try:
                        pipeline, _ = open_scoring_model("probability", model_path)
                        result = compare_sessions(pipeline, original_session, modified_session)
                    except SCORING_ERRORS:
                        app.logger.exception("Purchase pipeline could not compare the sessions")
                        error = "The purchase model could not score this comparison."
                        status = 503
                else:
                    status = 503
            else:
                parse_session(form)
                original = form.to_dict()
                values = {column: original[column] for column in WHAT_IF_FIELDS}
        except SessionFieldError as exc:
            error = f"The {FIELD_LABELS[exc.column].lower()} field {exc.detail}"
            status = 400
        except ValueError as exc:
            error = str(exc)
            status = 400

    return render_template(
        "what_if.html", original=original, values=values, result=result, error=error,
        model_available=model_available, fields=WHAT_IF_FIELDS, labels=FIELD_LABELS,
        choices=FORM_CHOICES, integer_columns=INTEGER_COLUMNS, rate_columns=RATES,
        scenarios=SCENARIOS,
    ), status
