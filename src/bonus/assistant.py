"""Retrieve project findings for natural-language questions."""

import csv
import json
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import repo_path


@dataclass(frozen=True)
class Evidence:
    summary: str
    source: str


@dataclass(frozen=True)
class AssistantAnswer:
    text: str
    evidence_ids: tuple[str, ...]


SOURCES = {
    "dataset": ("Dataset audit", "outputs/tables/data_quality_report.json"),
    "visitor": ("Visitor-type summary", "outputs/tables/visitortype_summary.csv"),
    "month": ("Monthly conversion summary", "outputs/tables/month_summary.csv"),
    "activity": ("Browsing metrics by purchase outcome", "outputs/tables/revenue_metric_comparison.csv"),
    "model": ("Released classifier evaluation", "artifacts/release/purchase_metadata.json"),
}
EXAMPLE_QUESTIONS = (
    "What is the overall conversion rate?",
    "How many purchases were made in November?",
    "How many purchases were made in February?",
    "Do new or returning visitors buy more often?",
    "How does product browsing differ between buyers and non-buyers?",
    "Which classifier was selected and how did it perform?",
    "How many purchases were made in Q4?",
)
FALLBACK = AssistantAnswer(
    "I don't have enough project evidence to answer that question. "
    "Try asking about overall conversion, visitor types, monthly or quarterly conversion, product browsing, "
    "bounce and exit rates, classifier performance, or an experiment to test.", (),
)

# Each topic combines paraphrases with terms that identify what the user is asking about.
TOPICS = {
    "dataset": (
        r"\b(overall|dataset|data set|how many|total|class imbalance|base rate)\b",
        (EXAMPLE_QUESTIONS[0], "how many sessions made a purchase", "how big is the dataset",
         "how many sessions resulted in a purchase", "what is the dataset size", "how imbalanced are the purchase classes",
         "what share of sessions ended in a purchase", "what percentage of sessions converted",
         "how many records are in the dataset", "how many transactions were purchases"),
    ),
    "visitor": (
        r"\b(visitor types?|visitor groups?|new visitors?|returning visitors?|repeat visitors?)\b",
        (EXAMPLE_QUESTIONS[3], "compare conversion rates by visitor type",
         "what percentage of returning visitors make a purchase", "who converts better new or returning visitors",
         "what is the new visitor conversion rate", "which visitor type is most likely to buy",
         "which visitor group converted more frequently"),
    ),
    "month": (
        r"\b(months?|monthly|seasonality)\b",
        ("which month had the highest conversion rate", "what months had the lowest purchase rates",
         "how does monthly conversion vary", "when do shoppers buy most often by month",
         "which month recorded the most sessions and purchases"),
    ),
    "product": (
        r"\b(product pages?|product browsing|browsing depth|time spent|product related)\b",
        (EXAMPLE_QUESTIONS[4], "how many product pages do buyers view", "do purchasers spend longer on product pages",
         "what is the median time spent browsing products for buying and non buying sessions",
         "how does browsing depth relate to purchases"),
    ),
    "exit": (
        r"\b(bounce(?: rates?)?|exit rates?)\b",
        ("are bounce and exit rates lower for buyers", "how does the exit rate relate to conversion",
         "how does bounce rate differ between purchasers and non purchasers",
         "do high bounce rates correlate with fewer purchases"),
    ),
    "model": (
        r"\b(classifier|classifiers|model|random forest|roc auc|average precision)\b",
        (EXAMPLE_QUESTIONS[5], "which model performed best", "what is the test roc auc of the random forest",
         "what is the model average precision on the held out test",
         "how accurate is the purchase prediction classifier", "what model predicts purchase probability"),
    ),
    "recommendation": (
        r"\b(recommend\w*|improv\w*|experiment\w*|intervention\w*|a b test)\b",
        ("what experiment would you recommend to improve conversion",
         "what action can we take to improve the site based on browsing data",
         "what recommendation would you make for product pages", "what intervention should we test for conversion"),
    ),
}
MAX_QUESTION_LENGTH = 300
MONTH_NAMES = (
    "january february march april may june july august september october november december"
).split()
MONTH_ALIASES = {
    alias: month for month in MONTH_NAMES for alias in (month, month[:3])
}
QUARTER_ALIASES = {
    alias: number
    for number, word in enumerate(("first", "second", "third", "fourth"), start=1)
    for alias in (f"q{number}", f"q {number}", f"quarter {number}", f"{word} quarter")
}
PERIOD_MENTION = re.compile(
    r"\b(?:" + "|".join(map(re.escape, (*MONTH_ALIASES, *QUARTER_ALIASES))) + r")\b"
)
UNSUPPORTED_TIME = re.compile(
    r"\b(?:last|this|next|previous|current)\s+(?:day|week|month|quarter|year)\b"
    r"|\b(?:today|yesterday|tomorrow|year over year|by year|per year|annually)\b"
)
PERIOD_QUESTION = re.compile(
    r"(?:how many (?:purchases|conversions)(?: were (?:made|recorded|there)| happened| occurred|"
    r" did (?:we|the store) (?:have|record|make|get))?"
    r"|how many sessions (?:made a purchase|ended in a purchase|converted|were recorded|were there)"
    r"|how many sessions (?:made|ended with) purchases"
    r"|(?:what (?:was|is) )?(?:the )?(?:purchase count|conversion count|conversion rate)"
    r"|(?:what (?:was|is) )?(?:the )?(?:number|total) of (?:purchases|sessions))"
    r" (?:in|for|during) (?:the (?:month of )?)?periodname"
    r"|periodname (?:purchases|purchase count|conversions|conversion rate)"
)


def _normalize(question: str) -> str:
    return " ".join(re.findall(r"[a-z]+", question.lower().replace("’", "'").replace("a/b", "a b")))


@lru_cache(maxsize=1)
def _search_index():
    topic_ids = tuple(topic for topic, (_, phrases) in TOPICS.items() for _ in phrases)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    vectors = vectorizer.fit_transform(
        [_normalize(phrase) for _, phrases in TOPICS.values() for phrase in phrases]
    )
    return vectorizer, vectors, topic_ids


def answer_question(question: str, evidence: Mapping[str, Evidence]) -> AssistantAnswer:
    """Rank paraphrases and return only an unambiguous, supported project finding."""
    if not question.strip() or len(question) > MAX_QUESTION_LENGTH:
        return FALLBACK

    query = " ".join(question.lower().split())
    query = re.sub(r"^may i(?: (?:ask|know))?\b[ ,]*", "", query)
    periods = PERIOD_MENTION.findall(query)
    scoped_query = PERIOD_MENTION.sub("periodname", query)
    # The evidence contains month labels but no calendar years or dates.
    # Preserve unsupported numbers until they can be ruled out as filters.
    if re.search(r"\d", scoped_query) or UNSUPPORTED_TIME.search(query):
        return FALLBACK

    normalized = _normalize(scoped_query)
    if periods:
        if len(periods) != 1 or not PERIOD_QUESTION.fullmatch(normalized):
            return FALLBACK
        period = periods[0]
        key = f"month:{MONTH_ALIASES[period]}" if period in MONTH_ALIASES else f"quarter:{QUARTER_ALIASES[period]}"
        finding = evidence.get(key)
        return AssistantAnswer(finding.summary, (finding.source,)) if finding else FALLBACK

    candidate_topics = {topic for topic, (pattern, _) in TOPICS.items() if re.search(pattern, normalized)}
    if not candidate_topics:
        return FALLBACK

    vectorizer, vectors, topic_ids = _search_index()
    query = vectorizer.transform([normalized])
    analyze = vectorizer.build_analyzer()
    terms = {term for term in analyze(normalized) if " " not in term}
    unrecognized = terms - vectorizer.vocabulary_.keys()
    # A shared word such as "visitor" or "dataset" cannot answer an unrelated question.
    if not terms or len(unrecognized) / len(terms) > 0.4:
        return FALLBACK
    # Overall figures cannot answer questions filtered by an unsupported field.
    qualifier = re.search(
        r"\b(?:after|before|during|among|with(?:out)?|using|for|in|on|from|within|between|by)\b (.+)",
        normalized,
    )
    if qualifier and unrecognized.intersection(analyze(qualifier[1])):
        return FALLBACK

    similarities = (vectors @ query.T).toarray().ravel()
    scores = {topic: 0.0 for topic in candidate_topics}
    for topic, similarity in zip(topic_ids, similarities, strict=True):
        if topic in scores:
            scores[topic] = max(scores[topic], similarity)
    ranked = sorted(scores, key=scores.get, reverse=True)
    best = ranked[0]
    if scores[best] < 0.24 or (len(ranked) > 1 and scores[best] - scores[ranked[1]] < 0.06):
        return FALLBACK

    if best == "dataset":
        overall_context = {"a purchase", "purchase", "the dataset", "the data set", "dataset", "data set"}
        if unrecognized or (qualifier and qualifier[1] not in overall_context):
            return FALLBACK

    finding = evidence.get(best)
    return AssistantAnswer(finding.summary, (finding.source,)) if finding else FALLBACK


def _dataset():
    _, source = SOURCES["dataset"]
    audit = json.loads(repo_path(source).read_text(encoding="utf-8"))
    return {
        "dataset": Evidence(
            f"{audit['revenue_true_count']:,} of {audit['n_rows']:,} raw sessions ended in a purchase "
            f"({audit['conversion_rate_pct']:.2f}%). "
            f"The dataset recorded {audit['revenue_false_count']:,} sessions without a purchase.",
            "dataset",
        ),
    }


def _rows(source: str) -> list[dict[str, str]]:
    with repo_path(SOURCES[source][1]).open(encoding="utf-8", newline="") as table:
        return list(csv.DictReader(table))


def _visitors():
    rows = sorted(_rows("visitor"), key=lambda row: float(row["conversion_rate_pct"]), reverse=True)
    if not rows:
        raise ValueError("The visitor-type summary is empty.")
    breakdown = ", ".join(
        f"{float(row['conversion_rate_pct']):.2f}% for {row['VisitorType'].split('_')[0].lower()} visitors "
        f"({int(row['conversions']):,} of {int(row['sessions']):,})"
        for row in rows
    )
    return {"visitor": Evidence(f"The observed conversion rates were {breakdown}.", "visitor")}


def _months():
    rows = _rows("month")
    highest = max(rows, key=lambda row: float(row["conversion_rate_pct"]))
    lowest = min(rows, key=lambda row: float(row["conversion_rate_pct"]))
    most_sessions = max(rows, key=lambda row: int(row["sessions"]))
    most_purchases = max(rows, key=lambda row: int(row["conversions"]))
    findings = {
        "month": Evidence(
            f"{highest['Month']} had the highest observed conversion rate "
            f"({float(highest['conversion_rate_pct']):.2f}%) and {lowest['Month']} had the lowest "
            f"({float(lowest['conversion_rate_pct']):.2f}%). "
            f"{most_sessions['Month']} had the most sessions ({int(most_sessions['sessions']):,}). "
            f"{most_purchases['Month']} had the most purchases ({int(most_purchases['conversions']):,}).",
            "month",
        ),
    }
    monthly_rows = {MONTH_ALIASES[row["Month"].lower()]: row for row in rows}
    for month, row in monthly_rows.items():
        findings[f"month:{month}"] = Evidence(
            f"{month.title()} recorded {int(row['conversions']):,} purchases from "
            f"{int(row['sessions']):,} sessions ({float(row['conversion_rate_pct']):.2f}% conversion).",
            "month",
        )
    for quarter, start in enumerate(range(0, len(MONTH_NAMES), 3), start=1):
        covered = [month for month in MONTH_NAMES[start:start + 3] if month in monthly_rows]
        sessions = sum(int(monthly_rows[month]["sessions"]) for month in covered)
        if sessions:
            purchases = sum(int(monthly_rows[month]["conversions"]) for month in covered)
            months = ", ".join(month.title() for month in covered)
            findings[f"quarter:{quarter}"] = Evidence(
                f"Q{quarter} recorded {purchases:,} purchases from {sessions:,} sessions "
                f"({purchases / sessions:.2%} conversion) across the recorded months: {months}.",
                "month",
            )
    return findings


def _activity():
    rows = {row["feature"]: row for row in _rows("activity")}

    def medians(feature, spec):
        row = rows[feature]
        return tuple(format(float(row[key]), spec) for key in ("rev_median", "no_rev_median"))

    buyer_pages, other_pages = medians("ProductRelated", ",.0f")
    buyer_time, other_time = medians("ProductRelated_Duration", ",.2f")
    buyer_bounce, other_bounce = medians("BounceRates", ".2%")
    buyer_exit, other_exit = medians("ExitRates", ".2%")
    return {
        "product": Evidence(
            f"Purchasing sessions viewed a median of {buyer_pages} product pages and spent {buyer_time} seconds "
            f"on them. Sessions without a purchase had medians of {other_pages} pages and {other_time} seconds.",
            "activity",
        ),
        "exit": Evidence(
            f"Median exit rate was {buyer_exit} for purchasing sessions and {other_exit} for sessions without a "
            f"purchase. Median bounce rate was {buyer_bounce} for purchasing sessions and {other_bounce} "
            "for sessions without a purchase. These are observed associations.",
            "activity",
        ),
        "recommendation": Evidence(
            "Test clearer product comparisons or more visible shipping and returns information with an A/B test. "
            f"Purchasing sessions viewed a median of {buyer_pages} product pages versus {other_pages} for other "
            "sessions. Use purchase conversion to evaluate the experiment.",
            "activity",
        ),
    }


def _model():
    metadata = json.loads(repo_path(SOURCES["model"][1]).read_text(encoding="utf-8"))
    metrics = metadata["test_metrics_once_after_selection"]
    model = metadata["selected_model"].replace("_", " ").title()
    validation_ap = metadata["validation_metrics"]["average_precision"]
    return {
        "model": Evidence(
            f"{model} was selected with validation average precision of {validation_ap:.4f}. "
            f"On the held-out test it scored {metrics['roc_auc']:.4f} ROC-AUC, "
            f"{metrics['average_precision']:.4f} average precision, and {metrics['f1']:.4f} F1 "
            f"at the validation-selected cutoff of {metadata['threshold']:.2%}.",
            "model",
        ),
    }


def load_evidence() -> dict[str, Evidence]:
    """Load published results independently so a missing source only affects its topics."""
    evidence = {}
    for read in (_dataset, _visitors, _months, _activity, _model):
        try:
            evidence.update(read())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f"Bonus evidence could not be read: {exc}", RuntimeWarning, stacklevel=2)
    return evidence
