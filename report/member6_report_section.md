# Application and deployment

## Integration

The Flask form accepts the 16 browsing and session fields defined by Member 3. The server validates them with the same schema used during training. Each packaged model includes its fitted preprocessing, so the server sends the validated session through the original transformations. The Random Forest returns the estimated purchase probability and uses the validation-selected cutoff of 20.47%. K-Means returns a cluster ID, which Flask joins to the matching name, description and validation profile.

The results panel distinguishes a session's individual estimate from the observed validation conversion rates by segment. It also shows each segment's share of validation sessions and lets users expand the session's own page counts and browsing times. The form gives field-specific errors and can display a successful result when the other model fails.

## Reproduction and evidence

The purchase artifact comes from Member 4's experiment at commit f546b22. The segment artifact was regenerated from the merged workflow at c53429e and selected two clusters. The release contains the paired metadata and checksums. No dataset download is needed to use the app or run its release checks.

From the repository root, install the dependencies from requirements-dev.txt, then run:

    python -m unittest discover -s tests -v
    python -m flask --app app.index run

Open Load example and select Score session. The shared session scores 6.4640397% and displays 6.5%. The predicted label is below the purchase cutoff and the assigned segment is Engaged Browsers & Buyers. Its observed validation conversion rate is 16.58%. High-Bounce Quick Exits has a 1.69% observed rate based on 2 purchases in 118 validation sessions.

## Demonstration

1. Load and submit the example. Explain the difference between purchase probability and the fixed cutoff.
2. Show the assigned segment and its description. Expand Share of sessions and Time spent to demonstrate the two kinds of charts.
3. Try an out-of-range Bounce rate. Show the validation error, then restore the example and verify a successful submission.
4. Explain why comparing observed segment conversion rates cannot establish the effect of a marketing intervention.

## Bonus demonstration

Open **Data mining assistant**, ask each question, and open its evidence link to verify the result. The assistant looks up purchase counts for a named month in the monthly table. It uses TF-IDF to match other supported questions to tracked evidence.

| Question | Expected answer | Evidence |
| --- | --- | --- |
| What is the overall conversion rate? | 1,908 of 12,330 raw sessions ended in a purchase (15.47%). | [Dataset audit](../outputs/tables/data_quality_report.json) |
| How many purchases were made in November? | 760 purchases from 2,998 sessions (25.35%). | [Monthly conversion summary](../outputs/tables/month_summary.csv) |
| How many purchases were made in February? | 3 purchases from 184 sessions (1.63%). | [Monthly conversion summary](../outputs/tables/month_summary.csv) |
| Do new or returning visitors buy more often? | The observed conversion rate was 24.91% for new visitors and 13.93% for returning visitors. | [Visitor-type summary](../outputs/tables/visitortype_summary.csv) |
| How does product browsing differ between buyers and non-buyers? | Purchasing sessions had medians of 29 product pages and 1,109.91 seconds. The medians for other sessions were 16 pages and 510.19 seconds. | [Browsing metrics by purchase outcome](../outputs/tables/revenue_metric_comparison.csv) |
| Which classifier was selected and how did it perform? | Random Forest was selected. On the held-out test it reached 0.7689 ROC-AUC and 0.3738 average precision. | [Released classifier metadata](../artifacts/release/purchase_metadata.json) |

Ask "How much revenue in dollars did new visitors generate?" to show how the assistant responds when the project does not provide the requested evidence.

Open **What-if simulator** and load each scenario, then select **Compare probabilities**. Each starts from the same [example session](../app/example_session.json) at 6.46%. Changes are computed before rounding to percentage points.

| Scenario | Edited inputs | Modified probability | Change | Interpretation |
| --- | --- | ---: | ---: | --- |
| More product browsing | 15 → 30 product pages and 406.575 → 900 seconds | 9.81% | +3.35 pp | The model scored the combined change in browsing depth and duration higher for this session. |
| Lower bounce and exit rates | Bounce 1.90% → 0.50%, exit 3.24% → 1.50% | 15.47% | +9.01 pp | This produced the largest increase of the three scenarios. It is consistent with the lower observed exit rates for purchasing sessions. |
| New visitor | Returning visitor → New visitor | 11.55% | +5.09 pp | Changing only the visitor category increased the score for this example. |

For both joint edits, the comparison measures the combined model response. These estimates describe the behavior of the released model on one example and cannot establish that changing a field will cause more purchases. The Flask tests check all three comparisons against the released classifier and verify the assistant's evidence links and unsupported-question behavior.

## Limitation and future work

The input schema describes recorded browser sessions. Some fields may be unavailable early enough for a live purchase intervention. Capture a second dataset of session snapshots at a defined scoring point, train using only features available then, and compare held-out average precision and calibration with the current workflow. This would establish what users can expect from earlier scoring.

## Deployment

The repository builds the Flask app on Vercel. The paired models and metadata are versioned with the app under artifacts/release. Verify the form, both model outputs and static styles on the Preview. After the production deploy from main, repeat the checks on the public URL from a signed-out browser and record its link in the submission package.
