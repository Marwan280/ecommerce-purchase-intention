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

## Limitation and future work

The input schema describes recorded browser sessions. Some fields may be unavailable early enough for a live purchase intervention. Capture a second dataset of session snapshots at a defined scoring point, train using only features available then, and compare held-out average precision and calibration with the current workflow. This would establish what users can expect from earlier scoring.

## Deployment

The repository builds the Flask app on Vercel. The paired models and metadata are versioned with the app under artifacts/release. Verify the form, both model outputs and static styles on the Preview. After the production deploy from main, repeat the checks on the public URL from a signed-out browser and record its link in the submission package.
