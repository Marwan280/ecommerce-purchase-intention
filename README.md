# E-Commerce Purchase Prediction & Behavior Mining

AIE323 Data Mining · Project 6

We study which browsing behaviors are associated with purchases, compare three classifiers, and use K-Means to profile browsing sessions. The Flask app validates the shared session fields, scores the checked-in purchase and segmentation pipelines, and shows the assigned segment and browsing charts.

## Local setup

Run commands from the repository root. Use Python 3.12.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m flask --app app.index run
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m flask --app app.index run
```

Open `http://127.0.0.1:5000`. The form scores sessions with the reviewed models in `artifacts/release/` and shows browsing activity, a purchase estimate and the assigned segment. The raw CSV is only needed when regenerating models or running the full-dataset integration test.

Choose **Load example** to fill in the same 16-field session that Members 4, 5, and 6 can use to verify inference. [app/example_session.json](app/example_session.json) contains the app inputs from zero-based source row 478 in the training partition of C. Sakar and Yomi Kastro's UCI Online Shoppers Purchasing Intention Dataset (CC BY 4.0). The purchase outcome and `PageValues` were omitted. [Dataset citation and checksum](data/README.md).

Run `python -m notebook` from the same environment to open notebooks. Vercel installs the app dependencies from `requirements.txt`.

## Bonus features

- **Data mining assistant** answers natural-language questions with links to the project tables or classifier evaluation. Purchase counts for a named month come from the monthly table. Other supported questions use TF-IDF retrieval. The Flask assistant needs no API key.
- **What-if simulator** compares two purchase estimates from the same fitted classifier. Choose an example scenario or enter your own session in the main form and select **Use in what-if**.

The [demo notes](report/member6_report_section.md#bonus-demonstration) contain verified assistant answers and three model scenarios.

## Deploy on Vercel

Connect the GitHub repository to a Vercel project, using this repository root and the Flask preset. Vercel loads the Flask application from `app/index.py` and uses Python 3.12. Push a feature branch and open a pull request to verify the Preview. Set the production branch to `main` so each merge to `main` deploys the reviewed revision. Check the page, stylesheet, and form submission on the Preview before merging. [Vercel Flask setup](https://vercel.com/docs/frameworks/backend/flask).

[Current Vercel deployment](https://ecommerce-purchase-intention.vercel.app) is built from the production branch. After deploying the scoring release, open **Load example**, submit the form and check that it shows a 6.5% purchase probability and the Engaged Browsers & Buyers segment. On the bonus Preview, submit an assistant question, open its evidence link, and compare a what-if scenario. Verify public access from a signed-out browser before the demo. [Artifact handoff](artifacts/README.md).

## Dataset setup

Download the UCI dataset and extract `online_shoppers_intention.csv` to `data/raw/online_shoppers_intention.csv`. Run `python -m src.data` with the project environment to check the CSV columns and target. The schema, source attribution, and timing decision are in the [data guide](data/README.md). [UCI dataset and download](https://archive.ics.uci.edu/dataset/468/online).

## First handoff

Generate the audit, split manifest and offline preprocessing bundle from the shared CSV. Use the resulting train and validation IDs for development and fit each app-bound model on the 16-field session schema. [Member 3 preprocessing](docs/architecture.md#member-3-preprocessing) · [Team ownership](docs/team_ownership.md).

## Workflow and evidence

- [Architecture and interface contracts](docs/architecture.md) and [app verification and demo notes](report/member6_report_section.md)
- [Course and bonus checklist](docs/requirements_checklist.md)
- [Notebooks](notebooks/README.md), [experiment records](experiments/README.md), [deployment artifacts](artifacts/README.md), and [submission package](report/README.md)

**Team members** — Member 1, Member 2, Member 3, Member 4, Member 5, Member 6.

Dataset credit in the data guide follows UCI's citation for C. Sakar and Yomi Kastro. We credit additional figures, data, and external materials where we use them.
