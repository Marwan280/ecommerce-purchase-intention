# E-Commerce Purchase Prediction & Behavior Mining

AIE323 Data Mining · Project 6

We study which browsing behaviors are associated with purchase, compare three classifiers, and use K-Means to profile browsing sessions. Our application uses Flask with a server-rendered form. The repository currently contains the shared foundation, including raw CSV checks, fixed splitting, estimator factories, an inference contract, and a local app that enables scoring when both fitted pipelines are present. Preprocessing, experiment results, segment profiles, interactive charts, the bonus features, and the final scoring deployment are pending team work.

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

Open `http://127.0.0.1:5000`. The form validates sessions before models are available and scores them when both fitted pipelines are installed. Run `python -m notebook` from the same environment to open notebooks. Vercel installs the app dependencies from `requirements.txt`.

## Deploy on Vercel

Connect the GitHub repository to a Vercel project, using this repository root and the Flask preset. Vercel loads the Flask application from `app/index.py` and uses Python 3.12. Push a feature branch and open a pull request to verify the Preview. Set the production branch to `main` so each merge to `main` deploys the reviewed revision. Check the page, stylesheet, and form submission on the Preview before merging. [Vercel Flask setup](https://vercel.com/docs/frameworks/backend/flask).

[Current Vercel deployment](https://ecommerce-purchase-intention.vercel.app) validates sessions while the model artifacts are pending. The repository pins the Flask framework preset in `vercel.json`. Before the course demo, provision both reviewed pipelines and matching segment profiles in the deployment environment. Then verify a real prediction and segment assignment and check that the final URL is accessible signed out. [Artifact handoff](artifacts/README.md).

## Dataset setup

Download the UCI dataset and extract `online_shoppers_intention.csv` to `data/raw/online_shoppers_intention.csv`. Run `python -m src.data` with the project environment to check the CSV columns and target. The schema, source attribution, and timing decision are in the [data guide](data/README.md). [UCI dataset and download](https://archive.ics.uci.edu/dataset/468/online).

## First handoff

Member 1 shares the raw CSV checksum and audit with Member 3. Member 3 confirms timing and eligible inputs with Members 2, 4, 5, and 6, then publishes the cleaned row IDs, fixed split indices, input columns, and reusable preprocessing interface. Members 1 and 2 can start the audit and development-only EDA while the app and model owners review that contract. [Team ownership](docs/team_ownership.md).

## Workflow and evidence

- [Architecture and interface contracts](docs/architecture.md)
- [Course and bonus checklist](docs/requirements_checklist.md)
- [Notebooks](notebooks/README.md), [experiment records](experiments/README.md), [deployment artifacts](artifacts/README.md), and [submission package](report/README.md)

**Team members** — Member 1, Member 2, Member 3, Member 4, Member 5, Member 6.

Dataset credit in the data guide follows UCI's citation for C. Sakar and Yomi Kastro. We credit additional figures, data, and external materials where we use them.
