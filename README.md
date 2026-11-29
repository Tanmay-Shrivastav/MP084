# MP084 — Hostel Mess Food Waste (Nagpur)

**Course:** SCSE3040 MLOps Mini Project (Batch 73)  
**Faculty:** Dr. Avantika Saklani  
**Group:** `G052`  
**Problem:** `MP084` — Regression to predict `waste_kg` (evaluated with **MAE**)

## Team Members
| Member | Enrolment Number | Primary Responsibilities |
| :--- | :--- | :--- |
| **Prince Chauhan** | `S24CSEU2811` | Data exploration, 7-issue audit, cleaning, DVC, cleaning tests |
| **Shourya Dagar** | `S24CSEU2803` | Model training, MLflow tracking & registry, retraining, holdout predictions |
| **Tanmay Shrivastav** | `S24CSEU2804` | Repo setup, FastAPI service, JSON logging, API tests, Docker, GitHub Actions CI, Kubernetes manifests |

## Repository Layout
```text
MP084/
├── .dvc/
├── .github/workflows/
├── app/
├── data/raw/
├── k8s/
├── models/
├── predictions/
├── reports/
├── src/mp084/
├── tests/
├── .gitignore
├── params.yaml
├── README.md
└── requirements.txt
```

## Setup (Python 3.12)
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
