# Military Robotic System Predictive Maintenance

> **Intelligent failure-prediction and maintenance-scheduling for military robotic platforms using Random Forest and sensor telemetry.**

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Features](#features)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Pipeline Walkthrough](#pipeline-walkthrough)
7. [Outputs](#outputs)
8. [Authors](#authors)

---

## Overview

This project implements an end-to-end **predictive maintenance** system for military robotic systems.  
It covers:

- Synthetic sensor-data generation (temperatures, vibrations, hydraulic pressure, electrical readings, operational metrics)
- Data preprocessing and feature scaling
- Binary failure classification with a **Random Forest** model
- Model evaluation (confusion matrix, ROC-AUC)
- Feature importance analysis
- Exploratory visualisations (correlation heatmap, distributions, time series)
- Maintenance risk scoring (Low / Medium / High)
- Digital-twin task simulation for a robotic unit
- Interactive 3-D failure-risk visualisation with Plotly

---

## Project Structure

```
Military-Robotic-System-Predictive-Maintenance/
│
├── main.py                     # Entry point – runs the full pipeline
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Synthetic sensor data generation
│   ├── maintenance_system.py   # ML pipeline (train / evaluate / predict)
│   ├── robotic_model.py        # Digital-twin robotic simulation
│   └── visualizations.py      # Plotly 3-D risk chart
│
├── data/                       # (empty) – place real sensor CSVs here
├── models/                     # Serialised model saved after training
├── visualizations/             # PNG / HTML charts generated at runtime
├── results/                    # Prediction CSVs saved at runtime
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Features

| Feature | Detail |
|---|---|
| **Sensor simulation** | 13 sensor / operational features; 500 samples by default |
| **Failure labelling** | Probabilistic binary label driven by threshold rules |
| **Model** | `RandomForestClassifier` (100 trees, max depth 10) |
| **Evaluation** | Classification report, confusion matrix, ROC-AUC curve |
| **Risk scoring** | Low (< 0.3) · Medium (0.3–0.6) · High (> 0.6) |
| **Simulation** | 5-task mission with real sensor values and battery drain |
| **Visualisations** | Heatmap, distributions, time series, 3-D scatter (Plotly) |
| **Persistence** | Model + scaler saved as `.joblib`; predictions as `.csv` |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Military-Robotic-System-Predictive-Maintenance.git
cd Military-Robotic-System-Predictive-Maintenance

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Python ≥ 3.10** is required (uses the `X | Y` union type hint syntax).

---

## Usage

```bash
python main.py
```

The script will:
1. Generate 500 synthetic sensor records.
2. Train the Random Forest model and save it to `models/`.
3. Print evaluation metrics and save diagnostic charts to `visualizations/`.
4. Score all records for maintenance risk and save results to `results/`.
5. Run a 5-task robotic mission simulation.
6. Open an interactive 3-D Plotly chart (and save it as HTML).

---

## Pipeline Walkthrough

```
generate_synthetic_data()
        │
        ▼
preprocess_data()  ──────────────────────────────────────────►  StandardScaler
        │
        ▼
train_model()  ──────────────────────────────────────────────►  models/rf_maintenance_model.joblib
        │
        ▼
evaluate_model()  ──────► visualizations/confusion_matrix.png
                  ──────► visualizations/roc_curve.png
        │
        ▼
analyze_feature_importance()  ──────► visualizations/feature_importance.png
        │
        ▼
Exploratory visualisations  ─────────► visualizations/correlation_heatmap.png
                            ─────────► visualizations/feature_distributions.png
                            ─────────► visualizations/time_series_failure.png
        │
        ▼
predict_maintenance_needs()  ─────────► results/maintenance_predictions.csv
        │
        ▼
RoboticSystemModel.analyze_tasks()  ──► visualizations/task_current_draw.png
        │
        ▼
visualize_3d_risk()  ─────────────────► visualizations/3d_failure_risk.html
```

---

## Outputs

| Path | Description |
|---|---|
| `models/rf_maintenance_model.joblib` | Serialised Random Forest + scaler |
| `results/maintenance_predictions.csv` | Per-sample failure probability and risk tier |
| `visualizations/confusion_matrix.png` | Model confusion matrix |
| `visualizations/roc_curve.png` | ROC-AUC curve |
| `visualizations/feature_importance.png` | Ranked feature importance bar chart |
| `visualizations/correlation_heatmap.png` | Pearson correlation heatmap |
| `visualizations/feature_distributions.png` | Per-feature histograms (failure vs no-failure) |
| `visualizations/time_series_failure.png` | Daily average failure probability over time |
| `visualizations/task_current_draw.png` | Current draw per mission task |
| `visualizations/3d_failure_risk.html` | Interactive 3-D Plotly scatter (open in browser) |

---

## License

This project is released for academic and research purposes.  
Please cite appropriately if you build on this work.
