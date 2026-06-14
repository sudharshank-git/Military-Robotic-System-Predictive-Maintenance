"""
Military Robotic System Predictive Maintenance
===============================================
Main entry point for the predictive maintenance pipeline.

Authors : Keerthana Nellyeri, Reshmitha KR, Swetha Rajesh, SanzTech
"""

from src.maintenance_system import MilitaryRoboticSystemMaintenance
from src.robotic_model import RoboticSystemModel
from src.visualizations import visualize_3d_risk


def main():
    print("=" * 60)
    print("  Military Robotic System Predictive Maintenance")
    print("=" * 60)

    # ── 1. Initialise system & generate data ──────────────────────
    maintenance_system = MilitaryRoboticSystemMaintenance()
    data = maintenance_system.generate_synthetic_data()
    print(f"\n[INFO] Generated {len(data)} synthetic samples.")

    # ── 2. Preprocess & split ─────────────────────────────────────
    X_train, X_test, y_train, y_test = maintenance_system.preprocess_data(data)

    # ── 3. Train ──────────────────────────────────────────────────
    print("\n[INFO] Training the model...")
    maintenance_system.train_model(X_train, y_train)

    # ── 4. Evaluate ───────────────────────────────────────────────
    print("\n[INFO] Evaluating the model...")
    maintenance_system.evaluate_model(X_test, y_test)

    # ── 5. Feature importance ─────────────────────────────────────
    print("\n[INFO] Analysing feature importance...")
    maintenance_system.analyze_feature_importance()

    # ── 6. Exploratory visualisations ────────────────────────────
    print("\n[INFO] Generating correlation heatmap...")
    maintenance_system.correlation_heatmap(data)

    print("\n[INFO] Generating feature distribution plots...")
    maintenance_system.feature_distribution(data)

    print("\n[INFO] Generating time-series plot...")
    maintenance_system.time_series_plot(data)

    # ── 7. Maintenance predictions ────────────────────────────────
    print("\n[INFO] Predicting maintenance needs...")
    predictions = maintenance_system.predict_maintenance_needs(data)
    print(predictions.head(10))

    # Save predictions
    predictions.to_csv("results/maintenance_predictions.csv", index=False)
    print("[INFO] Predictions saved to results/maintenance_predictions.csv")

    # ── 8. Robotic simulation ─────────────────────────────────────
    print("\n[INFO] Simulating robotic system tasks...")
    robot = RoboticSystemModel(data)
    tasks = [
        {"name": "Surveillance",      "position": [5,  10, 15]},
        {"name": "Logistics",         "position": [10,  5, 20]},
        {"name": "Reconnaissance",    "position": [20, 15,  5]},
        {"name": "Combat Support",    "position": [25, 10, 10]},
        {"name": "Maintenance Check", "position": [ 0,  0,  0]},
    ]
    robot.analyze_tasks(tasks)

    # ── 9. 3-D risk visualisation ─────────────────────────────────
    print("\n[INFO] Creating 3D visualisation of failure risks...")
    visualize_3d_risk(data)

    print("\n[INFO] Pipeline complete.")


if __name__ == "__main__":
    main()
