"""
src/maintenance_system.py
─────────────────────────
Core ML pipeline: data generation, preprocessing, model training,
evaluation, feature importance, and maintenance prediction.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_generator import generate_synthetic_data

# ── Output directories ────────────────────────────────────────────
VISUALIZATIONS_DIR = "visualizations"
MODELS_DIR         = "models"
os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


class MilitaryRoboticSystemMaintenance:
    """
    End-to-end predictive maintenance system for military robotic platforms.

    Attributes
    ----------
    model : RandomForestClassifier | None
        Trained classifier (None until :meth:`train_model` is called).
    scaler : StandardScaler
        Feature scaler fitted during preprocessing.
    feature_names : list[str] | None
        Names of the features used for training.
    """

    def __init__(self):
        self.model: RandomForestClassifier | None = None
        self.scaler = StandardScaler()
        self.feature_names: list[str] | None = None

    # ── Section 1 : Data Generation ──────────────────────────────

    def generate_synthetic_data(self, n_samples: int = 500) -> pd.DataFrame:
        """Delegate to the standalone generator and return the DataFrame."""
        return generate_synthetic_data(n_samples=n_samples)

    # ── Section 2 : Data Preprocessing ───────────────────────────

    def preprocess_data(self, data: pd.DataFrame):
        """
        Scale features and perform a stratified train/test split.

        Returns
        -------
        tuple
            ``(X_train, X_test, y_train, y_test)``
        """
        self.feature_names = [
            col for col in data.columns if col not in ("is_failure", "timestamp")
        ]
        X = data[self.feature_names]
        y = data["is_failure"]
        X_scaled = self.scaler.fit_transform(X)
        return train_test_split(X_scaled, y, test_size=0.3, random_state=42)

    # ── Section 3 : Model Training ────────────────────────────────

    def train_model(self, X_train, y_train) -> None:
        """Fit a Random Forest classifier on the training split."""
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
        )
        self.model.fit(X_train, y_train)
        # Persist model to disk
        model_path = os.path.join(MODELS_DIR, "rf_maintenance_model.joblib")
        joblib.dump({"model": self.model, "scaler": self.scaler}, model_path)
        print(f"[INFO] Model saved to {model_path}")

    # ── Section 4 : Model Evaluation ─────────────────────────────

    def evaluate_model(self, X_test, y_test) -> None:
        """Print classification metrics and save diagnostic plots."""
        y_pred       = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("Confusion Matrix")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        fig.tight_layout()
        fig.savefig(os.path.join(VISUALIZATIONS_DIR, "confusion_matrix.png"), dpi=150)
        plt.show()
        print(f"[INFO] Confusion matrix saved.")

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
        ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Receiver Operating Characteristic (ROC) Curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(VISUALIZATIONS_DIR, "roc_curve.png"), dpi=150)
        plt.show()
        print(f"[INFO] ROC curve saved.")

    # ── Section 5 : Feature Importance ───────────────────────────

    def analyze_feature_importance(self) -> None:
        """Bar chart of feature importances derived from the trained forest."""
        importances = self.model.feature_importances_
        indices     = np.argsort(importances)[::-1]

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.set_title("Feature Importance for Failure Prediction")
        ax.bar(range(len(importances)), importances[indices])
        ax.set_xticks(range(len(importances)))
        ax.set_xticklabels(
            [self.feature_names[i] for i in indices], rotation=45, ha="right"
        )
        fig.tight_layout()
        fig.savefig(os.path.join(VISUALIZATIONS_DIR, "feature_importance.png"), dpi=150)
        plt.show()
        print("[INFO] Feature importance chart saved.")

    # ── Section 6 : Exploratory Visualisations ────────────────────

    def correlation_heatmap(self, data: pd.DataFrame) -> None:
        """Heatmap of pairwise feature correlations."""
        correlation_matrix = data.drop(columns=["timestamp"], errors="ignore").corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax
        )
        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()
        fig.savefig(os.path.join(VISUALIZATIONS_DIR, "correlation_heatmap.png"), dpi=150)
        plt.show()
        print("[INFO] Correlation heatmap saved.")

    def feature_distribution(self, data: pd.DataFrame) -> None:
        """Histogram / KDE plots for every sensor feature, split by failure label."""
        features = [
            "system_temperature", "power_unit_temperature", "ambient_temperature",
            "system_vibration",   "power_unit_vibration",   "hydraulic_pressure",
            "voltage_fluctuation","current_draw",            "operational_hours",
            "duty_cycle",         "load_capacity",           "days_since_maintenance",
            "previous_failures",
        ]
        fig, axes = plt.subplots(4, 4, figsize=(18, 12))
        axes_flat = axes.flatten()
        for i, feature in enumerate(features):
            sns.histplot(
                data, x=feature, hue="is_failure", kde=True,
                bins=30, palette="coolwarm", ax=axes_flat[i]
            )
            axes_flat[i].set_title(f"Distribution of {feature}", fontsize=9)
        # Hide unused subplots
        for j in range(len(features), len(axes_flat)):
            axes_flat[j].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(VISUALIZATIONS_DIR, "feature_distributions.png"), dpi=150)
        plt.show()
        print("[INFO] Feature distribution plots saved.")

    def time_series_plot(self, data: pd.DataFrame) -> None:
        """Line chart of average daily failure probability over the simulation period."""
        time_grouped = (
            data.groupby(data["timestamp"].dt.date)["is_failure"].mean()
        )
        fig, ax = plt.subplots(figsize=(15, 5))
        ax.plot(time_grouped.index, time_grouped.values, marker="o", color="teal")
        ax.set_title("Average Failure Probability Over Time")
        ax.set_xlabel("Date")
        ax.set_ylabel("Failure Probability")
        plt.xticks(rotation=45)
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(os.path.join(VISUALIZATIONS_DIR, "time_series_failure.png"), dpi=150)
        plt.show()
        print("[INFO] Time-series plot saved.")

    # ── Section 7 : Maintenance Prediction ───────────────────────

    def predict_maintenance_needs(self, current_data: pd.DataFrame) -> pd.DataFrame:
        """
        Score every row in *current_data* with the trained model.

        Returns
        -------
        pd.DataFrame
            Columns: ``Failure_Probability``, ``Risk_Level`` (Low / Medium / High).
        """
        scaled   = self.scaler.transform(current_data[self.feature_names])
        fail_prob = self.model.predict_proba(scaled)[:, 1]
        predictions = pd.DataFrame({
            "Failure_Probability": fail_prob,
            "Risk_Level": pd.cut(
                fail_prob,
                bins=[0, 0.3, 0.6, 1.0],
                labels=["Low", "Medium", "High"],
            ),
        })
        return predictions

    # ── Utility : Load persisted model ───────────────────────────

    @classmethod
    def load_model(cls, model_path: str) -> "MilitaryRoboticSystemMaintenance":
        """
        Re-create an instance with a pre-trained model loaded from disk.

        Parameters
        ----------
        model_path : str
            Path to a joblib file saved by :meth:`train_model`.
        """
        instance = cls()
        payload = joblib.load(model_path)
        instance.model  = payload["model"]
        instance.scaler = payload["scaler"]
        return instance
