"""
src/data_generator.py
─────────────────────
Synthetic sensor-data generation for the Military Robotic System.
"""

import numpy as np
import pandas as pd


def generate_synthetic_data(n_samples: int = 500, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mimics sensor readings from a
    military robotic platform.

    Parameters
    ----------
    n_samples : int
        Number of data-points (rows) to generate.
    random_seed : int
        NumPy random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with sensor features, a binary failure label, and
        an hourly timestamp index.
    """
    np.random.seed(random_seed)

    data = {
        # Thermal sensors
        "system_temperature":    np.random.uniform(30,  80, n_samples),
        "power_unit_temperature":np.random.uniform(40,  90, n_samples),
        "ambient_temperature":   np.random.uniform(15,  35, n_samples),

        # Vibration sensors
        "system_vibration":      np.random.uniform(0.1,  2.5, n_samples),
        "power_unit_vibration":  np.random.uniform(0.2,  3.0, n_samples),

        # Hydraulic / electrical sensors
        "hydraulic_pressure":    np.random.uniform(1000, 3000, n_samples),
        "voltage_fluctuation":   np.random.uniform(-0.5,  0.5, n_samples),
        "current_draw":          np.random.uniform(10,    30,  n_samples),

        # Operational metrics
        "operational_hours":     np.random.uniform(0,   5000, n_samples),
        "duty_cycle":            np.random.uniform(20,    90, n_samples),
        "load_capacity":         np.random.uniform(40,   100, n_samples),
        "days_since_maintenance":np.random.uniform(0,    365, n_samples),
        "previous_failures":     np.random.poisson(0.5,       n_samples),
    }

    # ── Probabilistic failure label ───────────────────────────────
    failure_probability = (
        0.3 * (data["system_temperature"]     > 70 ).astype(int)
      + 0.4 * (data["power_unit_temperature"] > 80 ).astype(int)
      + 0.4 * (data["system_vibration"]       > 2.0).astype(int)
      + 0.3 * (data["power_unit_vibration"]   > 2.5).astype(int)
      + 0.2 * (data["operational_hours"]      > 4000).astype(int)
      + 0.3 * (data["duty_cycle"]             > 80 ).astype(int)
      + 0.4 * (data["days_since_maintenance"] > 300).astype(int)
      + 0.3 * (data["previous_failures"]      > 2  ).astype(int)
    ) / 2.7

    data["is_failure"] = np.random.binomial(1, failure_probability)

    df = pd.DataFrame(data)
    df["timestamp"] = pd.date_range(start="2024-01-01", periods=n_samples, freq="h")
    return df
