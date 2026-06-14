"""
src/visualizations.py
──────────────────────
Standalone / reusable visualisation helpers.
Currently provides the interactive 3-D failure-risk scatter plot
built with Plotly.
"""

import os
import pandas as pd
import plotly.graph_objects as go

VISUALIZATIONS_DIR = "visualizations"
os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def visualize_3d_risk(data: pd.DataFrame) -> None:
    """
    Render an interactive 3-D scatter plot of failure risk.

    Axes
    ----
    * X – System Temperature (°C)
    * Y – System Vibration (mm/s)
    * Z – Hydraulic Pressure (kPa)

    Points are coloured by the binary ``is_failure`` label using the
    Viridis colour scale.  The resulting figure is also saved as an
    HTML file so it can be shared without a Python runtime.

    Parameters
    ----------
    data : pd.DataFrame
        Full sensor DataFrame produced by :func:`src.data_generator.generate_synthetic_data`.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=data["system_temperature"],
            y=data["system_vibration"],
            z=data["hydraulic_pressure"],
            mode="markers",
            marker=dict(
                size=5,
                color=data["is_failure"],
                colorscale="Viridis",
                colorbar=dict(title="Failure Status"),
                opacity=0.8,
            ),
            name="Failure Data",
            hovertemplate=(
                "<b>Temp:</b> %{x:.1f} °C<br>"
                "<b>Vibration:</b> %{y:.2f} mm/s<br>"
                "<b>Hydraulic P:</b> %{z:.0f} kPa<br>"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis_title="System Temperature (°C)",
            yaxis_title="System Vibration (mm/s)",
            zaxis_title="Hydraulic Pressure (kPa)",
        ),
        title="3D Visualisation of Failure Risk",
        margin=dict(l=0, r=0, b=0, t=40),
    )

    # Save interactive HTML
    html_path = os.path.join(VISUALIZATIONS_DIR, "3d_failure_risk.html")
    fig.write_html(html_path)
    print(f"[INFO] 3D risk chart saved to {html_path}")

    fig.show()
