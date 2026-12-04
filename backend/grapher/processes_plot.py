from contextvars import ContextVar
import json
from typing import Any, Dict, List, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Per-request in-memory plot container (avoids temp-file race conditions and disk I/O)
_plot_context: ContextVar[Optional[Dict[str, Any]]] = ContextVar("latest_plot_holder", default=None)
_last_plot_fallback: Dict[str, Any] = {}


def reset_plot_context() -> Dict[str, Any]:
    """Initializes a fresh mutable plot container for the current request context."""
    holder: Dict[str, Any] = {"plot": {}}
    _plot_context.set(holder)
    return holder


def get_latest_plot() -> Dict[str, Any]:
    """Returns the latest generated Plotly JSON dict for the current context."""
    holder = _plot_context.get()
    if holder is not None:
        return holder.get("plot") or {}
    return _last_plot_fallback


def _store_plot(fig_dict: Dict[str, Any]) -> None:
    global _last_plot_fallback
    holder = _plot_context.get()
    if holder is not None:
        holder["plot"] = fig_dict
    _last_plot_fallback = fig_dict


def plot_thermodynamic_process(
    process_data: Dict[str, Any],
    fluids: List[str],
    fractions: List[float],
) -> Dict[str, Any]:
    """
    Dynamically generates a 2-panel interactive Plotly figure tailored to the
    thermodynamic process (Isobaric, Isothermal, Isochoric, or Adiabatic) and
    stores the serialized JSON dictionary in the active request context.

    Subplot mapping by process:
      - Isobaric:   [1] Z vs T                  | [2] Molar Volume (left) & ΔH^R (right) vs T
      - Isothermal: [1] Z vs P                  | [2] Molar Volume (left) & ΔG^R, ΔH^R (right) vs P
      - Isochoric:  [1] Z vs T                  | [2] Pressure (left) & ΔU^R, ΔA^R (right) vs T
      - Adiabatic:  [1] Z (left) & T (right) vs P | [2] Molar Volume (left) & Steady-Flow Work (right) vs P

    Returns:
        Dict[str, Any]: JSON-serializable Plotly figure dictionary (`data` and `layout`).
    """
    if len(fluids) != len(fractions):
        raise ValueError("The number of fluids must match the number of molar fractions.")

    required_keys = ["process", "x_axis_name", "x_values", "z_factors", "volumes_m3_mol"]
    for key in required_keys:
        if key not in process_data:
            raise KeyError(f"Missing required key '{key}' in the process_data dictionary.")

    process_name = process_data["process"]
    x_axis_backend = process_data["x_axis_name"]
    x_values = process_data["x_values"]
    z_factors = process_data["z_factors"]
    volumes = process_data["volumes_m3_mol"]

    x_label_display = "Temperature (K)" if "Temperature" in x_axis_backend else "Pressure (Pa)"
    is_adiabatic = process_name == "Adiabatic" and "temperatures_K" in process_data

    # Configure subplot layout
    subplot_1_title = (
        f"Compressibility (Z) & Temperature vs {x_label_display}"
        if is_adiabatic
        else f"Real Gas Behavior: Z Factor vs {x_label_display}"
    )
    subplot_2_title = (
        f"Pressure & Residual Energy vs {x_label_display}"
        if process_name == "Isochoric"
        else f"Volume & Energetic Profiles vs {x_label_display}"
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(subplot_1_title, subplot_2_title),
        specs=[[{"secondary_y": is_adiabatic}, {"secondary_y": True}]],
        horizontal_spacing=0.14,
    )

    # --- SUBPLOT 1: Compressibility Factor Z (+ Isentropic Temperature for Adiabatic) ---
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=z_factors,
            mode="lines+markers",
            name="Z Factor",
            line=dict(color="#ef4444", width=3),
            hovertemplate=f"<b>{x_label_display}</b>: %{{x:.4g}}<br><b>Z Factor</b>: %{{y:.4f}}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    if is_adiabatic:
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=process_data["temperatures_K"],
                mode="lines+markers",
                name="Isentropic Temp (K)",
                line=dict(color="#06b6d4", width=2.5, dash="dot"),
                hovertemplate=f"<b>{x_label_display}</b>: %{{x:.4g}}<br><b>Temperature</b>: %{{y:.2f}} K<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    # --- SUBPLOT 2: Process-specific Macroscopic State (left Y) & Energetic Properties (right Y) ---
    if process_name == "Isochoric" and "pressures_pa" in process_data:
        y1_values = process_data["pressures_pa"]
        y1_name = "Pressure (P)"
        y1_axis_title = "Pressure (Pa)"
        y1_hover = f"<b>{x_label_display}</b>: %{{x:.4g}}<br><b>Pressure</b>: %{{y:.4e}} Pa<extra></extra>"
    else:
        y1_values = volumes
        y1_name = "Molar Volume (V)"
        y1_axis_title = "Molar Volume (m³/mol)"
        y1_hover = f"<b>{x_label_display}</b>: %{{x:.4g}}<br><b>Volume</b>: %{{y:.6e}} m³/mol<extra></extra>"

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y1_values,
            mode="lines+markers",
            name=y1_name,
            line=dict(color="#3b82f6", width=2.5),
            hovertemplate=y1_hover,
        ),
        row=1,
        col=2,
        secondary_y=False,
    )

    # Explicit dispatch by process type (fixes the previous if/elif bug where ΔH always shadowed other properties)
    y2_axis_title = "Energetic Properties (J/mol)"
    secondary_traces = []

    if process_name == "Isobaric":
        if "delta_H_J_mol" in process_data:
            secondary_traces.append(
                ("ΔH Residual Enthalpy (J/mol)", process_data["delta_H_J_mol"], "#f97316", "dash")
            )
    elif process_name == "Isothermal":
        if "delta_G_J_mol" in process_data:
            secondary_traces.append(
                ("ΔG Residual Gibbs (J/mol)", process_data["delta_G_J_mol"], "#10b981", "dash")
            )
        if "delta_H_J_mol" in process_data:
            secondary_traces.append(
                ("ΔH Residual Enthalpy (J/mol)", process_data["delta_H_J_mol"], "#f97316", "dot")
            )
    elif process_name == "Isochoric":
        if "delta_U_J_mol" in process_data:
            secondary_traces.append(
                ("ΔU Residual Internal Energy (J/mol)", process_data["delta_U_J_mol"], "#a855f7", "dash")
            )
        if "delta_A_J_mol" in process_data:
            secondary_traces.append(
                ("ΔA Residual Helmholtz (J/mol)", process_data["delta_A_J_mol"], "#10b981", "dot")
            )
    elif process_name == "Adiabatic":
        y2_axis_title = "Work / Total Enthalpy (J/mol)"
        if "work_produced_J_mol" in process_data:
            secondary_traces.append(
                ("Steady-Flow Work (J/mol)", process_data["work_produced_J_mol"], "#f43f5e", "dash")
            )
        if "delta_U_total_J_mol" in process_data:
            secondary_traces.append(
                ("ΔU Total Internal Energy (J/mol)", process_data["delta_U_total_J_mol"], "#f59e0b", "dot")
            )
    else:
        if "delta_H_J_mol" in process_data:
            secondary_traces.append(
                ("ΔH Residual Enthalpy (J/mol)", process_data["delta_H_J_mol"], "#f97316", "dash")
            )

    for trace_name, trace_values, trace_color, trace_dash in secondary_traces:
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=trace_values,
                mode="lines",
                name=trace_name,
                line=dict(color=trace_color, width=2.5, dash=trace_dash),
                hovertemplate=f"<b>{x_label_display}</b>: %{{x:.4g}}<br><b>{trace_name}</b>: %{{y:.2f}}<extra></extra>",
            ),
            row=1,
            col=2,
            secondary_y=True,
        )

    # Global Formatting
    mixture_format = ", ".join([f"{f} ({x * 100:.1f}%)" for f, x in zip(fluids, fractions)])
    process_translation = {
        "Isobaric": "Isobaric",
        "Isothermal": "Isothermal",
        "Isochoric": "Isochoric",
        "Adiabatic": "Isentropic Adiabatic",
    }
    translated_name = process_translation.get(process_name, process_name)

    fig.update_layout(
        autosize=True,
        title=dict(
            text=f"<b>Peng-Robinson EOS Simulator — {translated_name} Process</b><br><sub>Mixture: {mixture_format}</sub>",
            x=0.5,
            xanchor="center",
            y=0.95,
            font=dict(size=15),
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(24,24,27,0.6)",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(t=105, b=95, l=70, r=70),
    )

    fig.update_xaxes(title_text=x_label_display, automargin=True, row=1, col=1)
    fig.update_xaxes(title_text=x_label_display, automargin=True, row=1, col=2)
    fig.update_yaxes(title_text="Z Factor (Dimensionless)", automargin=True, row=1, col=1, secondary_y=False)
    if is_adiabatic:
        fig.update_yaxes(title_text="Temperature (K)", automargin=True, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text=y1_axis_title, automargin=True, row=1, col=2, secondary_y=False)
    fig.update_yaxes(title_text=y2_axis_title, automargin=True, row=1, col=2, secondary_y=True)

    fig_dict = json.loads(fig.to_json())
    _store_plot(fig_dict)
    return fig_dict


# --- Standalone Testing Block ---
if __name__ == "__main__":
    import os
    import sys
    import numpy as np

    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    from thermo_core.processes import simulate_adiabatic_process

    print("📊 Executing standalone Plotter validation...")
    test_fluids = ["Water", "CarbonDioxide"]
    test_fractions = [0.75, 0.25]
    test_kij = np.zeros((2, 2))

    path_data = simulate_adiabatic_process(
        p_start_val=5000000.0,
        p_start_unit="Pa",
        p_end_val=1500000.0,
        p_end_unit="Pa",
        t_start_val=600.0,
        t_start_unit="K",
        fluids=test_fluids,
        fractions=test_fractions,
        kij_matrix=test_kij,
        points=30,
    )

    result = plot_thermodynamic_process(path_data, test_fluids, test_fractions)
    print(f"✅ Generated plot with {len(result['data'])} traces.")
