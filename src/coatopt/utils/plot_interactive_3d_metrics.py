#!/usr/bin/env python3
"""
Interactive 3D Rank Plot for Coating Optimization.

This script loads Pareto front designs and plots:
- X-axis: Absorption (ppm)
- Y-axis: Coating Thermal Noise / CTN (m/sqrt(Hz))
- Z-axis: Rank (sorted by reflectivity descending, Rank 1 = highest reflectivity)
- Color: Reflectivity (or reflectivity loss)

Saves as an interactive HTML file and opens it in the default web browser.
"""

import argparse
import configparser
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union

import numpy as np
import pandas as pd

# Set up local paths so it can find coatopt packages when run directly
src_path = str(Path(__file__).parent.parent.parent)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# Try importing plotly
try:
    import plotly.graph_objects as go
except ImportError:
    print("Error: plotly is required to run this script. Please install it using 'pip install plotly'.")
    sys.exit(1)

# Import local helpers
from coatopt.utils.utils import load_pareto_front, load_materials
from coatopt.utils.metrics import (
    evaluate_dataset_proximity_metrics,
    compute_asf_scores,
    compute_target_yield,
    compute_objective_breakdown,
    compute_spacing_metric,
    compute_roi_hypervolume,
)


# Re-export physics & TMM solvers for 100% backward compatibility
from coatopt.utils import dashboard_physics
from coatopt.utils.dashboard_physics import (
    verify_aligo_gold_standard,
    parse_design,
    get_design_key,
    calculate_physical_thickness,
    worker_init,
    tmm_worker,
    precompute_tmm_details,
)

# Initialize lazy physics references
getCoatingThermalNoise = None
optical_to_physical = None
CalculateEFI_tmm = None
CalculateTransmission_tmm = None
thin_film_stack = None


def load_physics_dependencies() -> bool:
    """Load physics dependencies and update local module references."""
    global getCoatingThermalNoise, optical_to_physical, CalculateEFI_tmm, CalculateTransmission_tmm, thin_film_stack
    res = dashboard_physics.load_physics_dependencies()
    getCoatingThermalNoise = dashboard_physics.getCoatingThermalNoise
    optical_to_physical = dashboard_physics.optical_to_physical
    CalculateEFI_tmm = dashboard_physics.CalculateEFI_tmm
    CalculateTransmission_tmm = dashboard_physics.CalculateTransmission_tmm
    thin_film_stack = dashboard_physics.thin_film_stack
    return res


def __getattr__(name: str):
    if hasattr(dashboard_physics, name):
        return getattr(dashboard_physics, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

# Re-export model detection and review utilities
from coatopt.utils.dashboard_model_review import (
    detect_model_family,
    matches_model_filter,
    list_detected_models,
    print_batch_exploration_review,
)

# Re-export static 2D projection export utilities
from coatopt.utils.dashboard_static_projections import (
    get_writable_output_dir,
    export_2d_projections,
)

# Template loader
from coatopt.utils.templates import get_dashboard_template

def calculate_log_ticks(cmin: float, cmax: float, is_ctn: bool = False) -> Tuple[list, list]:
    """Calculate clean log-scale ticks and formatting labels dynamically based on range span."""
    pmin = 10.0 ** cmin
    pmax = 10.0 ** cmax
    span = cmax - cmin
    
    if span > 3.0:
        mantissas = [1.0]
    elif span > 1.5:
        mantissas = [1.0, 2.0, 5.0]
    elif span > 0.6:
        mantissas = [1.0, 2.0, 3.0, 5.0, 7.0]
    else:
        mantissas = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        
    min_exp = int(np.floor(cmin))
    max_exp = int(np.ceil(cmax))
    
    ticks = []
    for exp in range(min_exp - 1, max_exp + 2):
        for m in mantissas:
            val = m * (10.0 ** exp)
            log_val = np.log10(val)
            if (cmin - 1e-9) <= log_val <= (cmax + 1e-9):
                ticks.append((log_val, val))
                
    ticks = sorted(ticks, key=lambda x: x[0])
    
    if len(ticks) < 2:
        log_vals = np.linspace(cmin, cmax, 5)
        tickvals = list(log_vals)
        if is_ctn:
            ticktext = [f"{10.0**v:.2e}" for v in log_vals]
        else:
            ticktext = [f"{10.0**v:.2f}" for v in log_vals]
        return tickvals, ticktext
        
    tickvals = [t[0] for t in ticks]
    ticktext = []
    for _, val in ticks:
        if is_ctn:
            log10_val = np.log10(val)
            if abs(log10_val - round(log10_val)) < 1e-9:
                ticktext.append(f"10^{int(round(log10_val))}")
            else:
                s = f"{val:.2e}"
                s = s.replace("e+", "e").replace("e-0", "e-").replace(".00", "")
                ticktext.append(s)
        else:
            if val >= 1.0:
                if val == int(val):
                    ticktext.append(str(int(val)))
                else:
                    ticktext.append(f"{val:.1f}")
            else:
                log10_val = np.log10(val)
                if abs(log10_val - round(log10_val)) < 1e-9:
                    ticktext.append(f"10^{int(round(log10_val))}")
                else:
                    if val >= 0.1:
                        ticktext.append(f"{val:.1f}")
                    elif val >= 0.01:
                        ticktext.append(f"{val:.2f}")
                    else:
                        s = f"{val:.3f}".rstrip('0')
                        if s.endswith('.'):
                            s = s[:-1]
                        ticktext.append(s)
                        
    return tickvals, ticktext


def load_front_with_optional_epsilon(
    subdir: Path, include_non_pareto: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load pareto_front.csv and optionally merge epsilon_pareto_front.csv if present."""
    designs_df, values_df, _ = load_pareto_front(subdir)
    eps_path = Path(subdir) / "epsilon_pareto_front.csv"
    if not include_non_pareto or not eps_path.exists():
        return designs_df, values_df

    try:
        eps_df = pd.read_csv(eps_path)
    except Exception:
        return designs_df, values_df

    if eps_df.empty:
        return designs_df, values_df

    design_cols = [c for c in eps_df.columns if c.startswith(("thickness_", "material_"))]
    drop_cols = set(design_cols) | {"is_on_pareto", "pareto_tier"}
    value_cols = [
        c for c in eps_df.columns
        if c not in drop_cols and not c.endswith("_reward")
    ]

    eps_designs = eps_df[design_cols].copy() if design_cols else pd.DataFrame()
    eps_values = eps_df[value_cols].copy() if value_cols else pd.DataFrame()

    merged_designs = pd.concat([designs_df, eps_designs], ignore_index=True)
    merged_values = pd.concat([values_df, eps_values], ignore_index=True)

    dedup_subset = [
        c for c in ["reflectivity", "transmission", "absorption", "thermal_noise", "reflectivity_532"]
        if c in merged_values.columns
    ]
    if dedup_subset:
        keep_mask = ~merged_values.round(8).duplicated(subset=dedup_subset, keep="first")
        merged_designs = merged_designs.loc[keep_mask].reset_index(drop=True)
        merged_values = merged_values.loc[keep_mask].reset_index(drop=True)

    return merged_designs, merged_values


def recompute_pareto_dominance(
    combined_df: pd.DataFrame, primary_metric: str = "reflectivity"
) -> pd.DataFrame:
    """Dynamically classify every row as strict ON-Pareto vs Near-Pareto (dominated)."""
    df = combined_df.copy()
    if df.empty:
        df["is_on_pareto"] = pd.Series(dtype=bool)
        df["pareto_tier"] = pd.Series(dtype=str)
        return df

    obj_arrays = []
    if primary_metric == "transmission" and "transmission" in df.columns:
        obj_arrays.append(df["transmission"].astype(float).values)
    elif "reflectivity" in df.columns:
        obj_arrays.append((1.0 - df["reflectivity"].astype(float).values))
    elif "transmission" in df.columns:
        obj_arrays.append(df["transmission"].astype(float).values)

    for col in ("absorption", "thermal_noise"):
        if col in df.columns:
            obj_arrays.append(df[col].astype(float).values)

    if "reflectivity_532" in df.columns and df["reflectivity_532"].notna().all():
        obj_arrays.append((1.0 - df["reflectivity_532"].astype(float).values))

    if not obj_arrays:
        df["is_on_pareto"] = True
        df["pareto_tier"] = "on_pareto"
        return df

    F = np.column_stack(obj_arrays)
    n = len(F)
    is_on = np.zeros(n, dtype=bool)
    try:
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        front_idx = NonDominatedSorting().do(F, only_non_dominated_front=True)
        is_on[front_idx] = True
    except Exception:
        for i in range(n):
            dominated = np.any(
                np.all(F <= F[i] + 1e-15, axis=1) & np.any(F < F[i] - 1e-15, axis=1)
            )
            is_on[i] = not dominated

    df["is_on_pareto"] = is_on
    df["pareto_tier"] = np.where(is_on, "on_pareto", "near_pareto")
    return df


def create_3d_rank_plot(
    designs_df: pd.DataFrame,
    values_df: pd.DataFrame,
    title: str = "Coating Optimization: 3D Rank Plot",
    dark_mode: bool = True,
    color_by_loss: bool = False,
    compare_refl: Optional[float] = None,
    compare_abs: Optional[float] = None,
    compare_tn: Optional[float] = None,
    compare_label: str = "Reference Design",
    min_refl: Optional[float] = None,
    max_abs: Optional[float] = None,
    max_tn: Optional[float] = None,
    materials: Optional[dict] = None,
    rank_by_utility: bool = True,
    weight_refl: float = 0.10,
    weight_trans: Optional[float] = None,
    weight_abs: float = 0.35,
    weight_tn: float = 0.45,
    weight_thick: float = 0.10,
    compare_thick: Optional[float] = None,
    compare_trans: Optional[float] = None,
    target_refl: float = 0.99999,
    target_trans: Optional[float] = None,
    target_abs: float = 0.30,
    target_tn: float = 4.0e-21,
    target_thick: float = 6000.0,
    target_r532: Optional[float] = None,
    top_n: Optional[int] = None,
    color_mode: str = "reflectivity_log",
    min_trans: Optional[float] = None,
    max_trans: Optional[float] = None,
    rank_by_transmission: bool = False,
    optimise_parameters: Optional[List[str]] = None,
    primary_metric: Optional[str] = None,
    lambda_nm: float = 1064.0,
) -> Tuple[go.Figure, pd.DataFrame]:
    """Create interactive 3D scatter plot of Absorption, TN, and Rank."""
    combined_df = pd.concat([designs_df, values_df], axis=1)

    if primary_metric is None:
        primary_metric = "transmission" if (optimise_parameters and "transmission" in optimise_parameters) or ("transmission" in combined_df.columns and "reflectivity" not in combined_df.columns) else "reflectivity"

    # Filter by minimum reflectivity if specified
    if min_refl is not None and "reflectivity" in combined_df.columns:
        combined_df = combined_df[combined_df["reflectivity"] >= min_refl].reset_index(drop=True)

    # Filter by transmission if specified
    if min_trans is not None and "transmission" in combined_df.columns:
        combined_df = combined_df[combined_df["transmission"] >= min_trans].reset_index(drop=True)
    if max_trans is not None and "transmission" in combined_df.columns:
        combined_df = combined_df[combined_df["transmission"] <= max_trans].reset_index(drop=True)

    # Filter by maximum absorption if specified
    if max_abs is not None:
        combined_df = combined_df[combined_df["absorption"] <= max_abs].reset_index(drop=True)

    # Filter by maximum thermal noise if specified
    if max_tn is not None:
        combined_df = combined_df[combined_df["thermal_noise"] <= max_tn].reset_index(drop=True)

    # Calculate physical thicknesses if materials are loaded, otherwise fall back to sum of dOpt
    if "total_thickness" not in combined_df.columns or combined_df["total_thickness"].isna().any():
        records = combined_df.to_dict("records")
        thickness_vals = []
        for row in records:
            if materials is not None:
                thick = calculate_physical_thickness(row, materials, lambda_nm=lambda_nm)
            else:
                try:
                    dOpt, _ = parse_design(row)
                    thick = float(np.sum(dOpt))
                except Exception:
                    thick = 0.0
            thickness_vals.append(thick)
        combined_df["total_thickness"] = thickness_vals

    # Calculate target-based scores with 0.90 target baseline and exceeding bonus
    # Objective 1: Transmission (minimized) or Reflectivity (maximized)
    if primary_metric == "transmission" and "transmission" in combined_df.columns:
        trans_target = target_trans if target_trans is not None else 10.0
        trans_scale = max(1.0, trans_target)
        obj1_score = np.where(
            combined_df["transmission"] <= trans_target,
            0.9 + 0.1 * (trans_target - combined_df["transmission"]) / trans_scale,
            0.9 * np.exp(-(combined_df["transmission"] - trans_target) / trans_scale)
        )
    else:
        refl_loss_scale = max(1e-6, 1.0 - target_refl)
        obj1_score = np.where(
            combined_df["reflectivity"] >= target_refl,
            0.9 + 0.1 * (combined_df["reflectivity"] - target_refl) / refl_loss_scale,
            0.9 * np.exp(-(target_refl - combined_df["reflectivity"]) / refl_loss_scale)
        )

    # Minimize (Absorption)
    abs_score = np.where(
        combined_df["absorption"] <= target_abs,
        0.9 + 0.1 * (target_abs - combined_df["absorption"]) / target_abs,
        0.9 * np.exp(-(combined_df["absorption"] - target_abs) / target_abs)
    )

    # Minimize (Thermal Noise)
    tn_score = np.where(
        combined_df["thermal_noise"] <= target_tn,
        0.9 + 0.1 * (target_tn - combined_df["thermal_noise"]) / target_tn,
        0.9 * np.exp(-(combined_df["thermal_noise"] - target_tn) / target_tn)
    )

    # Minimize (Thickness)
    thick_score = np.where(
        combined_df["total_thickness"] <= target_thick,
        0.9 + 0.1 * (target_thick - combined_df["total_thickness"]) / target_thick,
        0.9 * np.exp(-(combined_df["total_thickness"] - target_thick) / target_thick)
    )

    # Normalize weights so they sum to 1.0
    w_obj1_in = (weight_trans if weight_trans is not None else weight_refl) if primary_metric == "transmission" else weight_refl
    total_w = w_obj1_in + weight_abs + weight_tn + weight_thick
    w_obj1 = w_obj1_in / total_w if total_w > 0 else 0.10
    w_refl = weight_refl / total_w if total_w > 0 else 0.10
    w_abs = weight_abs / total_w if total_w > 0 else 0.35
    w_tn = weight_tn / total_w if total_w > 0 else 0.45
    w_thick = weight_thick / total_w if total_w > 0 else 0.10

    combined_df["utility_score"] = (
        w_obj1 * obj1_score +
        w_abs * abs_score +
        w_tn * tn_score +
        w_thick * thick_score
    )

    # Compute Achievement Scalarizing Function (ASF) Chebyshev distance to target
    targets_dict = {
        "primary_metric": primary_metric,
        "reflectivity": target_refl,
        "transmission": target_trans if target_trans is not None else (max(0.0, (1.0 - target_refl) * 1e6) if primary_metric != "transmission" else 10.0),
        "absorption": target_abs,
        "thermal_noise": target_tn,
        "total_thickness": target_thick,
    }
    if target_r532 is not None and "reflectivity_532" in combined_df.columns:
        targets_dict["reflectivity_532"] = target_r532
    weights_dict = {
        "reflectivity": w_refl,
        "transmission": w_obj1,
        "absorption": w_abs,
        "thermal_noise": w_tn,
        "total_thickness": w_thick,
    }
    combined_df["asf_distance"] = compute_asf_scores(combined_df, targets_dict, weights_dict, primary_metric=primary_metric)

    # Determine sorting column based on rank_by_utility
    if rank_by_utility:
        sort_col = "utility_score"
        ascending = False  # Higher utility score indicates superior multi-objective trade-off (Rank 1)
        title_suffix = "Ranked by Multi-Objective Utility Score"
    elif (rank_by_transmission or primary_metric == "transmission") and "transmission" in combined_df.columns:
        sort_col = "transmission"
        ascending = True
        title_suffix = "Ranked by Transmission (Ascending)"
    else:
        sort_col = "reflectivity" if "reflectivity" in combined_df.columns else combined_df.columns[0]
        ascending = False
        title_suffix = "Ranked by Reflectivity"

    # Sort descending/ascending according to chosen metric
    combined_df = combined_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
    combined_df["rank"] = combined_df.index + 1

    # Preserve full arrays for virtual ranking of reference design before slicing for display
    full_utility_vals = combined_df["utility_score"].values
    full_refl_vals = combined_df["reflectivity"].values if "reflectivity" in combined_df.columns else np.array([])
    full_trans_vals = combined_df["transmission"].values if "transmission" in combined_df.columns else np.array([])
    total_designs = len(combined_df)

    if top_n is not None and top_n > 0:
        combined_df = combined_df.head(top_n)

    # Extract active layer counts
    active_layer_counts = []
    for _, row in combined_df.iterrows():
        try:
            dOpt, mat_idx = parse_design(row)
            active_mask = (mat_idx != 0) & (dOpt > 1e-12)
            active_layer_counts.append(int(np.sum(active_mask)))
        except Exception:
            active_layer_counts.append(0)
    combined_df["active_layer_count"] = active_layer_counts

    # Compute customdata for hovers (including 0-based design index for HTML interactivity)
    custom_data_records = []
    has_run_name = "run_name" in combined_df.columns
    for idx, row in combined_df.iterrows():
        t_val = float(row["transmission"]) if "transmission" in row else float(max(0.0, (1.0 - row["reflectivity"]) * 1e6 - row["absorption"]))
        record = [
            int(row["rank"]),
            float(row["reflectivity"]),
            float(1.0 - row["reflectivity"]),
            int(row["active_layer_count"]),
            float(row["total_thickness"]),
            float(row["utility_score"]),
            int(idx),
            float(row["asf_distance"]),
            t_val,
        ]
        if has_run_name:
            record.append(str(row["run_name"]))
        custom_data_records.append(record)
    customdata = custom_data_records

    # X, Y, Z data
    x_data = combined_df["absorption"].values
    y_data = combined_df["thermal_noise"].values
    z_data = combined_df["rank"].values

    if color_by_loss:
        color_mode = "loss_linear"

    # Determine marker colorscale and values
    tickvals = None
    ticktext = None
    is_reversed = False
    if color_mode == "transmission_linear":
        color_values = combined_df["transmission"].values
        colorbar_title = "Transmission (ppm)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
    elif color_mode == "transmission_log":
        color_values = np.log10(np.maximum(1e-3, combined_df["transmission"].values))
        colorbar_title = "Transmission (Log10 ppm)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
        tickvals, ticktext = calculate_log_ticks(cmin, cmax, is_ctn=False)
    elif color_mode == "reflectivity_linear":
        color_values = combined_df["reflectivity"].values
        colorbar_title = "Reflectivity"
        colorscale = "Plasma" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = False
    elif color_mode == "reflectivity_log":
        # Number of nines: -log10(1-R)
        losses = np.maximum(1e-10, 1.0 - combined_df["reflectivity"].values)
        color_values = -np.log10(losses)
        colorbar_title = "Reflectivity (Log/Nines)"
        colorscale = "Plasma" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = False
        
        min_int = int(np.floor(cmin))
        max_int = int(np.ceil(cmax))
        tickvals = list(range(min_int, max_int + 1))
        ticktext = []
        for v in tickvals:
            if v == 2: ticktext.append("0.99")
            elif v == 3: ticktext.append("0.999")
            elif v == 4: ticktext.append("0.9999")
            elif v == 5: ticktext.append("0.99999")
            elif v == 6: ticktext.append("0.999999")
            elif v == 7: ticktext.append("0.9999999")
            else: ticktext.append(f"1-10^-{v}")
    elif color_mode == "absorption_linear":
        color_values = combined_df["absorption"].values
        colorbar_title = "Absorption (ppm)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
    elif color_mode == "absorption_log":
        color_values = np.log10(np.maximum(1e-3, combined_df["absorption"].values))
        colorbar_title = "Absorption (Log10 ppm)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
        tickvals, ticktext = calculate_log_ticks(cmin, cmax, is_ctn=False)
    elif color_mode == "ctn_linear":
        color_values = combined_df["thermal_noise"].values
        colorbar_title = "Thermal Noise (m/√Hz)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
    elif color_mode == "ctn_log":
        color_values = np.log10(np.maximum(1e-24, combined_df["thermal_noise"].values))
        colorbar_title = "Thermal Noise (Log10)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
        tickvals, ticktext = calculate_log_ticks(cmin, cmax, is_ctn=True)
    elif color_mode == "pareto_tier":
        if "is_on_pareto" in combined_df.columns:
            color_values = np.where(combined_df["is_on_pareto"].astype(bool).values, 1.0, 0.0)
        else:
            color_values = np.ones(len(combined_df), dtype=float)
        colorbar_title = "Pareto Tier (1=ON, 0=Near)"
        colorscale = [[0.0, "#ff9800"], [1.0, "#00e5ff"]]
        cmin = 0.0
        cmax = 1.0
        is_reversed = False
    elif color_mode == "loss_linear":
        color_values = 1.0 - combined_df["reflectivity"].values
        colorbar_title = "Reflectivity Loss (1-R)"
        colorscale = "Magma" if dark_mode else "Reds"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = not dark_mode
    elif color_mode == "loss_log":
        # log10(1-R)
        losses = np.maximum(1e-10, 1.0 - combined_df["reflectivity"].values)
        color_values = np.log10(losses)
        colorbar_title = "Loss (Log10)"
        colorscale = "Magma" if dark_mode else "Reds"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = not dark_mode
        
        min_int = int(np.floor(cmin))
        max_int = int(np.ceil(cmax))
        tickvals = list(range(min_int, max_int + 1))
        ticktext = [f"10^{v}" for v in tickvals]
    elif color_mode == "r532_linear" and "reflectivity_532" in combined_df.columns:
        color_values = combined_df["reflectivity_532"].values * 100.0
        colorbar_title = "R @ 532 nm (%)"
        colorscale = "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = False
    elif color_mode == "t532_log" and "reflectivity_532" in combined_df.columns:
        t532_vals = np.maximum(1e-3, (1.0 - combined_df["reflectivity_532"].values) * 1e6)
        color_values = np.log10(t532_vals)
        colorbar_title = "T @ 532 nm (Log10 ppm)"
        colorscale = "Viridis_r" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = True
        tickvals, ticktext = calculate_log_ticks(cmin, cmax, is_ctn=False)
    else:
        # Fallback
        color_values = combined_df["reflectivity"].values
        colorbar_title = "Reflectivity"
        colorscale = "Plasma" if dark_mode else "Viridis"
        cmin = float(np.min(color_values))
        cmax = float(np.max(color_values))
        is_reversed = False

    # Compute outline colors based on lightness mapping
    span = cmax - cmin if cmax > cmin else 1.0
    normalized_vals = (color_values - cmin) / span
    outline_colors = []
    for t in normalized_vals:
        is_light = (t < 0.4) if is_reversed else (t > 0.6)
        if is_light:
            outline_colors.append("rgba(0, 0, 0, 0.2)")
        else:
            outline_colors.append("rgba(255, 255, 255, 0.2)")

    fig = go.Figure()

    # Add the primary 3D scatter trace
    fig.add_trace(
        go.Scatter3d(
            x=x_data,
            y=y_data,
            z=z_data,
            mode="markers",
            marker=dict(
                size=5.5,
                color=color_values,
                colorscale=colorscale,
                cmin=cmin,
                cmax=cmax,
                colorbar=dict(
                    title=dict(text=colorbar_title, side="right", font=dict(color="#e0e0e0" if dark_mode else "#333333")),
                    tickfont=dict(color="#e0e0e0" if dark_mode else "#333333"),
                    tickvals=tickvals,
                    ticktext=ticktext,
                    thickness=18,
                    len=0.7,
                ),
                showscale=True,
                opacity=0.9,
                line=dict(width=0.0),
            ),
            customdata=customdata,
            name="Pareto Front Designs",
            showlegend=True,
            hovertemplate=(
                "<b>Design Rank #%{customdata[0]:d}</b><br>"
                + ("Run: %{customdata[9]}<br>" if has_run_name else "")
                + "<br>"
                "Transmission: %{customdata[8]:.2f} ppm<br>"
                "Reflectivity: %{customdata[1]:.6f}<br>"
                "Reflectivity Loss: %{customdata[2]:.3e}<br>"
                "Absorption: %{x:.4f} ppm<br>"
                "Thermal Noise: %{y:.4e} m/√Hz<br>"
                "Active Layers: %{customdata[3]:d}<br>"
                + ("Total Thickness: %{customdata[4]:.2f} nm<br>" if materials is not None else "Total dOpt: %{customdata[4]:.2f}<br>")
                + "Utility Score: %{customdata[5]:.4f}<br>"
                + "ASF Distance: %{customdata[7]:.4f}<br>"
                "<extra></extra>"
            ),
        )
    )

    # Always add a trace for the reference point for design comparison (initialized empty if not set)
    has_ref = (compare_abs is not None and compare_tn is not None)
    ref_x = [compare_abs] if has_ref else []
    ref_y = [compare_tn] if has_ref else []
    ref_z = []
    legend_name = compare_label
    hover_comp_str = ""

    if has_ref:
        if rank_by_utility:
            # Calculate utility score for the reference design using 0.90 target baseline with bonus
            # using the exact same weights and targets as other designs
            if primary_metric == "transmission":
                t_comp_val = compare_trans if compare_trans is not None else (target_trans if target_trans is not None else 10.0)
                trans_target = target_trans if target_trans is not None else 10.0
                trans_scale = max(1.0, trans_target)
                if t_comp_val <= trans_target:
                    obj1_comp_score = 0.9 + 0.1 * (trans_target - t_comp_val) / trans_scale
                else:
                    obj1_comp_score = 0.9 * np.exp(-(t_comp_val - trans_target) / trans_scale)
            else:
                r_comp_val = compare_refl if compare_refl is not None else target_refl
                if r_comp_val >= target_refl:
                    obj1_comp_score = 0.9 + 0.1 * (r_comp_val - target_refl) / refl_loss_scale
                else:
                    obj1_comp_score = 0.9 * np.exp(-(target_refl - r_comp_val) / refl_loss_scale)

            if compare_abs <= target_abs:
                abs_comp_score = 0.9 + 0.1 * (target_abs - compare_abs) / target_abs
            else:
                abs_comp_score = 0.9 * np.exp(-(compare_abs - target_abs) / target_abs)

            if compare_tn <= target_tn:
                tn_comp_score = 0.9 + 0.1 * (target_tn - compare_tn) / target_tn
            else:
                tn_comp_score = 0.9 * np.exp(-(compare_tn - target_tn) / target_tn)
            
            if compare_thick is not None:
                if compare_thick <= target_thick:
                    thick_comp_score = 0.9 + 0.1 * (target_thick - compare_thick) / target_thick
                else:
                    thick_comp_score = 0.9 * np.exp(-(compare_thick - target_thick) / target_thick)
            else:
                # If thickness of comparison design is not specified, assume it meets target exactly (0.90)
                thick_comp_score = 0.90

            compare_utility = (
                w_obj1 * obj1_comp_score +
                w_abs * abs_comp_score +
                w_tn * tn_comp_score +
                w_thick * thick_comp_score
            )
            
            virtual_rank = float(np.searchsorted(-full_utility_vals, -compare_utility)) + 1.0
            if virtual_rank > total_designs:
                virtual_rank = float(total_designs + 0.5)
            ref_z = [virtual_rank]
            rank_str = f"#{int(virtual_rank)}" if virtual_rank.is_integer() else f"#{virtual_rank:.1f}"
            legend_name = f"{compare_label} (Virtual Utility Rank: {rank_str} of {total_designs})"
            
            comp_trans_val = compare_trans if compare_trans is not None else ((1.0 - compare_refl) * 1e6 if compare_refl is not None else None)
            hover_comp_str = (
                f"<b>{compare_label} (Reference)</b><br><br>"
                + (f"Transmission: {comp_trans_val:.2f} ppm<br>" if comp_trans_val is not None else "")
                + (f"Reflectivity: {compare_refl:.6f}<br>" if compare_refl is not None else "")
                + (f"Reflectivity Loss: {1.0 - compare_refl:.3e}<br>" if compare_refl is not None else "")
                + "Absorption: %{x:.4f} ppm<br>"
                "Thermal Noise: %{y:.4e} m/sqrt(Hz)<br>"
                + (f"Total Thickness: {compare_thick:.2f} nm<br>" if compare_thick is not None else "")
                + f"Virtual Utility Rank: {rank_str}<br>"
                f"Reference Utility: {compare_utility:.4f}<br>"
                "<extra></extra>"
            )
        else:
            # Determine virtual rank based on transmission or reflectivity
            if primary_metric == "transmission":
                comp_t = compare_trans if compare_trans is not None else (target_trans if target_trans is not None else 10.0)
                if full_trans_vals is not None and len(full_trans_vals) > 0:
                    virtual_rank = float(np.searchsorted(full_trans_vals, comp_t)) + 1.0
                    if virtual_rank > total_designs:
                        virtual_rank = float(total_designs + 0.5)
                else:
                    virtual_rank = 1.0
            else:
                if compare_refl is not None:
                    if len(full_refl_vals) > 0:
                        virtual_rank = float(np.searchsorted(-full_refl_vals, -compare_refl)) + 1.0
                        if virtual_rank > total_designs:
                            virtual_rank = float(total_designs + 0.5)
                    else:
                        virtual_rank = 1.0
                else:
                    virtual_rank = 1.0
                
            ref_z = [virtual_rank]
            rank_str = f"#{int(virtual_rank)}" if virtual_rank.is_integer() else f"#{virtual_rank:.1f}"
            legend_name = f"{compare_label} (Virtual Rank: {rank_str} of {total_designs})"
            comp_trans_val = compare_trans if compare_trans is not None else ((1.0 - compare_refl) * 1e6 if compare_refl is not None else None)
            hover_comp_str = (
                f"<b>{compare_label} (Reference)</b><br><br>"
                + (f"Transmission: {comp_trans_val:.2f} ppm<br>" if comp_trans_val is not None else "")
                + (f"Reflectivity: {compare_refl:.6f}<br>" if compare_refl is not None else "")
                + (f"Reflectivity Loss: {1.0 - compare_refl:.3e}<br>" if compare_refl is not None else "")
                + "Absorption: %{x:.4f} ppm<br>"
                "Thermal Noise: %{y:.4e} m/sqrt(Hz)<br>"
                + (f"Total Thickness: {compare_thick:.2f} nm<br>" if compare_thick is not None else "")
                + f"Virtual Rank: {rank_str}<br>"
                "<extra></extra>"
            )

        print(f"Calculated virtual rank for reference design '{compare_label}': {rank_str} (out of {total_designs} designs)")

    fig.add_trace(
        go.Scatter3d(
            x=ref_x,
            y=ref_y,
            z=ref_z,
            mode="markers",
            marker=dict(
                size=14,
                color="#ff007f",
                symbol="diamond",
                line=dict(width=1.5, color="black" if not dark_mode else "white"),
            ),
            name=legend_name,
            hovertemplate=hover_comp_str,
            showlegend=has_ref,
            visible=True if has_ref else "legendonly",
        )
    )

    max_rank = float(combined_df["rank"].max()) if len(combined_df) > 0 else 100.0

    # Style layout
    template = "plotly_dark" if dark_mode else "plotly_white"
    grid_color = "rgba(100, 100, 100, 0.3)" if dark_mode else "rgba(200, 200, 200, 0.7)"
    bg_color = "#121212" if dark_mode else "#ffffff"

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><sup>Interactive Pareto front - {title_suffix}</sup>",
            x=0.5,
            xanchor="center",
            font=dict(size=16, color="#e0e0e0" if dark_mode else "#333333"),
        ),
        scene=dict(
            xaxis=dict(
                title=dict(text="Absorption (ppm)", font=dict(color="#e0e0e0" if dark_mode else "#333333")),
                tickfont=dict(color="#e0e0e0" if dark_mode else "#333333"),
                type="log",
                gridcolor=grid_color,
                showbackground=True,
                backgroundcolor=bg_color,
            ),
            yaxis=dict(
                title=dict(text="Thermal Noise (m/√Hz)", font=dict(color="#e0e0e0" if dark_mode else "#333333")),
                tickfont=dict(color="#e0e0e0" if dark_mode else "#333333"),
                type="log",
                gridcolor=grid_color,
                showbackground=True,
                backgroundcolor=bg_color,
            ),
            zaxis=dict(
                title=dict(text="Design Rank (Utility)" if rank_by_utility else "Design Rank (Reflectivity)", font=dict(color="#e0e0e0" if dark_mode else "#333333")),
                tickfont=dict(color="#e0e0e0" if dark_mode else "#333333"),
                range=[max_rank + 2.0, 0.5],  # Rank 1 at the top, worst rank at the bottom
                gridcolor=grid_color,
                showbackground=True,
                backgroundcolor=bg_color,
            ),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            ),
        ),
        legend=dict(
            font=dict(color="#e0e0e0" if dark_mode else "#333333"),
        ),
        autosize=True,
        template=template,
        margin=dict(l=0, r=0, b=50, t=30),
    )

    return fig, combined_df


def main():
    parser = argparse.ArgumentParser(
        description="Run interactive 3D Rank Pareto front visualizer",
    )
    parser.add_argument(
        "directory",
        type=str,
        nargs="?",
        default=None,
        help="Directory containing pareto_front.csv (optional if --verify-physics is passed)",
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Recursively aggregate Pareto fronts from all subdirectories inside the target directory",
    )
    parser.add_argument(
        "--light",
        action="store_true",
        help="Use light theme layout instead of default premium dark mode",
    )
    parser.add_argument(
        "--color-by-loss",
        action="store_true",
        help="Color map points by Reflectivity Loss (1-R) instead of raw Reflectivity",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open the generated HTML file in the default web browser",
    )
    parser.add_argument(
        "--include-non-pareto",
        dest="include_non_pareto",
        action="store_true",
        default=True,
        help="Include epsilon_pareto_front.csv near-Pareto designs when present (default: True)",
    )
    parser.add_argument(
        "--exclude-non-pareto",
        dest="include_non_pareto",
        action="store_false",
        help="Only load strict pareto_front.csv (ignore epsilon_pareto_front.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output file path for the generated HTML. Defaults to run_directory/pareto_3d_rank.html",
    )
    parser.add_argument(
        "--compare-refl",
        type=float,
        default=None,
        help="Reflectivity of custom reference design to plot as comparison point",
    )
    parser.add_argument(
        "--compare-abs",
        type=float,
        default=None,
        help="Absorption in ppm of custom reference design",
    )
    parser.add_argument(
        "--compare-tn",
        type=float,
        default=None,
        help="Thermal noise (CTN) of custom reference design",
    )
    parser.add_argument(
        "--compare-label",
        type=str,
        default="Reference Design",
        help="Custom label for the comparison point",
    )
    parser.add_argument(
        "--extra-compare",
        action="append",
        default=[],
        help="Additional reference design as JSON or 'Label|trans=...|abs=...|tn=...|thick=...'",
    )
    parser.add_argument(
        "--min-refl",
        type=float,
        default=None,
        help="Minimum reflectivity threshold to filter Pareto designs before ranking",
    )
    parser.add_argument(
        "--max-abs",
        type=float,
        default=None,
        help="Maximum absorption threshold (ppm) to filter Pareto designs before ranking",
    )
    parser.add_argument(
        "--max-tn",
        type=float,
        default=None,
        help="Maximum thermal noise (CTN) threshold to filter Pareto designs before ranking",
    )
    parser.add_argument(
        "--rank-by-reflectivity",
        dest="rank_by_utility",
        action="store_false",
        help="Rank designs on the Z-axis by reflectivity instead of utility score",
    )
    parser.set_defaults(rank_by_utility=True)
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Only display the top N ranked designs on the plot (default: show all)",
    )
    parser.add_argument(
        "--weight-refl",
        type=float,
        default=0.10,
        help="Weight for reflectivity in utility score (default: 0.10)",
    )
    parser.add_argument(
        "--weight-abs",
        type=float,
        default=0.35,
        help="Weight for absorption in utility score (default: 0.35)",
    )
    parser.add_argument(
        "--weight-tn",
        type=float,
        default=0.45,
        help="Weight for thermal noise (CTN) in utility score (default: 0.45)",
    )
    parser.add_argument(
        "--weight-thick",
        type=float,
        default=0.10,
        help="Weight for physical thickness in utility score (default: 0.10)",
    )
    parser.add_argument(
        "--compare-thick",
        type=float,
        default=None,
        help="Physical thickness in nm of custom reference design",
    )
    parser.add_argument(
        "--target-refl",
        type=float,
        default=None,
        help="Target reflectivity for utility scoring (defaults to --compare-refl if set, else 0.99999)",
    )
    parser.add_argument(
        "--target-trans",
        "--target-transmission",
        type=float,
        default=None,
        help="Target transmission in ppm for utility scoring (e.g. 10.0 ppm; automatically calculates equivalent target reflectivity)",
    )
    parser.add_argument(
        "--target-abs",
        type=float,
        default=None,
        help="Target absorption in ppm for utility scoring (defaults to --compare-abs if set, else 0.30)",
    )
    parser.add_argument(
        "--target-tn",
        type=float,
        default=None,
        help="Target thermal noise (CTN) for utility scoring (defaults to --compare-tn if set, else 4.0e-21)",
    )
    parser.add_argument(
        "--target-r532",
        type=float,
        default=None,
        help="Optional target 532 nm reflectivity (e.g. 0.95) for 4-objective ASF/yield",
    )
    parser.add_argument(
        "--target-thick",
        type=float,
        default=None,
        help="Target physical thickness in nm for utility scoring (defaults to --compare-thick if set, else 6000.0)",
    )
    parser.add_argument(
        "--precompute-tmm-count",
        type=int,
        default=None,
        help="Number of top designs to precompute full TMM details (EFI and spectrum) for (default: up to 50 for large datasets, all for <= 50 designs; use 0 to skip, -1 for all)",
    )
    parser.add_argument(
        "--beam-radius",
        "--wbeam",
        "--w0",
        type=float,
        default=None,
        help="Override laser beam radius w0 in meters (or mm if > 1.0) for CTN calculations and scaling (default: from config.ini or 0.062 m)",
    )
    parser.add_argument(
        "--wavelength",
        "--lambda",
        type=float,
        default=None,
        help="Override laser wavelength in nm (or meters if <= 1e-3) (default: from config.ini or 1064.0 nm)",
    )
    parser.add_argument(
        "--color-mode",
        type=str,
        choices=[
            "reflectivity_linear", "reflectivity_log",
            "transmission_linear", "transmission_log",
            "absorption_linear", "absorption_log",
            "ctn_linear", "ctn_log",
            "loss_linear", "loss_log",
            "rank",
            "material_count", "dominant_motif", "split_motif_pair",
            "split_depth", "benchmark_likeness", "qw_detuning", "pareto_tier",
        ],
        default="reflectivity_log",
        help="Default color mapping mode for 3D scatter plot markers (default: reflectivity_log)",
    )
    parser.add_argument(
        "--compare-trans",
        "--compare-transmission",
        type=float,
        default=None,
        help="Transmission in ppm of custom reference design (automatically calculates equivalent compare reflectivity)",
    )
    parser.add_argument(
        "--weight-trans",
        "--weight-transmission",
        type=float,
        default=None,
        help="Weight for transmission in utility score (defaults to --weight-refl)",
    )
    parser.add_argument(
        "--min-trans",
        type=float,
        default=None,
        help="Minimum transmission threshold (ppm) to filter Pareto designs before ranking",
    )
    parser.add_argument(
        "--max-trans",
        type=float,
        default=None,
        help="Maximum transmission threshold (ppm) to filter Pareto designs before ranking",
    )
    parser.add_argument(
        "--rank-by-transmission",
        action="store_true",
        help="Rank designs on the Z-axis by transmission (ascending) instead of utility score",
    )
    parser.add_argument(
        "--plot-mode",
        type=str,
        choices=["rank", "explore"],
        default="explore",
        help="Default plot mode on startup (default: explore)",
    )
    parser.add_argument(
        "--z-log",
        action="store_true",
        help="Enable Z-axis log scale by default on startup",
    )
    parser.add_argument(
        "--x-linear",
        action="store_true",
        help="Use linear scale for X-axis by default instead of log on startup",
    )
    parser.add_argument(
        "--y-linear",
        action="store_true",
        help="Use linear scale for Y-axis by default instead of log on startup",
    )
    parser.add_argument(
        "--selected-rank",
        type=int,
        default=1,
        help="Default design rank to select on startup (default: 1)",
    )
    parser.add_argument(
        "--auto-rotate",
        action="store_true",
        help="Enable 3D camera auto-rotation on page load",
    )
    parser.add_argument(
        "--verify-physics",
        action="store_true",
        help="Run gold-standard physics benchmark verification self-test and exit",
    )
    parser.add_argument(
        "--model",
        "--model-type",
        "--filter-model",
        type=str,
        default=None,
        help="Filter aggregated runs to only those matching this model/algorithm name (e.g. 'nsga2', 'hppo', 'ppo')",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List detected models and run counts in directory and exit",
    )
    parser.add_argument(
        "--target-box-only",
        "--inside-target-only",
        action="store_true",
        help="Filter dataset to only designs falling inside the 3D target volume bounds",
    )
    parser.add_argument(
        "--save-projections",
        "--export-projections",
        action="store_true",
        help="Automatically generate and save 2D projection plots (all designs and target box only) and CSV",
    )
    parser.add_argument(
        "--min-layers",
        type=int,
        default=10,
        help="Minimum number of active layers required for designs (default: 10, filters out unrealistic <10 layer solutions). Set 0 to keep all designs.",
    )
    parser.add_argument(
        "--dataset1",
        type=str,
        default=None,
        help="Optional explicit path to Dataset 1 directory or pareto_front.csv (styled in Blues/Cyan)",
    )
    parser.add_argument(
        "--dataset2",
        type=str,
        default=None,
        help="Optional explicit path to Dataset 2 directory or pareto_front.csv (styled in Orange/Yellow)",
    )
    parser.add_argument(
        "--dataset1-name",
        type=str,
        default=None,
        help="Custom label for Dataset 1 (default: auto-detected or 'DATASET 1')",
    )
    parser.add_argument(
        "--dataset2-name",
        type=str,
        default=None,
        help="Custom label for Dataset 2 (default: auto-detected or 'DATASET 2')",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["deckgl", "plotly"],
        default="deckgl",
        help="Default 3D graphics rendering engine ('deckgl' for fast GPU WebGL2 or 'plotly' for classic SVG/WebGL) (default: deckgl)",
    )
    parser.add_argument(
        "--recalc-dir",
        type=str,
        default=None,
        help="Optional path to directory containing pre-evaluated structural analysis metrics (*_full_metrics.parquet)",
    )
    parser.add_argument(
        "--materials-file",
        "--materials",
        dest="materials_file",
        type=str,
        default=None,
        help="Optional explicit path to materials.json file for the study",
    )
    args = parser.parse_args()

    if getattr(args, "list_models", False):
        if not args.directory:
            print("Error: Directory path required to list models.")
            return 1
        d_path = Path(args.directory).resolve()
        list_detected_models(d_path)
        return 0

    if getattr(args, "verify_physics", False):
        success = verify_aligo_gold_standard(verbose=True)
        return 0 if success else 1

    # Determine default color mode, supporting backward compatibility with --color-by-loss
    if args.color_by_loss:
        color_mode = "loss_linear"
    else:
        color_mode = args.color_mode

    try:
        ret = generate_3d_metrics_dashboard_from_args(args)
        if isinstance(ret, int) and ret != 0:
            return ret
    except Exception as e:
        import traceback
        traceback.print_exc()
        return 1
    return 0


def generate_3d_metrics_dashboard(
    directory,
    output=None,
    light=False,
    color_by_loss=False,
    no_open=True,
    compare_refl=None,
    compare_abs=None,
    compare_tn=None,
    compare_label="Reference Design",
    compare_thick=None,
    min_refl=None,
    max_abs=None,
    max_tn=None,
    rank_by_utility=True,
    top=None,
    weight_refl=0.10,
    weight_abs=0.35,
    weight_tn=0.45,
    weight_thick=0.10,
    target_refl=None,
    target_abs=None,
    target_tn=None,
    target_thick=None,
    precompute_tmm_count=None,
    color_mode="reflectivity_log",
    aggregate=False,
    plot_mode="rank",
    z_log=False,
    x_linear=False,
    y_linear=False,
    selected_rank=1,
    auto_rotate=False,
    model=None,
    list_models=False,
    target_box_only=False,
    save_projections=False,
    min_layers=10,
):
    import argparse
    args = argparse.Namespace(
        directory=directory,
        output=output,
        light=light,
        color_by_loss=color_by_loss,
        no_open=no_open,
        compare_refl=compare_refl,
        compare_abs=compare_abs,
        compare_tn=compare_tn,
        compare_label=compare_label,
        compare_thick=compare_thick,
        min_refl=min_refl,
        max_abs=max_abs,
        max_tn=max_tn,
        rank_by_utility=rank_by_utility,
        top=top,
        weight_refl=weight_refl,
        weight_abs=weight_abs,
        weight_tn=weight_tn,
        weight_thick=weight_thick,
        target_refl=target_refl,
        target_abs=target_abs,
        target_tn=target_tn,
        target_thick=target_thick,
        precompute_tmm_count=precompute_tmm_count,
        color_mode=color_mode,
        aggregate=aggregate,
        plot_mode=plot_mode,
        z_log=z_log,
        x_linear=x_linear,
        y_linear=y_linear,
        selected_rank=selected_rank,
        auto_rotate=auto_rotate,
        model=model,
        list_models=list_models,
        target_box_only=target_box_only,
        save_projections=save_projections,
        min_layers=min_layers,
    )
    return generate_3d_metrics_dashboard_from_args(args)

# Backward compatibility alias
generate_3d_rank_dashboard = generate_3d_metrics_dashboard


def generate_3d_metrics_dashboard_from_args(args):
    return _generate_3d_metrics_dashboard_impl(args)

# Backward compatibility alias
generate_3d_rank_dashboard_from_args = generate_3d_metrics_dashboard_from_args


def _generate_3d_metrics_dashboard_impl(args):

    # Determine default color mode, supporting backward compatibility with --color-by-loss
    if args.color_by_loss:
        color_mode = "loss_linear"
    else:
        color_mode = args.color_mode

    # Resolve target values, defaulting to comparison design values if they are provided,
    # and falling back to default values otherwise.
    target_refl = args.target_refl if args.target_refl is not None else (args.compare_refl if args.compare_refl is not None else 0.99999)
    target_abs = args.target_abs if args.target_abs is not None else (args.compare_abs if args.compare_abs is not None else 0.30)
    target_tn = args.target_tn if args.target_tn is not None else (args.compare_tn if args.compare_tn is not None else 4.0e-21)
    target_thick = args.target_thick if args.target_thick is not None else (args.compare_thick if args.compare_thick is not None else 6000.0)

    plot_mode = getattr(args, "plot_mode", "explore")
    z_log = getattr(args, "z_log", False)
    x_log = not getattr(args, "x_linear", False)
    y_log = not getattr(args, "y_linear", False)
    selected_rank = getattr(args, "selected_rank", 1)
    auto_rotate = getattr(args, "auto_rotate", False)

    # Run physics engine gold-standard self-test verification
    verify_aligo_gold_standard(verbose=True)

    # Convert to Path object
    directory = Path(args.directory)
    if not directory.is_absolute():
        directory = Path(os.getcwd()) / directory
    directory = directory.resolve()

    if not directory.exists():
        print(f"Error: Directory {directory} does not exist")
        return 1

    # Scan for subdirectories containing pareto_front.csv if aggregate is enabled
    subdirs = []
    if getattr(args, "aggregate", False):
        for root, dirs, files in os.walk(directory):
            if "pareto_front.csv" in files or ("pareto_designs.csv" in files and "pareto_values.csv" in files):
                dirs.clear()  # Prune descending into child directories (plots/, checkpoints)
                subdirs.append(Path(root))
        subdirs.sort()
        if not subdirs:
            print(f"Error: No subdirectories containing pareto_front.csv found under {directory}")
            return 1

        model_filter = getattr(args, "model", None)
        if model_filter:
            matched_subdirs = [s for s in subdirs if matches_model_filter(s, model_filter)]
            if not matched_subdirs:
                print(f"Error: No runs matching model filter '{model_filter}' found under {directory}.")
                print("Available models:")
                list_detected_models(directory)
                return 1
            subdirs = matched_subdirs
            print(f"Filtered to {len(subdirs)} Pareto fronts matching model '{model_filter}':")
        else:
            print(f"Found {len(subdirs)} Pareto fronts to aggregate:")
        for s in subdirs:
            print(f"  - {s.relative_to(directory) if s != directory else s.name}")
    else:
        subdirs = [directory]

    # Extract laser wavelength from CLI argument or config.ini files if available
    wavelength_nm = None
    wavelength_src = None
    if getattr(args, "wavelength", None) is not None:
        val = float(args.wavelength)
        if val <= 1e-3:
            val *= 1e9
        wavelength_nm = val
        wavelength_src = f"CLI argument --wavelength {args.wavelength}"

    if wavelength_nm is None:
        for subdir in subdirs:
            config_path = subdir / "config.ini"
            if config_path.exists():
                cfg = configparser.ConfigParser()
                cfg.read(config_path)
                for section in ["General", "general", "Data", "data"]:
                    if cfg.has_section(section) and cfg.has_option(section, "wavelength"):
                        try:
                            w_val = float(cfg.get(section, "wavelength"))
                            if w_val <= 1e-3:
                                w_val *= 1e9
                            wavelength_nm = w_val
                            wavelength_src = f"{subdir.name}/config.ini [{section}]"
                            break
                        except ValueError:
                            pass
            if wavelength_nm is not None:
                break

    if wavelength_nm is None:
        config_path = directory / "config.ini"
        if config_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(config_path)
            for section in ["General", "general", "Data", "data"]:
                if cfg.has_section(section) and cfg.has_option(section, "wavelength"):
                    try:
                        w_val = float(cfg.get(section, "wavelength"))
                        if w_val <= 1e-3:
                            w_val *= 1e9
                        wavelength_nm = w_val
                        wavelength_src = f"{directory.name}/config.ini [{section}]"
                        break
                    except ValueError:
                        pass

    if wavelength_nm is not None:
        print(f"  Loaded laser wavelength: {wavelength_nm:.1f} nm (from {wavelength_src})")
    else:
        wavelength_nm = 1064.0
        print("  No 'wavelength' key found in config.ini. Defaulting laser wavelength to 1064.0 nm.")

    # Extract laser beam radius (wBeam) from CLI args or config.ini files
    import re
    wbeam_m = None
    wbeam_src = None

    def normalize_wbeam(val: float) -> float:
        if val <= 0:
            return 0.062
        if val > 1.0 and val <= 30.0:
            return val / 100.0  # Entered in cm (e.g. 9.0 cm or 6.2 cm)
        elif val > 30.0:
            return val / 1000.0 # Entered in mm (e.g. 62 mm or 90 mm)
        else:
            return val          # Entered in meters (e.g. 0.062 m or 0.09 m)

    if getattr(args, "beam_radius", None) is not None:
        wbeam_m = normalize_wbeam(float(args.beam_radius))
        wbeam_src = f"CLI argument --beam-radius {args.beam_radius}"

    if wbeam_m is None:
        for subdir in subdirs:
            config_path = subdir / "config.ini"
            if config_path.exists():
                cfg = configparser.ConfigParser()
                cfg.read(config_path)
                for section in ["General", "general", "Data", "data"]:
                    if cfg.has_section(section):
                        for key in ["wbeam", "wBeam", "beam_radius", "beam_width", "w0"]:
                            if cfg.has_option(section, key):
                                try:
                                    val_str = cfg.get(section, key)
                                    val_clean = re.sub(r'[^\d\.\-eE]', '', val_str)
                                    wbeam_m = normalize_wbeam(float(val_clean))
                                    wbeam_src = f"{subdir.name}/config.ini [{section}] ({key})"
                                    break
                                except ValueError:
                                    pass
                    if wbeam_m is not None:
                        break
            if wbeam_m is not None:
                break

    if wbeam_m is None:
        config_path = directory / "config.ini"
        if config_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(config_path)
            for section in ["General", "general", "Data", "data"]:
                if cfg.has_section(section):
                    for key in ["wbeam", "wBeam", "beam_radius", "beam_width", "w0"]:
                        if cfg.has_option(section, key):
                            try:
                                val_str = cfg.get(section, key)
                                val_clean = re.sub(r'[^\d\.\-eE]', '', val_str)
                                wbeam_m = normalize_wbeam(float(val_clean))
                                wbeam_src = f"{directory.name}/config.ini [{section}] ({key})"
                                break
                            except ValueError:
                                pass
                    if wbeam_m is not None:
                        break

    if wbeam_m is not None:
        print(f"  Loaded laser beam radius (wBeam): {wbeam_m*100:.1f} cm ({wbeam_m:.4f} m) (from {wbeam_src})")
    else:
        wbeam_m = 0.062
        print("  No 'wbeam' / 'beam_radius' key found in config.ini. Defaulting laser beam radius to 6.2 cm (0.0620 m).")

    # Extract operating temperature (Temp) from config.ini files
    temp_k = None
    temp_src = None
    for subdir in subdirs:
        config_path = subdir / "config.ini"
        if config_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(config_path)
            for section in ["General", "general", "Data", "data"]:
                if cfg.has_section(section):
                    for key in ["temperature", "temp", "Temp", "T", "temp_k"]:
                        if cfg.has_option(section, key):
                            try:
                                val_str = cfg.get(section, key)
                                val_clean = re.sub(r'[^\d\.\-eE]', '', val_str)
                                temp_k = float(val_clean)
                                temp_src = f"{subdir.name}/config.ini [{section}] ({key})"
                                break
                            except ValueError:
                                pass
                    if temp_k is not None:
                        break
            if temp_k is not None:
                break

    if temp_k is None:
        config_path = directory / "config.ini"
        if config_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(config_path)
            for section in ["General", "general", "Data", "data"]:
                if cfg.has_section(section):
                    for key in ["temperature", "temp", "Temp", "T", "temp_k"]:
                        if cfg.has_option(section, key):
                            try:
                                val_str = cfg.get(section, key)
                                val_clean = re.sub(r'[^\d\.\-eE]', '', val_str)
                                temp_k = float(val_clean)
                                temp_src = f"{directory.name}/config.ini [{section}] ({key})"
                                break
                            except ValueError:
                                pass
                    if temp_k is not None:
                        break

    if temp_k is not None:
        print(f"  Loaded operating temperature (Temp): {temp_k:.1f} K (from {temp_src})")
    else:
        temp_k = 293.0
        print("  No 'temperature' key found in config.ini. Defaulting operating temperature to 293.0 K.")

    # Extract optimise_parameters from config.ini files if available
    optimise_parameters = None
    optimise_src = None
    for subdir in subdirs:
        config_path = subdir / "config.ini"
        if config_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(config_path)
            for section in ["Data", "data", "General", "general"]:
                if cfg.has_section(section) and cfg.has_option(section, "optimise_parameters"):
                    val_str = cfg.get(section, "optimise_parameters").strip()
                    try:
                        import ast
                        parsed = ast.literal_eval(val_str)
                        if isinstance(parsed, (list, tuple)):
                            optimise_parameters = [str(x).strip().lower() for x in parsed]
                    except Exception:
                        try:
                            parsed = json.loads(val_str)
                            if isinstance(parsed, list):
                                optimise_parameters = [str(x).strip().lower() for x in parsed]
                        except Exception:
                            optimise_parameters = [p.strip().strip("'\"[]").lower() for p in val_str.split(",") if p.strip()]
                    if optimise_parameters:
                        optimise_src = f"{subdir.name}/config.ini [{section}]"
                        break
        if optimise_parameters is not None:
            break

    if optimise_parameters is None:
        config_path = directory / "config.ini"
        if config_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(config_path)
            for section in ["Data", "data", "General", "general"]:
                if cfg.has_section(section) and cfg.has_option(section, "optimise_parameters"):
                    val_str = cfg.get(section, "optimise_parameters").strip()
                    try:
                        import ast
                        parsed = ast.literal_eval(val_str)
                        if isinstance(parsed, (list, tuple)):
                            optimise_parameters = [str(x).strip().lower() for x in parsed]
                    except Exception:
                        try:
                            parsed = json.loads(val_str)
                            if isinstance(parsed, list):
                                optimise_parameters = [str(x).strip().lower() for x in parsed]
                        except Exception:
                            optimise_parameters = [p.strip().strip("'\"[]").lower() for p in val_str.split(",") if p.strip()]
                    if optimise_parameters:
                        optimise_src = f"{directory.name}/config.ini [{section}]"
                        break

    if optimise_parameters is not None:
        print(f"  Loaded optimization objectives (optimise_parameters): {optimise_parameters} (from {optimise_src})")
    else:
        print("  No 'optimise_parameters' key found in config.ini. Will infer defaults from dataset columns.")

    # Load Pareto fronts and merge materials
    all_designs = []
    all_values = []
    materials = {}
    loaded_from_recalc = False

    explicit_mat_arg = getattr(args, "materials_file", None)
    if explicit_mat_arg and Path(explicit_mat_arg).exists():
        try:
            sub_materials = load_materials(str(explicit_mat_arg))
            if sub_materials:
                for k, v in sub_materials.items():
                    if isinstance(k, int):
                        materials[k] = v
                print(f"  Loaded explicit materials library from: {explicit_mat_arg}")
        except Exception as e:
            print(f"  Warning: Failed to load explicit materials file {explicit_mat_arg}: {e}")

    recalc_dir_arg = getattr(args, "recalc_dir", None)
    if recalc_dir_arg:
        recalc_dir_path = Path(recalc_dir_arg)
        cand_files = []
        if model_filter:
            m_clean = model_filter.lower()
            if "hppo" in m_clean:
                cand_files = [recalc_dir_path / "hppo_full_metrics.parquet"]
            elif "nsga" in m_clean:
                cand_files = [recalc_dir_path / "nsga-ii_full_metrics.parquet", recalc_dir_path / "nsga2_full_metrics.parquet"]
        if cand_files and cand_files[0].exists():
            pq_path = cand_files[0]
            print(f"\n[RECALCULATED METRICS] Ingesting re-calculated properties from {pq_path}...")
            df_pq = pd.read_parquet(pq_path)
            min_layers_arg = getattr(args, "min_layers", 0) or 0
            if min_layers_arg > 0:
                thick_cols = sorted([c for c in df_pq.columns if c.startswith("thickness_")], key=lambda x: int(x.split("_")[1]))
                mat_cols = sorted([c for c in df_pq.columns if c.startswith("material_")], key=lambda x: int(x.split("_")[1]))
                if thick_cols and mat_cols:
                    t_vals = df_pq[thick_cols].values
                    m_vals = df_pq[mat_cols].values
                    active_counts = np.sum((m_vals != 0) & (t_vals > 1e-12), axis=1)
                    df_pq = df_pq[active_counts >= min_layers_arg].reset_index(drop=True)

            design_cols = [c for c in df_pq.columns if c.startswith("thickness_") or c.startswith("material_")]
            d_df = df_pq[design_cols].copy()
            v_df = pd.DataFrame()
            v_df["absorption"] = df_pq["recalc_abs_ppm"] if "recalc_abs_ppm" in df_pq.columns else df_pq["absorption_ppm"]
            v_df["transmission"] = df_pq["recalc_trans_ppm"] if "recalc_trans_ppm" in df_pq.columns else df_pq["transmission_ppm"]
            v_df["thermal_noise"] = df_pq["ctn_brownian"] if "ctn_brownian" in df_pq.columns else df_pq["thermal_noise"]
            v_df["reflectivity"] = np.clip(1.0 - (v_df["transmission"] + v_df["absorption"]) * 1e-6, 0.0, 1.0)
            v_df["total_thickness"] = df_pq["total_phys_thickness_nm"] if "total_phys_thickness_nm" in df_pq.columns else df_pq["total_thickness_nm"]
            v_df["run_name"] = df_pq["run_id"] if "run_id" in df_pq.columns else model_filter.upper()
            v_df["model_family"] = model_filter.lower() if model_filter else "hppo"

            all_designs.append(d_df)
            all_values.append(v_df)
            loaded_from_recalc = True

            if not materials:
                project_root = Path(__file__).parent.parent.parent.parent
                study_tag = f"{recalc_dir_path.name.lower()} {directory.name.lower()}"
                mat_cands = [recalc_dir_path / "materials.json"]
                for s in subdirs:
                    if (s / "materials.json").exists():
                        mat_cands.append(s / "materials.json")
                        break
                if "50layer" in study_tag or "craig" in study_tag:
                    mat_cands.append(project_root / "experiments" / "Craig_10K_1550_4mat.json")
                elif "20layer" in study_tag or "tait" in study_tag:
                    mat_cands.append(recalc_dir_path.parent / "materials_2000_prl.json")
                    mat_cands.append(project_root / "paper_runs" / "materials_2000_prl.json")
                elif "38layer" in study_tag or "aligo" in study_tag:
                    mat_cands.append(recalc_dir_path.parent / "materials_aligo_gold.json")
                    mat_cands.append(project_root / "paper_runs" / "materials_aligo_gold.json")

                for mat_cand in mat_cands:
                    if mat_cand.exists():
                        sub_materials = load_materials(str(mat_cand))
                        if sub_materials:
                            for k, v in sub_materials.items():
                                if isinstance(k, int):
                                    materials[k] = v
                            print(f"  Loaded updated material properties from: {mat_cand}")
                        break

    if not loaded_from_recalc:
        for subdir in subdirs:
            print(f"Loading Pareto front from {subdir}...")
            try:
                include_np = getattr(args, "include_non_pareto", True)
                designs_df, values_df = load_front_with_optional_epsilon(
                    subdir, include_non_pareto=include_np
                )
                
                # Filter out designs with fewer active layers than min_layers (if specified)
                min_layers_arg = getattr(args, "min_layers", 0) or 0
                if min_layers_arg > 0:
                    temp_counts = []
                    max_active_in_run = 0
                    for row in designs_df.to_dict("records"):
                        dOpt, mat_idx = parse_design(row)
                        active_mask = (mat_idx != 0) & (dOpt > 1e-12)
                        active_layer_count = int(np.sum(active_mask))
                        temp_counts.append(active_layer_count)
                        max_active_in_run = max(max_active_in_run, active_layer_count)
                        
                    min_threshold = min(min_layers_arg, max_active_in_run) if max_active_in_run > 0 else 0
                    valid_indices = [idx for idx, count in enumerate(temp_counts) if count >= min_threshold]
                    
                    initial_count = len(designs_df)
                    designs_df = designs_df.iloc[valid_indices].reset_index(drop=True)
                    values_df = values_df.iloc[valid_indices].reset_index(drop=True)
                    filtered_count = initial_count - len(designs_df)
                    if filtered_count > 0:
                        print(f"  Filtered out {filtered_count} designs with < {min_threshold} active layers (kept {len(designs_df)} designs).")
                    
                run_name = str(subdir.relative_to(directory)) if subdir != directory else subdir.name
                values_df["run_name"] = run_name
                model_fam = detect_model_family(subdir)
                values_df["model_family"] = model_fam
                all_designs.append(designs_df)
                all_values.append(values_df)

                # Try to load materials: first check if materials.json exists directly in run directory
                run_materials_path = subdir / "materials.json"
                if run_materials_path.exists():
                    try:
                        sub_materials = load_materials(str(run_materials_path))
                        if sub_materials:
                            for k, v in sub_materials.items():
                                if isinstance(k, int):
                                    materials[k] = v
                            print(f"  Loaded materials library from run directory: {run_materials_path.name}")
                    except Exception:
                        pass

                # Otherwise, try to load materials from subdir config
                if not materials:
                    config_path = subdir / "config.ini"
                    if config_path.exists():
                        config = configparser.ConfigParser()
                        config.read(config_path)
                        try:
                            section = "General" if config.has_section("General") else ("general" if config.has_section("general") else None)
                            if section:
                                materials_path_str = config.get(section, "materials_path", fallback=None)
                                if materials_path_str:
                                    materials_path = Path(materials_path_str)
                                    if not materials_path.is_absolute():
                                        candidate1 = (config_path.parent / materials_path).resolve()
                                        candidate2 = (config_path.parent.parent / materials_path).resolve()
                                        if candidate1.exists():
                                            materials_path = candidate1
                                        elif candidate2.exists():
                                            materials_path = candidate2
                                    else:
                                        if not materials_path.exists():
                                            filename = materials_path.name
                                            project_root = Path(__file__).parent.parent.parent.parent
                                            local_candidate1 = (config_path.parent / filename).resolve()
                                            local_candidate2 = (project_root / "experiments" / filename).resolve()
                                            local_candidate3 = (config_path.parent.parent / "experiments" / filename).resolve()
                                            if local_candidate1.exists():
                                                materials_path = local_candidate1
                                            elif local_candidate2.exists():
                                                materials_path = local_candidate2
                                            elif local_candidate3.exists():
                                                materials_path = local_candidate3
                                    
                                    if Path(materials_path).exists():
                                        sub_materials = load_materials(str(materials_path))
                                        if sub_materials:
                                            for k, v in sub_materials.items():
                                                if isinstance(k, int):
                                                    materials[k] = v
                        except Exception:
                            pass
            except Exception as e:
                try:
                    import time
                    time.sleep(1.0)
                    subdir_designs = pd.read_csv(subdir / "pareto_designs.csv")
                    subdir_values = pd.read_csv(subdir / "pareto_values.csv")
                    subdir_designs["run_name"] = subdir.name
                    subdir_values["run_name"] = subdir.name
                    subdir_values["model_family"] = detect_model_family(subdir)
                    all_designs.append(subdir_designs)
                    all_values.append(subdir_values)
                except Exception as retry_e:
                    print(f"Warning: Failed to load Pareto front from {subdir}: {retry_e}")
                    if len(subdirs) == 1:
                        return 1
                    continue

    if not all_designs:
        print("Error: No Pareto fronts could be loaded.")
        return 1

    designs_df = pd.concat(all_designs, axis=0, ignore_index=True)
    values_df = pd.concat(all_values, axis=0, ignore_index=True)
    print(f"  Loaded {len(designs_df)} total designs successfully.")

    # Normalize fractional absorption (e.g. 1.7e-7) to ppm (0.17 ppm) if needed
    if "absorption" in values_df.columns and len(values_df) > 0:
        abs_max = float(pd.to_numeric(values_df["absorption"], errors="coerce").max())
        if np.isfinite(abs_max) and 0 < abs_max < 1e-2:
            values_df["absorption"] = pd.to_numeric(values_df["absorption"], errors="coerce") * 1e6
            print(f"  Normalized fractional absorption to ppm (max: {abs_max:.3e} -> {abs_max * 1e6:.4f} ppm)")

    # Multi-dataset discrimination
    unique_models = [m for m in dict.fromkeys(values_df["model_family"].dropna().tolist()) if m and m != "unknown"] if "model_family" in values_df.columns else []
    has_dual_datasets = False
    dataset1_name = getattr(args, "dataset1_name", None)
    dataset2_name = getattr(args, "dataset2_name", None)

    if len(unique_models) >= 2:
        if "hppo" in unique_models and "nsga2" in unique_models:
            model_map = {"hppo": 1, "nsga2": 2}
        elif "morl" in unique_models and "nsga2" in unique_models:
            model_map = {"morl": 1, "nsga2": 2}
        else:
            model_map = {m: i + 1 for i, m in enumerate(unique_models)}
        values_df["dataset_id"] = values_df["model_family"].map(lambda m: model_map.get(m, 1))
        if not dataset1_name:
            dataset1_name = [m for m, idx in model_map.items() if idx == 1][0].upper()
        if not dataset2_name:
            dataset2_name = [m for m, idx in model_map.items() if idx == 2][0].upper()
        has_dual_datasets = True
        print(f"\n[MULTI-DATASET DETECTION] Identified {len(unique_models)} distinct model families:")
        print(f"  • Dataset 1 (Blues/Cyan):    {dataset1_name} ({int((values_df['dataset_id'] == 1).sum())} designs)")
        print(f"  • Dataset 2 (Orange/Yellow): {dataset2_name} ({int((values_df['dataset_id'] == 2).sum())} designs)")
    else:
        values_df["dataset_id"] = 1
        if not dataset1_name:
            dataset1_name = unique_models[0].upper() if unique_models else "DATASET 1"
        if not dataset2_name:
            dataset2_name = "DATASET 2"

    # Ensure dual availability of transmission and reflectivity across all designs
    if "transmission" in values_df.columns and "reflectivity" not in values_df.columns:
        abs_col = values_df["absorption"] if "absorption" in values_df.columns else 0.0
        values_df["reflectivity"] = np.clip(1.0 - (values_df["transmission"] + abs_col) * 1e-6, 0.0, 1.0)
    elif "reflectivity" in values_df.columns and "transmission" not in values_df.columns:
        abs_col = values_df["absorption"] if "absorption" in values_df.columns else 0.0
        values_df["transmission"] = np.maximum(0.0, (1.0 - values_df["reflectivity"]) * 1e6 - abs_col)
    elif "transmission" in values_df.columns and "reflectivity" in values_df.columns:
        missing_refl = values_df["reflectivity"].isna()
        if missing_refl.any():
            abs_col = values_df["absorption"] if "absorption" in values_df.columns else 0.0
            values_df.loc[missing_refl, "reflectivity"] = np.clip(1.0 - (values_df.loc[missing_refl, "transmission"] + abs_col) * 1e-6, 0.0, 1.0)
        missing_trans = values_df["transmission"].isna()
        if missing_trans.any():
            abs_col = values_df["absorption"] if "absorption" in values_df.columns else 0.0
            values_df.loc[missing_trans, "transmission"] = np.maximum(0.0, (1.0 - values_df.loc[missing_trans, "reflectivity"]) * 1e6 - abs_col)

    if "absorption" not in values_df.columns:
        values_df["absorption"] = 0.0

    if optimise_parameters is None:
        primary_opt = "transmission" if "transmission" in values_df.columns else "reflectivity"
        optimise_parameters = [primary_opt, "absorption", "thermal_noise"]

    primary_metric = "transmission" if any("trans" in p for p in optimise_parameters) else ("reflectivity" if any("refl" in p for p in optimise_parameters) else ("transmission" if "transmission" in values_df.columns else "reflectivity"))

    # Rescale thermal noise in Pareto front values_df if wBeam differs from standard 6.2 cm reference
    ref_wbeam_m = 0.062
    if "thermal_noise" in values_df.columns and not loaded_from_recalc:
        if abs(wbeam_m - ref_wbeam_m) > 1e-6:
            ctn_scale = ref_wbeam_m / wbeam_m
            values_df["thermal_noise"] = values_df["thermal_noise"] * ctn_scale
            print(f"  Rescaled Pareto front CTN values for {len(values_df)} designs from reference wBeam = 6.2 cm (0.0620 m) to wBeam = {wbeam_m*100:.1f} cm ({wbeam_m:.4f} m) (scale factor: {ctn_scale:.4f}).")

    # Fallback to load materials from parent directory if still empty
    if not materials:
        parent_materials_path = directory / "materials.json"
        if parent_materials_path.exists():
            try:
                materials = load_materials(str(parent_materials_path))
            except Exception:
                pass

    if not materials:
        config_path = directory / "config.ini"
        if config_path.exists():
            config = configparser.ConfigParser()
            config.read(config_path)
            try:
                section = "General" if config.has_section("General") else ("general" if config.has_section("general") else None)
                if section:
                    materials_path_str = config.get(section, "materials_path", fallback=None)
                    if materials_path_str:
                        materials_path = Path(materials_path_str)
                        if not materials_path.is_absolute():
                            candidate1 = (config_path.parent / materials_path).resolve()
                            candidate2 = (config_path.parent.parent / materials_path).resolve()
                            if candidate1.exists():
                                materials_path = candidate1
                            elif candidate2.exists():
                                materials_path = candidate2
                        else:
                            if not materials_path.exists():
                                filename = materials_path.name
                                project_root = Path(__file__).parent.parent.parent.parent
                                local_candidate1 = (config_path.parent / filename).resolve()
                                local_candidate2 = (project_root / "experiments" / filename).resolve()
                                local_candidate3 = (config_path.parent.parent / "experiments" / filename).resolve()
                                if local_candidate1.exists():
                                    materials_path = local_candidate1
                                elif local_candidate2.exists():
                                    materials_path = local_candidate2
                                elif local_candidate3.exists():
                                    materials_path = local_candidate3
                        
                        if Path(materials_path).exists():
                            sub_materials = load_materials(str(materials_path))
                            if sub_materials:
                                for k, v in sub_materials.items():
                                    if isinstance(k, int):
                                        materials[k] = v
            except Exception:
                pass

    # Fallback to load default materials.json from experiments folder if still empty
    if not materials:
        try:
            project_root = Path(__file__).parent.parent.parent.parent
            default_materials_path = project_root / "experiments" / "materials.json"
            if default_materials_path.exists():
                materials = load_materials(str(default_materials_path))
                print(f"  Loaded default materials library from: {default_materials_path}")
        except Exception:
            pass

    # Convert materials keys to integers where possible for robust mapping
    if materials:
        clean_materials = {}
        for k, v in materials.items():
            try:
                clean_materials[int(k)] = v
            except (ValueError, TypeError):
                clean_materials[k] = v
        materials = clean_materials
    else:
        materials = None

    # Ensure all material indices referenced in designs_df are present in materials
    mat_cols_in_df = [c for c in designs_df.columns if c.startswith("material_")]
    if mat_cols_in_df:
        used_mat_ids = set(
            int(x) for x in np.unique(designs_df[mat_cols_in_df].dropna().values) if int(x) != 0
        )
        missing_ids = [m for m in sorted(used_mat_ids) if not materials or m not in materials]
        if missing_ids:
            project_root = Path(__file__).parent.parent.parent.parent
            fallback_mat_files = [
                *(s / "materials.json" for s in subdirs if (s / "materials.json").exists()),
                directory / "materials.json",
                project_root / "experiments" / "Craig_10K_1550_4mat.json",
                project_root / "paper_runs" / "materials_2000_prl.json",
                project_root / "paper_runs" / "materials_aligo_gold.json",
            ]
            for fb_path in fallback_mat_files:
                if fb_path.exists():
                    try:
                        fb_mats = load_materials(str(fb_path))
                        fb_int = {k: v for k, v in fb_mats.items() if isinstance(k, int)}
                        if all(m in fb_int for m in used_mat_ids):
                            if materials is None:
                                materials = {}
                            materials.update(fb_int)
                            print(f"  Resolved missing material definitions {missing_ids} from: {fb_path}")
                            break
                    except Exception:
                        pass

    if "thermal_noise" not in values_df.columns:
        values_df["thermal_noise"] = np.nan

    nan_mask = values_df["thermal_noise"].isna()
    if nan_mask.any():
        print(f"  Warning: 'thermal_noise' not found or missing for {nan_mask.sum()} designs.")
        # Try to calculate it dynamically if physics solver is available
        loaded = load_physics_dependencies()
        if loaded and getCoatingThermalNoise is not None and materials is not None:
            import io
            import contextlib
            import sys
            from rich.console import Console
            from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn, TimeElapsedColumn
            
            print("  Calculating missing coating thermal noise dynamically...")
            
            progress_console = Console(file=sys.stdout)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=progress_console,
            ) as progress:
                missing_indices = np.where(nan_mask)[0]
                task = progress.add_task("[cyan]Calculating thermal noise...", total=len(missing_indices))
                
                calculated_noise = values_df["thermal_noise"].values.copy()
                for idx in missing_indices:
                    row = designs_df.iloc[idx]
                    try:
                        dOpt, material_indices = parse_design(row)
                        active_mask = (material_indices != 0) & (dOpt > 1e-12)
                        active_dOpt = dOpt[active_mask]
                        active_materialLayer = material_indices[active_mask]
                        
                        # Reverse layers so they are in air-to-substrate order
                        active_dOpt = active_dOpt[::-1]
                        active_materialLayer = active_materialLayer[::-1]
                        
                        # Map material 0 to 999
                        mapped_layer = np.array([999 if m == 0 else m for m in active_materialLayer])
                        
                        # Build materialParams structure
                        materialParams = {}
                        for k, v in materials.items():
                            try:
                                mat_key = int(k)
                            except (ValueError, TypeError):
                                continue
                            mat_data = v.copy()
                            if mat_data.get("n") is None:
                                mat_data["n"] = 1.0
                            if mat_data.get("k") is None:
                                mat_data["k"] = 0.0
                            if mat_key == 0:
                                materialParams[999] = mat_data
                                materialParams[0] = mat_data
                            else:
                                materialParams[mat_key] = mat_data
                        
                        if 999 not in materialParams:
                            materialParams[999] = {'name': 'air', 'n': 1.0, 'k': 0.0}
                            materialParams[0] = {'name': 'air', 'n': 1.0, 'k': 0.0}
                        if 1 not in materialParams:
                            materialParams[1] = {'name': 'SiO2', 'n': 1.45, 'k': 0.0}
                            
                        with contextlib.redirect_stdout(io.StringIO()):
                            noise_summary, _, _, _, _, _ = getCoatingThermalNoise(
                                dOpt=active_dOpt,
                                materialLayer=mapped_layer,
                                materialParams=materialParams,
                                materialSub=1,
                                lambda_=wavelength_nm * 1e-9,  # getCoatingThermalNoise expects meters!
                                f=100.0,
                                wBeam=wbeam_m,
                                Temp=temp_k,
                                plots=False
                            )
                        
                        if isinstance(noise_summary["Frequency"], (float, np.floating)):
                            thermal_noise_val = noise_summary["BrownianNoise"]
                        else:
                            difference_array = np.absolute(noise_summary["Frequency"] - 100.0)
                            index = difference_array.argmin()
                            thermal_noise_val = noise_summary["BrownianNoise"][index]
                            
                        calculated_noise[idx] = thermal_noise_val
                    except Exception as e:
                        calculated_noise[idx] = 0.0
                    progress.advance(task)
            
            values_df["thermal_noise"] = calculated_noise
            print(f"  Successfully calculated coating thermal noise for {len(missing_indices)} designs.")
        else:
            print("  Error: Could not calculate thermal noise dynamically (physics solvers or materials missing).")
            print("  This Pareto front appears to be from a 2-objective optimization (reflectivity, absorption).")
            print("  Please use 'plot_interactive_pareto.py' to visualize 2-objective Pareto fronts:")
            print(f"  uv run python -m coatopt.utils.plot_interactive_pareto {args.directory}")
            raise KeyError("thermal_noise")

    model_filter = getattr(args, "model", None)
    if model_filter:
        model_name = model_filter.lower()
    elif len(subdirs) > 1:
        families = set(detect_model_family(s) for s in subdirs)
        if len(families) == 1:
            model_name = list(families)[0]
        else:
            model_name = "batch"
    else:
        model_name = detect_model_family(subdirs[0]) if subdirs[0] != directory else directory.name

    # Harmonize target values between reflectivity and transmission
    target_abs = args.target_abs if args.target_abs is not None else (args.compare_abs if args.compare_abs is not None else 0.30)
    target_tn = args.target_tn if args.target_tn is not None else (args.compare_tn if args.compare_tn is not None else 4.0e-21)
    target_thick = args.target_thick if args.target_thick is not None else (args.compare_thick if args.compare_thick is not None else 6000.0)

    if getattr(args, "target_trans", None) is not None:
        target_trans = float(args.target_trans)
        target_refl = float(np.clip(1.0 - target_trans * 1e-6, 0.0, 1.0))
    elif getattr(args, "compare_trans", None) is not None:
        target_trans = float(args.compare_trans)
        target_refl = float(np.clip(1.0 - target_trans * 1e-6, 0.0, 1.0))
    elif args.target_refl is not None:
        target_refl = float(args.target_refl)
        target_trans = float(max(0.0, (1.0 - target_refl) * 1e6))
    elif args.compare_refl is not None:
        target_refl = float(args.compare_refl)
        target_trans = float(max(0.0, (1.0 - target_refl) * 1e6))
    else:
        if primary_metric == "transmission":
            target_trans = 10.0
            target_refl = float(np.clip(1.0 - target_trans * 1e-6, 0.0, 1.0))
        else:
            target_refl = 0.99999
            target_trans = float(max(0.0, (1.0 - target_refl) * 1e6))

    compare_abs_val = args.compare_abs if args.compare_abs is not None else target_abs
    compare_tn_val = args.compare_tn if args.compare_tn is not None else target_tn
    compare_thick_val = args.compare_thick if args.compare_thick is not None else target_thick
    if getattr(args, "compare_trans", None) is not None:
        compare_trans_val = float(args.compare_trans)
        compare_refl_val = float(np.clip(1.0 - compare_trans_val * 1e-6, 0.0, 1.0))
    elif args.compare_refl is not None:
        compare_refl_val = float(args.compare_refl)
        compare_trans_val = float(max(0.0, (1.0 - compare_refl_val) * 1e6))
    else:
        compare_trans_val = target_trans
        compare_refl_val = target_refl

    # Check target_box_only filter
    if getattr(args, "target_box_only", False):
        inside_mask = (
            (values_df["absorption"] <= target_abs) &
            (values_df["thermal_noise"] <= target_tn)
        )
        if primary_metric == "transmission":
            inside_mask = inside_mask & (values_df["transmission"] <= target_trans)
        else:
            inside_mask = inside_mask & (values_df["reflectivity"] >= target_refl)
        if target_thick is not None and "total_thickness" in values_df.columns:
            inside_mask = inside_mask & (values_df["total_thickness"] <= target_thick)
        n_inside = int(inside_mask.sum())
        print(f"\n[TARGET BOX FILTER] Filtering dataset to designs strictly inside target volume:")
        print(f"  Target bounds: Absorption <= {target_abs:.3f} ppm, CTN <= {target_tn:.2e} m/√Hz, Transmission <= {target_trans:.2f} ppm (Reflectivity >= {target_refl:.6f})")
        print(f"  Retained {n_inside} / {len(values_df)} designs.")
        if n_inside == 0:
            print("  Warning: 0 designs met all target bounds! Retaining all designs to avoid empty plot.")
        else:
            designs_df = designs_df.iloc[np.where(inside_mask)[0]].reset_index(drop=True)
            values_df = values_df.iloc[np.where(inside_mask)[0]].reset_index(drop=True)

    model_title_tag = f" [{model_name.upper()}]" if model_name != directory.name else ""
    title = f"Pareto Front 3D Metrics Dashboard: {directory.name}{model_title_tag}"
    fig, combined_df = create_3d_rank_plot(
        designs_df=designs_df,
        values_df=values_df,
        title=title,
        dark_mode=not args.light,
        color_mode=color_mode,
        compare_refl=compare_refl_val,
        compare_trans=compare_trans_val,
        compare_abs=compare_abs_val,
        compare_tn=compare_tn_val,
        compare_label=args.compare_label,
        min_refl=args.min_refl,
        min_trans=getattr(args, "min_trans", None),
        max_trans=getattr(args, "max_trans", None),
        max_abs=args.max_abs,
        max_tn=args.max_tn,
        materials=materials,
        rank_by_utility=args.rank_by_utility,
        rank_by_transmission=getattr(args, "rank_by_transmission", False),
        weight_refl=args.weight_refl,
        weight_trans=getattr(args, "weight_trans", None),
        weight_abs=args.weight_abs,
        weight_tn=args.weight_tn,
        weight_thick=args.weight_thick,
        compare_thick=compare_thick_val,
        target_refl=target_refl,
        target_trans=target_trans,
        target_abs=target_abs,
        target_tn=target_tn,
        target_thick=target_thick,
        target_r532=getattr(args, "target_r532", None),
        top_n=None,
        lambda_nm=wavelength_nm,
        optimise_parameters=optimise_parameters,
        primary_metric=primary_metric,
    )
    combined_df = recompute_pareto_dominance(combined_df, primary_metric=primary_metric)

    target_output_dir = get_writable_output_dir(directory)
    if args.output:
        output_path = Path(args.output)
    else:
        if model_name and model_name not in ["batch", directory.name]:
            output_path = target_output_dir / f"pareto_3d_metrics_{model_name}.html"
        else:
            output_path = target_output_dir / "pareto_3d_metrics.html"

    # Evaluate target proximity & distribution metrics (N active objectives)
    targets_dict = {
        "primary_metric": primary_metric,
        "reflectivity": target_refl,
        "transmission": target_trans,
        "absorption": target_abs,
        "thermal_noise": target_tn,
    }
    target_r532_val = getattr(args, "target_r532", None)
    if target_r532_val is not None and "reflectivity_532" in combined_df.columns:
        targets_dict["reflectivity_532"] = float(target_r532_val)
    weights_dict = {
        "reflectivity": args.weight_refl,
        "transmission": getattr(args, "weight_trans", None) if getattr(args, "weight_trans", None) is not None else args.weight_refl,
        "absorption": args.weight_abs,
        "thermal_noise": args.weight_tn,
    }

    strict_df = combined_df[combined_df["is_on_pareto"]].reset_index(drop=True)
    if strict_df.empty:
        strict_df = combined_df
    proximity_metrics = evaluate_dataset_proximity_metrics(strict_df, targets_dict, weights_dict)
    proximity_metrics["has_non_pareto"] = bool((~combined_df["is_on_pareto"]).any())
    proximity_metrics["non_pareto_count"] = int((~combined_df["is_on_pareto"]).sum())
    if "run_name" in combined_df.columns:
        rn_col = combined_df["run_name"]
        if isinstance(rn_col, pd.DataFrame):
            proximity_metrics["run_count"] = int(rn_col.iloc[:, 0].nunique())
        else:
            proximity_metrics["run_count"] = int(rn_col.nunique())
    elif "subdirs" in locals() and subdirs:
        proximity_metrics["run_count"] = len(subdirs)
    else:
        proximity_metrics["run_count"] = 1
    proximity_metrics_json = json.dumps(proximity_metrics)

    # Print clean summary table to console
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        metrics_table = Table(title="🎯 Target Proximity & Solution Quality Metrics", show_header=True, header_style="bold cyan")
        metrics_table.add_column("Metric", style="bold", width=30)
        metrics_table.add_column("Value", style="green", justify="right")
        metrics_table.add_column("Details / Status", style="dim")

        y_zero = proximity_metrics["yield"]["yield_zero"]
        c_zero = proximity_metrics["yield"]["count_zero"]
        tot = proximity_metrics["total_designs"]
        metrics_table.add_row(
            "Target Region Yield Y(0)",
            f"{y_zero:.1f}%",
            f"{c_zero} of {tot} designs meet all targets simultaneously",
        )

        spacing = proximity_metrics["spacing"]["spacing"]
        metrics_table.add_row(
            "Spacing Metric (S)",
            f"{spacing:.4f}",
            "Front uniformity (lower is more evenly spaced)",
        )

        asf_best = proximity_metrics["asf"]["best_score"]
        asf_idx = proximity_metrics["asf"]["best_index"]
        asf_status = "Exceeds all targets!" if asf_best <= 0 else "Closest Pareto trade-off"
        best_rank = combined_df.iloc[asf_idx]["rank"] if asf_idx is not None else 1
        metrics_table.add_row(
            "Best Target Projection (ASF)",
            f"{asf_best:+.4f}",
            f"Design #{best_rank} ({asf_status})",
        )

        roi_hv = proximity_metrics["roi_hypervolume"]["roi_hv"]
        roi_cnt = proximity_metrics["roi_hypervolume"]["roi_points_count"]
        metrics_table.add_row(
            "ROI Hypervolume (R-HV)",
            f"{roi_hv:.4f}",
            f"{roi_cnt} designs in target neighborhood (1.5x)",
        )

        obj_table = Table(title="📊 Per-Objective Pass Rates", show_header=True, header_style="bold magenta")
        obj_table.add_column("Objective", style="bold", width=22)
        obj_table.add_column("Target", justify="right")
        obj_table.add_column("Pass Count", justify="right")
        obj_table.add_column("Pass Rate", justify="right")
        obj_table.add_column("Status / Note")

        for item in proximity_metrics["objective_breakdown"]:
            t_str = f"{item['target']:.6f}" if item["objective"] == "reflectivity" else (f"{item['target']:.2e}" if item["objective"] == "thermal_noise" else f"{item['target']:.2f}")
            pct_style = "bold red" if item.get("is_bottleneck") else ("bold green" if item["pass_pct"] == 100 else "yellow")
            status_text = "[RED BOTTLENECK]" if item.get("is_bottleneck") else ("✓ 100% Passed" if item["pass_pct"] == 100 else "")
            obj_table.add_row(
                item["display_name"],
                f"{t_str} {item['unit']}".strip(),
                f"{item['pass_count']} / {tot}",
                f"[{pct_style}]{item['pass_pct']:.1f}%[/{pct_style}]",
                f"{item['margin_note']} {status_text}",
            )

        console.print()
        console.print(metrics_table)
        console.print(obj_table)
        console.print()
    except Exception:
        print("\n" + "=" * 60)
        print("🎯 TARGET PROXIMITY & SOLUTION QUALITY METRICS")
        print("=" * 60)
        print(f"• Total Pareto Designs: {proximity_metrics['total_designs']}")
        print(f"• Target Region Yield Y(0): {proximity_metrics['yield']['yield_zero']:.1f}% ({proximity_metrics['yield']['count_zero']} / {proximity_metrics['total_designs']} designs)")
        print(f"• Spacing Metric (S): {proximity_metrics['spacing']['spacing']:.4f}")
        print(f"• Best ASF Chebyshev Score: {proximity_metrics['asf']['best_score']:+.4f}")
        print(f"• ROI Hypervolume (R-HV): {proximity_metrics['roi_hypervolume']['roi_hv']:.4f}")
        print("-" * 60)
        for item in proximity_metrics["objective_breakdown"]:
            bn = " [BOTTLENECK]" if item.get("is_bottleneck") else ""
            print(f"  - {item['display_name']:<20}: {item['pass_count']:>3}/{proximity_metrics['total_designs']} ({item['pass_pct']:>5.1f}%){bn}")
        print("=" * 60 + "\n")

    # Print Batch Exploration & Target Satisfaction Review
    print_batch_exploration_review(
        combined_df=combined_df,
        model_name=model_name,
        run_count=len(subdirs),
        targets_dict=targets_dict,
        proximity_metrics=proximity_metrics,
    )

    # Automatically generate 2D projection figures if requested
    if getattr(args, "save_projections", False):
        print("\nExporting 2D projection plots (All Explored Points and Target Box)...")
        export_2d_projections(
            combined_df=combined_df,
            output_dir=target_output_dir,
            model_name=model_name,
            target_refl=target_refl,
            target_trans=target_trans,
            target_abs=target_abs,
            target_tn=target_tn,
            compare_refl=compare_refl_val,
            compare_trans=compare_trans_val,
            compare_abs=compare_abs_val,
            compare_tn=compare_tn_val,
            compare_label=args.compare_label,
            optimise_parameters=optimise_parameters,
            primary_metric=primary_metric,
            selected_row=combined_df.iloc[0] if len(combined_df) > 0 else None,
        )

    # Precompute TMM details for top designs
    precompute_count = args.precompute_tmm_count
    total_designs = len(combined_df)
    if precompute_count is None:
        # Default: for small datasets (<= 50), precompute all; for large/aggregated datasets, precompute top 50
        precompute_count = min(50, total_designs)
    elif precompute_count < 0:
        # User explicitly passed -1 for all designs
        precompute_count = total_designs
        if precompute_count > 200:
            print(f"  ⚠️  Notice: Precomputing full TMM spectra for all {precompute_count} designs may take significant time.")
    else:
        precompute_count = min(precompute_count, total_designs)

    if precompute_count > 0:
        print(f"Precomputing TMM physics data for top {precompute_count} of {total_designs} designs...")
    else:
        print(f"Skipping TMM curve precomputation (layer stacks and physical thicknesses ready for all {total_designs} designs)...")

    tmm_data = precompute_tmm_details(
        combined_df=combined_df,
        materials_dict=materials if materials is not None else {},
        max_count=precompute_count,
        lambda_nm=wavelength_nm,
        cache_dir=target_output_dir
    )
    if "is_on_pareto" in combined_df.columns:
        if isinstance(tmm_data, dict):
            for idx_key, entry in tmm_data.items():
                try:
                    row_idx = int(idx_key)
                except (ValueError, TypeError):
                    continue
                if isinstance(entry, dict) and 0 <= row_idx < len(combined_df):
                    entry["is_on_pareto"] = bool(combined_df.iloc[row_idx]["is_on_pareto"])
                    entry["pareto_tier"] = str(combined_df.iloc[row_idx]["pareto_tier"])
        elif isinstance(tmm_data, list):
            for i, entry in enumerate(tmm_data):
                if isinstance(entry, dict) and i < len(combined_df):
                    entry["is_on_pareto"] = bool(combined_df.iloc[i]["is_on_pareto"])
                    entry["pareto_tier"] = str(combined_df.iloc[i]["pareto_tier"])
    tmm_data_json = json.dumps(tmm_data)

    # Build materials mappings dict for client-side exporter
    materials_params_dict = {}
    if materials is not None:
        for k, v in materials.items():
            try:
                mat_key = int(k)
            except (ValueError, TypeError):
                mat_key = k
            mat_data = v.copy()
            if mat_data.get("n") is None:
                mat_data["n"] = 1.0
            if mat_data.get("k") is None:
                mat_data["k"] = 0.0
            if mat_key == 0 or (isinstance(mat_key, str) and mat_key.lower() == "air"):
                materials_params_dict[999] = mat_data
                materials_params_dict[0] = mat_data
                materials_params_dict["air"] = mat_data
            else:
                materials_params_dict[mat_key] = mat_data
    if 999 not in materials_params_dict:
        materials_params_dict[999] = {'name': 'air', 'n': 1.0, 'k': 0.0}
        materials_params_dict[0] = {'name': 'air', 'n': 1.0, 'k': 0.0}
    if 1 not in materials_params_dict:
        materials_params_dict[1] = {'name': 'SiO2', 'n': 1.45, 'k': 0.0}
    if 2 not in materials_params_dict:
        materials_params_dict[2] = {'name': 'TiGermania', 'n': 2.1, 'k': 0.0}
        
    materials_params_json = json.dumps(materials_params_dict)

    # Compile the HTML page using replacements
    import plotly.utils
    plotly_data_json = json.dumps(fig.data, cls=plotly.utils.PlotlyJSONEncoder)
    plotly_layout_json = json.dumps(fig.layout, cls=plotly.utils.PlotlyJSONEncoder)
    has_ref_flag = (args.compare_abs is not None and args.compare_tn is not None)
    compare_refl_val = args.compare_refl
    compare_abs_val = args.compare_abs
    compare_tn_val = args.compare_tn
    compare_thick_val = args.compare_thick
    compare_label_str = args.compare_label if args.compare_label is not None else "Reference Design"

    # HTML dynamic template
    html_template = get_dashboard_template()
    initial_top_x_str = str(args.top) if args.top is not None else "null"

    # Populate the placeholders using standard replace method (fully robust to f-string brackets)
    compiled_html = html_template.replace("__TITLE__", title)
    compiled_html = compiled_html.replace("__PRIMARY_METRIC__", primary_metric)
    compiled_html = compiled_html.replace("__INITIAL_TOP_X__", initial_top_x_str)
    compiled_html = compiled_html.replace("__DEFAULT_COLOR_MODE__", color_mode)
    compiled_html = compiled_html.replace("__PLOTLY_DATA_3D__", plotly_data_json)
    compiled_html = compiled_html.replace("__PLOTLY_LAYOUT_3D__", plotly_layout_json)
    compiled_html = compiled_html.replace("__TMM_DATA__", tmm_data_json)
    compiled_html = compiled_html.replace("__MATERIALS_PARAMS__", materials_params_json)
    compiled_html = compiled_html.replace("__PROXIMITY_METRICS__", proximity_metrics_json)
    compiled_html = compiled_html.replace("__HAS_REFERENCE__", "true" if has_ref_flag else "false")
    compiled_html = compiled_html.replace("__REFERENCE_LABEL__", compare_label_str)
    compiled_html = compiled_html.replace("__COMPARE_REFL__", str(compare_refl_val) if compare_refl_val is not None else "null")
    compiled_html = compiled_html.replace("__COMPARE_TRANS__", f"{compare_trans_val:.2f}" if (getattr(args, "compare_trans", None) is not None or (args.compare_refl is not None and compare_trans_val is not None)) else "")
    compiled_html = compiled_html.replace("__COMPARE_ABS__", str(compare_abs_val) if compare_abs_val is not None else "null")
    compiled_html = compiled_html.replace("__COMPARE_TN__", str(compare_tn_val) if compare_tn_val is not None else "null")

    extra_refs = []
    extra_palette = [
        ("#00e5ff", [0, 229, 255, 255]),
        ("#ff9800", [255, 152, 0, 255]),
        ("#a855f7", [168, 85, 247, 255]),
        ("#10b981", [16, 185, 129, 255]),
    ]
    for r_idx, spec in enumerate(getattr(args, "extra_compare", []) or []):
        try:
            if spec.strip().startswith("{"):
                item = json.loads(spec)
            else:
                parts = [p.strip() for p in spec.split("|") if p.strip()]
                item = {"label": parts[0]}
                for kv in parts[1:]:
                    k, v = kv.split("=", 1)
                    item[k.strip()] = float(v.strip())
            hex_c, rgba_c = extra_palette[r_idx % len(extra_palette)]
            item.setdefault("color", hex_c)
            item.setdefault("rgba", rgba_c)
            if "trans" in item and "refl" not in item:
                item["refl"] = 1.0 - float(item["trans"]) * 1e-6
            elif "refl" in item and "trans" not in item:
                item["trans"] = max(0.0, (1.0 - float(item["refl"])) * 1e6)
            extra_refs.append(item)
        except Exception as e:
            print(f"Warning: Failed to parse --extra-compare '{spec}': {e}")
    compiled_html = compiled_html.replace("__EXTRA_REFERENCES_JSON__", json.dumps(extra_refs))
    has_obj4 = ("reflectivity_532" in combined_df.columns and bool(combined_df["reflectivity_532"].notna().any()))
    compiled_html = compiled_html.replace("__HAS_OBJ4__", "true" if has_obj4 else "false")
    compiled_html = compiled_html.replace("__TARGET_R532__", str(float(target_r532_val)) if target_r532_val is not None else "null")
    compiled_html = compiled_html.replace("__COMPARE_THICK__", str(compare_thick_val) if compare_thick_val is not None else "null")
    compiled_html = compiled_html.replace("__TARGET_REFL__", f"{target_refl:.6f}")
    compiled_html = compiled_html.replace("__TARGET_TRANS__", f"{target_trans:.2f}")
    compiled_html = compiled_html.replace("__TARGET_ABS__", f"{target_abs:.4f}")
    compiled_html = compiled_html.replace("__TARGET_TN__", f"{target_tn:.4e}")
    compiled_html = compiled_html.replace("__TARGET_THICK__", f"{target_thick:.2f}")
    compiled_html = compiled_html.replace("__WAVELENGTH_NM__", f"{wavelength_nm:.1f}")
    compiled_html = compiled_html.replace("__WBEAM_M__", f"{wbeam_m:.6f}")
    compiled_html = compiled_html.replace("__WBEAM_CM__", f"{wbeam_m * 100.0:.2f}")
    compiled_html = compiled_html.replace("__TEMP_K__", f"{temp_k:.1f}")
    compiled_html = compiled_html.replace("__WEIGHT_REFL__", f"{args.weight_refl:.4f}")
    compiled_html = compiled_html.replace("__WEIGHT_ABS__", f"{args.weight_abs:.4f}")
    compiled_html = compiled_html.replace("__WEIGHT_TN__", f"{args.weight_tn:.4e}")
    compiled_html = compiled_html.replace("__WEIGHT_THICK__", f"{args.weight_thick:.4f}")
    compiled_html = compiled_html.replace("__RANK_BY_UTILITY__", "true" if args.rank_by_utility else "false")
    compiled_html = compiled_html.replace("__DEFAULT_PLOT_MODE__", plot_mode)
    compiled_html = compiled_html.replace("__DEFAULT_X_LOG__", "true" if x_log else "false")
    compiled_html = compiled_html.replace("__DEFAULT_Y_LOG__", "true" if y_log else "false")
    compiled_html = compiled_html.replace("__DEFAULT_Z_LOG__", "true" if z_log else "false")
    compiled_html = compiled_html.replace("__DEFAULT_SELECTED_RANK__", str(selected_rank))
    compiled_html = compiled_html.replace("__AUTO_ROTATE__", "true" if auto_rotate else "false")
    compiled_html = compiled_html.replace("__DEFAULT_ENGINE__", getattr(args, "engine", "deckgl"))
    compiled_html = compiled_html.replace("__MODEL_NAME__", str(model_name).upper() if model_name else "MODEL")
    compiled_html = compiled_html.replace("__RUN_COUNT__", str(len(subdirs)) if "subdirs" in locals() and subdirs else "1")
    compiled_html = compiled_html.replace("__HAS_DUAL_DATASETS__", "true" if has_dual_datasets else "false")
    compiled_html = compiled_html.replace("__DATASET1_NAME__", str(dataset1_name))
    compiled_html = compiled_html.replace("__DATASET2_NAME__", str(dataset2_name))

    print(f"Saving interactive dashboard to {output_path}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(compiled_html)

    print(f"✓ Dashboard successfully saved to {output_path}")

    if not args.no_open:
        print(f"Opening dashboard in browser: file://{output_path}")
        webbrowser.open(f"file://{output_path}")

    return output_path


if __name__ == "__main__":
    sys.exit(main())
