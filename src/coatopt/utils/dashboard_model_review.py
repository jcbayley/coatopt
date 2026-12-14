"""
Model detection, filtering, and batch exploration review utilities for the 3D dashboard.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd


def detect_model_family(subdir: Path) -> str:
    """Identify the optimization algorithm/model family for a run directory."""
    name_lower = subdir.name.lower()
    if "hppo" in name_lower or "ppo" in name_lower:
        return "hppo"
    elif "nsga" in name_lower:
        return "nsga2"
    elif "morl" in name_lower or "morld" in name_lower:
        return "morl"

    meta_path = subdir / "run_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            algo = meta.get("algorithm", "")
            if algo:
                algo_lower = algo.lower()
                if "hppo" in algo_lower or "ppo" in algo_lower:
                    return "hppo"
                elif "nsga" in algo_lower:
                    return "nsga2"
                elif "morl" in algo_lower or "morld" in algo_lower:
                    return "morl"
                return algo_lower
        except Exception:
            pass
    return "unknown"


def matches_model_filter(subdir: Path, model_filter: str) -> bool:
    """Check whether a subdirectory matches a model filter string."""
    if not model_filter:
        return True
    flt = model_filter.lower().strip()
    if flt in subdir.name.lower():
        return True
    detected = detect_model_family(subdir).lower()
    if flt in detected or detected in flt:
        return True
    meta_path = subdir / "run_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            algo = str(meta.get("algorithm", "")).lower()
            if flt in algo:
                return True
        except Exception:
            pass
    return False


def list_detected_models(directory: Path) -> Dict[str, List[Path]]:
    """Scan directory, print discovered models and run counts, then return."""
    runs_by_model: Dict[str, List[Path]] = {}
    total_runs = 0
    for root, dirs, files in os.walk(directory):
        if "pareto_front.csv" in files:
            dirs.clear()  # Prune descending into child directories (e.g. plots/, checkpoints)
            p = Path(root)
            model = detect_model_family(p)
            runs_by_model.setdefault(model, []).append(p)
            total_runs += 1

    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(
            title=f"Discovered Models in {directory.name} ({total_runs} Total Runs)",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Model / Algorithm", style="bold green", width=22)
        table.add_column("Runs", justify="right", width=8)
        table.add_column("Example Directory", style="dim")

        for model, paths in sorted(runs_by_model.items()):
            rel_example = str(paths[0].relative_to(directory)) if paths[0] != directory else paths[0].name
            table.add_row(model.upper(), str(len(paths)), rel_example)

        console.print(table)
    except Exception:
        print(f"\nDiscovered Models in {directory.name} ({total_runs} Total Runs):")
        for model, paths in sorted(runs_by_model.items()):
            rel_example = str(paths[0].relative_to(directory)) if paths[0] != directory else paths[0].name
            print(f"  - {model.upper():<12}: {len(paths)} runs (e.g. {rel_example})")
    return runs_by_model


def print_batch_exploration_review(
    combined_df: pd.DataFrame,
    model_name: str,
    run_count: int,
    targets_dict: dict,
    proximity_metrics: dict,
):
    """Print clean summary table of space exploration envelope and target satisfaction."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()

        table = Table(
            title=f"🚀 Model Batch Review: {model_name.upper()} ({run_count} Runs, {len(combined_df)} Designs)",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Objective / Metric", style="bold", width=25)
        table.add_column("Min", justify="right", width=14)
        table.add_column("Median", justify="right", width=14)
        table.add_column("Max", justify="right", width=14)
        table.add_column("Target Threshold", justify="right", width=18)
        table.add_column("Pass Rate", justify="right", width=12)

        # Transmission (if present)
        if "transmission" in combined_df.columns:
            t_min = combined_df["transmission"].min()
            t_med = combined_df["transmission"].median()
            t_max = combined_df["transmission"].max()
            t_thresh = targets_dict.get("transmission", (1.0 - targets_dict.get("reflectivity", 0.99999)) * 1e6)
            t_pass_pct = (combined_df["transmission"] <= t_thresh).mean() * 100.0
            table.add_row(
                "Transmission (ppm)",
                f"{t_min:.2f}",
                f"{t_med:.2f}",
                f"{t_max:.2f}",
                f"≤ {t_thresh:.2f}",
                f"{t_pass_pct:.1f}%",
            )

        # Objective 1: Reflectivity
        r_min = combined_df["reflectivity"].min()
        r_med = combined_df["reflectivity"].median()
        r_max = combined_df["reflectivity"].max()
        r_pass_pct = (combined_df["reflectivity"] >= targets_dict["reflectivity"]).mean() * 100.0
        table.add_row(
            "Reflectivity",
            f"{r_min:.6f}",
            f"{r_med:.6f}",
            f"{r_max:.6f}",
            f"≥ {targets_dict['reflectivity']:.6f}",
            f"{r_pass_pct:.1f}%",
        )

        # Loss (1 - R)
        loss_min = 1.0 - r_max
        loss_med = 1.0 - r_med
        loss_max = 1.0 - r_min
        table.add_row(
            "Loss (1 - R)",
            f"{loss_min:.2e}",
            f"{loss_med:.2e}",
            f"{loss_max:.2e}",
            f"≤ {1.0 - targets_dict['reflectivity']:.2e}",
            f"{r_pass_pct:.1f}%",
        )

        # Absorption
        a_min = combined_df["absorption"].min()
        a_med = combined_df["absorption"].median()
        a_max = combined_df["absorption"].max()
        a_pass_pct = (combined_df["absorption"] <= targets_dict["absorption"]).mean() * 100.0
        table.add_row(
            "Absorption (ppm)",
            f"{a_min:.4f}",
            f"{a_med:.4f}",
            f"{a_max:.4f}",
            f"≤ {targets_dict['absorption']:.4f}",
            f"{a_pass_pct:.1f}%",
        )

        # Thermal Noise
        tn_min = combined_df["thermal_noise"].min()
        tn_med = combined_df["thermal_noise"].median()
        tn_max = combined_df["thermal_noise"].max()
        tn_pass_pct = (combined_df["thermal_noise"] <= targets_dict["thermal_noise"]).mean() * 100.0
        table.add_row(
            "Thermal Noise (m/√Hz)",
            f"{tn_min:.2e}",
            f"{tn_med:.2e}",
            f"{tn_max:.2e}",
            f"≤ {targets_dict['thermal_noise']:.2e}",
            f"{tn_pass_pct:.1f}%",
        )

        # Total Physical Thickness
        if "total_thickness" in combined_df.columns:
            th_min = combined_df["total_thickness"].min()
            th_med = combined_df["total_thickness"].median()
            th_max = combined_df["total_thickness"].max()
            th_pass_pct = (combined_df["total_thickness"] <= targets_dict.get("total_thickness", 6000.0)).mean() * 100.0
            table.add_row(
                "Physical Thickness (nm)",
                f"{th_min:.1f}",
                f"{th_med:.1f}",
                f"{th_max:.1f}",
                f"≤ {targets_dict.get('total_thickness', 6000.0):.1f}",
                f"{th_pass_pct:.1f}%",
            )

        # Active Layers
        if "active_layer_count" in combined_df.columns:
            l_min = combined_df["active_layer_count"].min()
            l_med = combined_df["active_layer_count"].median()
            l_max = combined_df["active_layer_count"].max()
            table.add_row(
                "Active Layer Count",
                f"{l_min}",
                f"{l_med:.0f}",
                f"{l_max}",
                "-",
                "-",
            )

        console.print()
        console.print(table)
    except Exception as e:
        print(f"Batch Review for {model_name.upper()} ({run_count} runs): {e}")
