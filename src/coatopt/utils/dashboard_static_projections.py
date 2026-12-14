"""
Static 2D projections generation and export utilities for the 3D dashboard.
"""

import os
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd


def get_writable_output_dir(preferred_dir: Path) -> Path:
    """Ensure the output directory is writable, falling back to a local writable path if read-only."""
    preferred_dir = Path(preferred_dir)
    try:
        preferred_dir.mkdir(parents=True, exist_ok=True)
        test_file = preferred_dir / f".write_test_{os.getpid()}"
        with open(test_file, "w") as f:
            f.write("")
        test_file.unlink()
        return preferred_dir
    except (OSError, PermissionError):
        cwd = Path.cwd()
        try:
            rel = preferred_dir.resolve().relative_to(cwd.resolve())
            parts = list(rel.parts)
            if "results" in parts:
                parts.remove("results")
                candidate = cwd.joinpath(*parts)
                candidate.mkdir(parents=True, exist_ok=True)
                test_file = candidate / f".write_test_{os.getpid()}"
                with open(test_file, "w") as f:
                    f.write("")
                test_file.unlink()
                print(f"\n⚠️  Notice: Directory '{preferred_dir}' is on a read-only filesystem.")
                print(f"    Saving outputs to local writable directory: {candidate}\n")
                return candidate
        except Exception:
            pass

        fallback_dir = cwd / "outputs" / preferred_dir.name
        fallback_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n⚠️  Notice: Directory '{preferred_dir}' is on a read-only filesystem.")
        print(f"    Saving outputs to local writable directory: {fallback_dir}\n")
        return fallback_dir


def export_2d_projections(
    combined_df: pd.DataFrame,
    output_dir: Path,
    model_name: str,
    target_refl: float = 0.99999,
    target_abs: float = 0.30,
    target_tn: float = 4.0e-21,
    target_trans: Optional[float] = None,
    compare_refl: Optional[float] = None,
    compare_abs: Optional[float] = None,
    compare_tn: Optional[float] = None,
    compare_trans: Optional[float] = None,
    compare_label: str = "Reference Design",
    selected_row: Optional[pd.Series] = None,
    optimise_parameters: Optional[List[str]] = None,
    primary_metric: Optional[str] = None,
):
    """
    Generate and save publication-quality 2D projections:
    1) All designs with shaded target box
    2) Target box only (zoomed to target box)
    3) CSV of designs inside the target volume
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    output_dir = get_writable_output_dir(output_dir)

    if primary_metric is None:
        primary_metric = (
            "transmission"
            if (optimise_parameters and "transmission" in optimise_parameters)
            or ("transmission" in combined_df.columns and "reflectivity" not in combined_df.columns)
            else "reflectivity"
        )

    if target_trans is None:
        target_trans = (1.0 - target_refl) * 1e6 if target_refl is not None else 10.0
    if compare_trans is None and compare_refl is not None:
        compare_trans = (1.0 - compare_refl) * 1e6

    # Setup matplotlib style
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
    plt.rcParams["grid.color"] = "#e0e0e0"
    plt.rcParams["grid.linestyle"] = ":"

    # Data arrays
    y_tn = combined_df["thermal_noise"].values
    target_nines = -np.log10(max(1e-10, 1.0 - target_refl))

    # Colors: CTN log
    colors = np.log10(np.maximum(1e-25, y_tn))
    norm = mcolors.Normalize(vmin=colors.min(), vmax=colors.max())
    cmap = plt.cm.viridis_r

    # Highlight markers
    has_comp = (
        compare_abs is not None
        and compare_tn is not None
        and (compare_refl is not None or compare_trans is not None)
    )
    has_sel = selected_row is not None
    is_trans = primary_metric == "transmission" and "transmission" in combined_df.columns

    def plot_3panel_projection(
        sub_df,
        is_target_box: bool,
        save_path: Path,
        title_suffix: str,
    ):
        sub_abs = sub_df["absorption"].values
        sub_tn = sub_df["thermal_noise"].values
        sub_colors = np.log10(np.maximum(1e-25, sub_tn))

        if is_trans:
            sub_y = sub_df["transmission"].values
            opt_title_str = "Transmission"
            y_axis_label = "Transmission (ppm)"
        else:
            sub_loss = np.maximum(1e-10, 1.0 - sub_df["reflectivity"].values)
            sub_y = -np.log10(sub_loss)
            opt_title_str = "Reflectivity"
            y_axis_label = "Reflectivity (R)"

        fig = plt.figure(figsize=(22, 7.5), dpi=200)
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.04], height_ratios=[1, 0.08])

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])
        cax = fig.add_subplot(gs[0, 3])

        axes = [ax1, ax2, ax3]
        for ax in axes:
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=14, colors="black")

        # Determine limits
        if is_target_box:
            abs_min = max(1e-4, sub_abs.min() * 0.8)
            abs_max = target_abs * 1.08
            tn_min = max(1e-25, sub_tn.min() * 0.8)
            tn_max = target_tn * 1.08
            if is_trans:
                y_min = max(1e-4, sub_y.min() * 0.8)
                y_max = max(target_trans * 1.15, sub_y.max() * 1.1)
            else:
                y_min = target_nines - 0.2
                y_max = max(sub_y.max() * 1.05, target_nines + 1.0)
        else:
            all_abs_pts = [sub_abs.min(), sub_abs.max(), target_abs]
            if has_comp and compare_abs is not None:
                all_abs_pts.append(compare_abs)
            abs_min = max(1e-4, min(all_abs_pts) * 0.8)
            abs_max = max(all_abs_pts) * 1.25

            all_tn_pts = [sub_tn.min(), sub_tn.max(), target_tn]
            if has_comp and compare_tn is not None:
                all_tn_pts.append(compare_tn)
            tn_min = max(1e-25, min(all_tn_pts) * 0.8)
            tn_max = max(all_tn_pts) * 1.25

            if is_trans:
                all_y_pts = [sub_y.min(), sub_y.max(), target_trans]
                if has_comp and compare_trans is not None:
                    all_y_pts.append(compare_trans)
                y_min = max(1e-4, min(all_y_pts) * 0.8)
                y_max = max(all_y_pts) * 1.25
            else:
                all_y_pts = [sub_y.min(), sub_y.max(), target_nines]
                if has_comp and compare_refl is not None:
                    all_y_pts.append(-np.log10(max(1e-10, 1.0 - compare_refl)))
                y_min = max(0.5, min(all_y_pts) - 0.5)
                y_max = max(all_y_pts) + 0.5

        # Plot 1: CTN vs Absorption
        ax = ax1
        ax.fill_between([abs_min, target_abs], tn_min, target_tn, color="#00bcd4", alpha=0.15, zorder=1, label="Target Box")
        ax.axvline(target_abs, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2, label=f"Target Abs ({target_abs:.2f} ppm)")
        ax.axhline(target_tn, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2, label=f"Target CTN ({target_tn:.2e})")

        sc = ax.scatter(sub_abs, sub_tn, c=sub_colors, cmap=cmap, norm=norm, s=14, alpha=0.7, edgecolors="none", zorder=3)
        if has_comp:
            ax.scatter(compare_abs, compare_tn, marker="D", c="#ff007f", s=160, edgecolors="black", linewidth=1.5, zorder=10, label=compare_label)
        if has_sel:
            ax.scatter(selected_row["absorption"], selected_row["thermal_noise"], marker="*", c="#00e5ff", s=250, edgecolors="black", linewidth=1.5, zorder=11, label="Selected Design")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim([abs_min, abs_max])
        ax.set_ylim([tn_min, tn_max])
        ax.set_xlabel("Absorption (ppm)", fontsize=15, fontweight="bold")
        ax.set_ylabel("Thermal Noise (m/$\sqrt{\mathrm{Hz}}$)", fontsize=15, fontweight="bold")
        ax.set_title("CTN vs Absorption", fontsize=16, color="#222222", fontweight="bold")
        ax.grid(True, which="both", color="#e0e0e0")

        # Plot 2: Transmission / Reflectivity vs Absorption
        ax = ax2
        if is_trans:
            ax.fill_between([abs_min, target_abs], y_min, target_trans, color="#00bcd4", alpha=0.15, zorder=1)
            ax.axvline(target_abs, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2)
            ax.axhline(target_trans, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2, label=f"Target T ≤ {target_trans:.2f} ppm")
            ax.scatter(sub_abs, sub_y, c=sub_colors, cmap=cmap, norm=norm, s=14, alpha=0.7, edgecolors="none", zorder=3)
            if has_comp and compare_trans is not None:
                ax.scatter(compare_abs, compare_trans, marker="D", c="#ff007f", s=160, edgecolors="black", linewidth=1.5, zorder=10)
            if has_sel and "transmission" in selected_row:
                ax.scatter(selected_row["absorption"], selected_row["transmission"], marker="*", c="#00e5ff", s=250, edgecolors="black", linewidth=1.5, zorder=11)
            ax.set_yscale("log")
        else:
            ax.fill_between([abs_min, target_abs], target_nines, y_max, color="#00bcd4", alpha=0.15, zorder=1)
            ax.axvline(target_abs, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2)
            target_label_str = f"Target R ({target_refl:.5f})"
            ax.axhline(target_nines, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2, label=target_label_str)
            ax.scatter(sub_abs, sub_y, c=sub_colors, cmap=cmap, norm=norm, s=14, alpha=0.7, edgecolors="none", zorder=3)
            if has_comp and compare_refl is not None:
                comp_nines = -np.log10(max(1e-10, 1.0 - compare_refl))
                ax.scatter(compare_abs, comp_nines, marker="D", c="#ff007f", s=160, edgecolors="black", linewidth=1.5, zorder=10)
            if has_sel and "reflectivity" in selected_row:
                sel_nines = -np.log10(max(1e-10, 1.0 - selected_row["reflectivity"]))
                ax.scatter(selected_row["absorption"], sel_nines, marker="*", c="#00e5ff", s=250, edgecolors="black", linewidth=1.5, zorder=11)

        ax.set_xscale("log")
        ax.set_xlim([abs_min, abs_max])
        ax.set_ylim([y_min, y_max])
        ax.set_xlabel("Absorption (ppm)", fontsize=15, fontweight="bold")
        ax.set_ylabel(y_axis_label, fontsize=15, fontweight="bold")
        ax.set_title(f"{opt_title_str} vs Absorption", fontsize=16, color="#222222", fontweight="bold")
        ax.grid(True, which="both", color="#e0e0e0")

        # Plot 3: Transmission / Reflectivity vs CTN
        ax = ax3
        if is_trans:
            ax.fill_between([tn_min, target_tn], y_min, target_trans, color="#00bcd4", alpha=0.15, zorder=1)
            ax.axvline(target_tn, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2)
            ax.axhline(target_trans, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2)
            ax.scatter(sub_tn, sub_y, c=sub_colors, cmap=cmap, norm=norm, s=14, alpha=0.7, edgecolors="none", zorder=3)
            if has_comp and compare_trans is not None:
                ax.scatter(compare_tn, compare_trans, marker="D", c="#ff007f", s=160, edgecolors="black", linewidth=1.5, zorder=10)
            if has_sel and "transmission" in selected_row:
                ax.scatter(selected_row["thermal_noise"], selected_row["transmission"], marker="*", c="#00e5ff", s=250, edgecolors="black", linewidth=1.5, zorder=11)
            ax.set_yscale("log")
        else:
            ax.fill_between([tn_min, target_tn], target_nines, y_max, color="#00bcd4", alpha=0.15, zorder=1)
            ax.axvline(target_tn, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2)
            ax.axhline(target_nines, color="#d32f2f", linestyle="--", linewidth=1.5, zorder=2)
            ax.scatter(sub_tn, sub_y, c=sub_colors, cmap=cmap, norm=norm, s=14, alpha=0.7, edgecolors="none", zorder=3)
            if has_comp and compare_refl is not None:
                comp_nines = -np.log10(max(1e-10, 1.0 - compare_refl))
                ax.scatter(compare_tn, comp_nines, marker="D", c="#ff007f", s=160, edgecolors="black", linewidth=1.5, zorder=10)
            if has_sel and "reflectivity" in selected_row:
                sel_nines = -np.log10(max(1e-10, 1.0 - selected_row["reflectivity"]))
                ax.scatter(selected_row["thermal_noise"], sel_nines, marker="*", c="#00e5ff", s=250, edgecolors="black", linewidth=1.5, zorder=11)

        ax.set_xscale("log")
        ax.set_xlim([tn_min, tn_max])
        ax.set_ylim([y_min, y_max])
        ax.set_xlabel("Thermal Noise (m/$\sqrt{\mathrm{Hz}}$)", fontsize=15, fontweight="bold")
        ax.set_ylabel(y_axis_label, fontsize=15, fontweight="bold")
        ax.set_title(f"{opt_title_str} vs Thermal Noise", fontsize=16, color="#222222", fontweight="bold")
        ax.grid(True, which="both", color="#e0e0e0")

        if not is_trans:
            ticks_nines = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
            ticks_labels = ["0.0", "0.9", "0.99", "0.999", "0.9999", "0.99999", "0.999999", "0.9999999"]
            valid = [(v, l) for v, l in zip(ticks_nines, ticks_labels) if y_min <= v <= y_max]
            if len(valid) >= 2:
                ax2.set_yticks([v for v, l in valid])
                ax2.set_yticklabels([l for v, l in valid])
                ax3.set_yticks([v for v, l in valid])
                ax3.set_yticklabels([l for v, l in valid])

        # Colorbar
        tn_c_min, tn_c_max = 10 ** colors.min(), 10 ** colors.max()
        candidates = np.array([1e-22, 2e-22, 5e-22, 8e-22, 1e-21, 1.5e-21, 2e-21, 2.5e-21, 3e-21, 3.5e-21, 4e-21, 5e-21, 1e-20])
        cb_tick_vals = candidates[(candidates >= tn_c_min * 0.95) & (candidates <= tn_c_max * 1.05)]
        cb_ticks_log = np.log10(cb_tick_vals)
        cb_labels = []
        for val in cb_tick_vals:
            exponent = int(np.floor(np.log10(val)))
            coeff = val / (10 ** exponent)
            if coeff == 1.0:
                cb_labels.append(f"$10^{{{exponent}}}$")
            else:
                if coeff.is_integer():
                    cb_labels.append(f"${int(coeff)}\\times 10^{{{exponent}}}$")
                else:
                    cb_labels.append(f"${coeff:.1f}\\times 10^{{{exponent}}}$")

        cbar = fig.colorbar(sc, cax=cax, orientation="vertical", ticks=cb_ticks_log)
        cbar.ax.set_yticklabels(cb_labels, fontsize=14)
        cbar.set_label("Thermal Noise (m/$\sqrt{\mathrm{Hz}}$)", fontsize=14, fontweight="bold", color="black")
        cbar.ax.tick_params(labelsize=14, colors="black")

        # Unified Legend
        handles, labels = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        for h, l in zip(h2, l2):
            if l not in labels:
                handles.append(h)
                labels.append(l)

        fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), framealpha=0.9, facecolor="white", edgecolor="#cccccc", fontsize=13, bbox_to_anchor=(0.46, 0.01))

        # Title
        fig.suptitle(f"2D Pareto Projections: {model_name.upper()} — {title_suffix} ({len(sub_df)} Designs)", fontsize=17, fontweight="bold", color="#00838f", y=0.98)

        plt.subplots_adjust(top=0.91, bottom=0.18, left=0.06, right=0.93, wspace=0.25)
        plt.savefig(save_path, dpi=200, facecolor="white", bbox_inches="tight")
        plt.close()
        print(f"✓ Saved 2D projections ({title_suffix}) to: {save_path}")

    # 1. Plot All Points
    out_all = output_dir / f"{model_name.lower()}_2d_projections_all.png"
    plot_3panel_projection(combined_df, is_target_box=False, save_path=out_all, title_suffix="All Explored Points")

    # 2. Filter inside target box
    if primary_metric == "transmission" and "transmission" in combined_df.columns:
        inside_mask = (
            (combined_df["absorption"] <= target_abs)
            & (combined_df["thermal_noise"] <= target_tn)
            & (combined_df["transmission"] <= target_trans)
        )
    else:
        inside_mask = (
            (combined_df["absorption"] <= target_abs)
            & (combined_df["thermal_noise"] <= target_tn)
            & (combined_df["reflectivity"] >= target_refl)
        )
    target_df = combined_df[inside_mask].reset_index(drop=True)

    out_tb = output_dir / f"{model_name.lower()}_2d_projections_target_box.png"
    plot_df = target_df if len(target_df) > 0 else combined_df
    box_suffix = "Target Box Volume Only" if len(target_df) > 0 else "Target Box Area (Zoomed to Bounds)"
    plot_3panel_projection(plot_df, is_target_box=True, save_path=out_tb, title_suffix=box_suffix)

    if len(target_df) > 0:
        # Save CSV of designs in target box
        out_csv = output_dir / f"{model_name.lower()}_target_box_designs.csv"
        target_df.to_csv(out_csv, index=False)
        print(f"✓ Saved {len(target_df)} target-compliant designs to CSV: {out_csv}")
    else:
        print("  Note: No designs met all target bounds simultaneously (Yield Y(0) = 0%). Generated target box plot zoomed to bounds.")
