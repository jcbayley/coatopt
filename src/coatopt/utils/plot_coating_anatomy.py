"""
Coating Anatomy Visualization Generator.

Produces synchronized multi-panel publication figures and interactive dashboards
displaying:
- Tier 1: Material Sequence (colored blocks with interface lines)
- Tier 2: Physical & Optical Layer Thickness (comparison to 0.25 lambda QW)
- Tier 3: Electric Field Intensity (EFI) standing-wave decay
- Tier 4: Per-Layer Absorption Contribution (ppm)
- Tier 5: Per-Layer Coating Thermal Noise (CTN) Contribution (% PSD and amplitude)

Aligned vertically across continuous coating depth (z from vacuum to substrate)
for Representative HPPO, Representative NSGA-II, and Craig's baseline design.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np

# Material color palette (visually distinctive, colorblind-friendly)
MATERIAL_COLORS = {
    1: "#38bdf8",  # SiO2: sky blue
    2: "#4f46e5",  # Ta2O5: deep indigo
    3: "#ea580c",  # aSi: vivid burnt orange
    4: "#10b981",  # SiO2:HfO2: emerald green
    0: "#94a3b8",  # air: light slate
    999: "#94a3b8",
}

MATERIAL_NAMES = {
    1: r"$\mathrm{SiO_2}$",
    2: r"$\mathrm{Ta_2O_5}$",
    3: r"$\mathrm{a\text{-}Si}$",
    4: r"$\mathrm{SiO_2{:}HfO_2}$",
}


def plot_coating_anatomy_comparison(
    anatomy_hppo: Dict[str, Any],
    anatomy_nsga2: Dict[str, Any],
    anatomy_craig: Dict[str, Any],
    split_hppo: Optional[Dict[str, Any]] = None,
    split_nsga2: Optional[Dict[str, Any]] = None,
    split_craig: Optional[Dict[str, Any]] = None,
    save_path_png: Optional[Union[str, Path]] = None,
    save_path_pdf: Optional[Union[str, Path]] = None,
    title_suffix: str = "3obj_50layer-0.10-0.40 (1550 nm, 10 K)",
    bm_title: Optional[str] = None,
    hppo_title: Optional[str] = None,
    nsga_title: Optional[str] = None,
    figsize: Tuple[float, float] = (19.0, 14.5),
    **kwargs,
) -> plt.Figure:
    """
    Generate 3-column x 5-tier comparative publication figure.
    Columns: HPPO, NSGA-II, Craig Baseline.
    Tiers (vertically aligned on depth z in microns):
      1. Material Identity Sequence
      2. Layer Physical Thickness (nm) & Optical Thickness (d/lambda)
      3. Electric Field Intensity E(z)^2 (log scale)
      4. Per-Layer Absorption Contribution (ppm)
      5. Per-Layer Brownian Noise Contribution (% PSD)
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "text.color": "#0f172a",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    fig = plt.figure(figsize=figsize, dpi=300)
    # 5 rows for the 5 tiers, 3 columns for the designs
    # Height ratios: tier 1 (material banner) is shorter, others balanced
    gs = gridspec.GridSpec(5, 3, height_ratios=[0.55, 1.0, 1.2, 1.0, 1.0], hspace=0.18, wspace=0.22)

    bm_label = bm_title if bm_title is not None else "Craig Baseline (PRL 2019)"
    hppo_label = hppo_title if hppo_title is not None else kwargs.get("hppo_label", "HPPO (Closest by ASF)")
    nsga_label = nsga_title if nsga_title is not None else kwargs.get("nsga_label", "NSGA-II (Closest by ASF)")
    designs = [
        (hppo_label, anatomy_hppo, split_hppo, "#1e40af"),
        (nsga_label, anatomy_nsga2, split_nsga2, "#047857"),
        (bm_label, anatomy_craig, split_craig, "#b45309"),
    ]

    # Global maximum thickness to standardize x-axis scale across all columns
    max_depth_um = max(
        d["total_thickness_nm"] * 1e-3 for _, d, _, _ in designs
    ) * 1.02

    # Global maximum values for consistent y-scales
    max_abs_ppm = max(np.max(d["abs_layer_ppm"]) for _, d, _, _ in designs) * 1.08
    max_ctn_pct = max(np.max(d["ctn_layer_psd_frac"] * 100.0) for _, d, _, _ in designs) * 1.08
    max_layer_thick = max(np.max(d["d_phys_nm"]) for _, d, _, _ in designs) * 1.08

    axes_by_col = []

    for col_idx, (name, anat, split, theme_col) in enumerate(designs):
        z_interfaces_um = anat["z_interfaces_nm"] * 1e-3
        z_centers_um = anat["z_centers_nm"] * 1e-3
        d_phys_nm = anat["d_phys_nm"]
        dOpt = anat["dOpt"]
        mLayer = anat["materialLayer"]
        n_layers = anat["n_layers"]

        split_z_um = (split["split_physical_depth_nm"] * 1e-3) if split else None
        draw_split = bool(split_z_um and (split and split.get("has_clean_split", False)))

        # Axes for this column
        ax_mat = fig.add_subplot(gs[0, col_idx])
        ax_thk = fig.add_subplot(gs[1, col_idx], sharex=ax_mat)
        ax_efi = fig.add_subplot(gs[2, col_idx], sharex=ax_mat)
        ax_abs = fig.add_subplot(gs[3, col_idx], sharex=ax_mat)
        ax_ctn = fig.add_subplot(gs[4, col_idx], sharex=ax_mat)

        axes_by_col.append((ax_mat, ax_thk, ax_efi, ax_abs, ax_ctn))

        # --- Tier 1: Material Sequence Banner ---
        ax_mat.set_ylim(0, 1)
        ax_mat.set_yticks([])
        for j in range(n_layers):
            z_left = z_interfaces_um[j]
            z_width = z_interfaces_um[j + 1] - z_left
            m_id = mLayer[j]
            c = MATERIAL_COLORS.get(m_id, "#cbd5e1")
            rect = patches.Rectangle(
                (z_left, 0.05), z_width, 0.9,
                facecolor=c, edgecolor="#ffffff", linewidth=0.5, alpha=0.95
            )
            ax_mat.add_patch(rect)

        # Header Title on Tier 1
        perf_text = (
            f"T = {anat['transmission_ppm']:.2f} ppm  |  "
            f"Abs = {anat['absorption_ppm']:.3f} ppm  |  "
            f"CTN = {anat['thermal_noise']:.2e}"
        )
        ax_mat.set_title(
            f"{name}\n{perf_text}",
            fontsize=11, fontweight="bold", color=theme_col, pad=8
        )

        if draw_split:
            ax_mat.axvline(split_z_um, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.85)

        # Hide x labels for top tiers
        plt.setp(ax_mat.get_xticklabels(), visible=False)

        # --- Tier 2: Layer Thickness Profile ---
        ax_thk.set_ylabel("Physical Thk (nm)", fontsize=9, fontweight="semibold") if col_idx == 0 else None
        ax_thk.set_ylim(0, max(420.0, max_layer_thick))
        ax_thk.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")

        # Plot physical thickness bars
        for j in range(n_layers):
            z_left = z_interfaces_um[j]
            z_width = z_interfaces_um[j + 1] - z_left
            m_id = mLayer[j]
            c = MATERIAL_COLORS.get(m_id, "#64748b")
            ax_thk.bar(
                z_left + z_width / 2.0, d_phys_nm[j], width=z_width * 0.95,
                color=c, alpha=0.8, edgecolor="#475569", linewidth=0.4
            )

        # Secondary twin axis for Optical Thickness dOpt (d / lambda)
        ax_opt = ax_thk.twinx()
        ax_opt.set_ylim(0, 0.45)
        if col_idx == 2:
            ax_opt.set_ylabel("Optical Thk ($n d / \\lambda$)", fontsize=9, fontweight="semibold", color="#b91c1c")
            ax_opt.tick_params(axis="y", labelcolor="#b91c1c")
        else:
            ax_opt.set_yticks([])

        # Quarter-wave reference line at 0.25 lambda
        ax_opt.axhline(0.25, color="#b91c1c", linestyle=":", linewidth=1.2, alpha=0.7, label=r"QW ($0.25\lambda$)")
        # Plot optical thickness as red step curve
        step_z = np.repeat(z_interfaces_um, 2)[1:-1]
        step_opt = np.repeat(dOpt, 2)
        ax_opt.plot(step_z, step_opt, color="#b91c1c", linewidth=1.3, alpha=0.85)

        if draw_split:
            ax_thk.axvline(split_z_um, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.8)
        plt.setp(ax_thk.get_xticklabels(), visible=False)

        # --- Tier 3: Electric Field Intensity (EFI) ---
        ax_efi.set_ylabel(r"$|E(z)|^2 / |E_0|^2$", fontsize=9, fontweight="semibold") if col_idx == 0 else None
        ax_efi.set_yscale("log")
        ax_efi.set_ylim(1e-6, 4.0)
        ax_efi.grid(True, which="both", linestyle=":", alpha=0.45, color="#cbd5e1")

        ds_um = anat["ds"] * 1e-3
        E = anat["E"]
        in_coat_mask = (ds_um >= 0) & (ds_um <= anat["total_thickness_nm"] * 1e-3)

        # Continuous EFI line
        ax_efi.plot(ds_um[in_coat_mask], E[in_coat_mask], color="#0284c7", linewidth=1.5, label="EFI")

        # Also show layer-mean EFI points
        ax_efi.scatter(z_centers_um, anat["layer_mean_efi"], color="#0369a1", s=10, zorder=3, alpha=0.7)

        # Reference suppression line at 10^-3
        ax_efi.axhline(1e-3, color="#64748b", linestyle="-.", linewidth=0.9, alpha=0.6)

        if draw_split:
            ax_efi.axvline(split_z_um, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.8)
            # Annotate EFI value at split
            split_efi_val = split.get("split_efi", 0.0) if split else 0.0
            if split_efi_val and not np.isnan(split_efi_val):
                ax_efi.annotate(
                    f"EFI split\n{split_efi_val:.1e}",
                    xy=(split_z_um, split_efi_val),
                    xytext=(split_z_um + 0.35, split_efi_val * 4.0),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
                    fontsize=7.5, color="#b91c1c", fontweight="semibold"
                )

        plt.setp(ax_efi.get_xticklabels(), visible=False)

        # --- Tier 4: Per-Layer Absorption Contribution (ppm) ---
        ax_abs.set_ylabel("Absorption (ppm)", fontsize=9, fontweight="semibold") if col_idx == 0 else None
        ax_abs.set_ylim(0, max_abs_ppm)
        ax_abs.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")

        for j in range(n_layers):
            z_left = z_interfaces_um[j]
            z_width = z_interfaces_um[j + 1] - z_left
            m_id = mLayer[j]
            c = MATERIAL_COLORS.get(m_id, "#64748b")
            ax_abs.bar(
                z_left + z_width / 2.0, anat["abs_layer_ppm"][j], width=z_width * 0.95,
                color=c, alpha=0.85, edgecolor="#334155", linewidth=0.4
            )

        if draw_split:
            ax_abs.axvline(split_z_um, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.8)
        plt.setp(ax_abs.get_xticklabels(), visible=False)

        # --- Tier 5: Per-Layer Coating Thermal Noise Contribution ---
        ax_ctn.set_ylabel("CTN PSD Contrib (%)", fontsize=9, fontweight="semibold") if col_idx == 0 else None
        ax_ctn.set_xlabel("Coating Depth from Vacuum $z$ ($\\mu$m)", fontsize=10, fontweight="semibold")
        ax_ctn.set_ylim(0, max_ctn_pct)
        ax_ctn.set_xlim(0, max_depth_um)
        ax_ctn.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")

        pct_contributions = anat["ctn_layer_psd_frac"] * 100.0
        for j in range(n_layers):
            z_left = z_interfaces_um[j]
            z_width = z_interfaces_um[j + 1] - z_left
            m_id = mLayer[j]
            c = MATERIAL_COLORS.get(m_id, "#64748b")
            ax_ctn.bar(
                z_left + z_width / 2.0, pct_contributions[j], width=z_width * 0.95,
                color=c, alpha=0.85, edgecolor="#334155", linewidth=0.4
            )

        if draw_split:
            ax_ctn.axvline(split_z_um, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.8)
            ax_ctn.text(
                split_z_um + 0.05, max_ctn_pct * 0.85,
                f"Split: {split['split_layer_num']} layers\n({split_z_um:.2f} $\\mu$m)",
                fontsize=7.5, color="#dc2626", fontweight="bold"
            )

    # Global Figure Title & Material Legend
    active_mats = set()
    for _, d, _, _ in designs:
        if "materialLayer" in d:
            active_mats.update(d["materialLayer"])

    is_binary = len(active_mats) <= 2
    arch_type = "Binary Quarter-Wave Interference Architecture" if is_binary else "Multi-Material Interference Architecture"
    fig.suptitle(
        f"Coating Anatomy: {arch_type}\n{title_suffix}",
        fontsize=14, fontweight="bold", y=0.985
    )

    legend_patches = []
    if 1 in active_mats:
        legend_patches.append(patches.Patch(facecolor=MATERIAL_COLORS.get(1, "#38bdf8"), edgecolor="#334155", label=r"$\mathrm{SiO_2}$ (Low $n$, Low Loss)"))
    if 2 in active_mats:
        label_2 = r"$\mathrm{Ti{:}Ta_2O_5}$ (High $n$, Moderate Loss)" if is_binary else r"$\mathrm{Ta_2O_5}$ (High $n$, Low Abs)"
        legend_patches.append(patches.Patch(facecolor=MATERIAL_COLORS.get(2, "#6366f1"), edgecolor="#334155", label=label_2))
    if 3 in active_mats:
        legend_patches.append(patches.Patch(facecolor=MATERIAL_COLORS.get(3, "#f97316"), edgecolor="#334155", label=r"$\mathrm{a\text{-}Si}$ (Ultra-high $n$, Ultra-low Loss, High Abs)"))
    if 4 in active_mats:
        legend_patches.append(patches.Patch(facecolor=MATERIAL_COLORS.get(4, "#10b981"), edgecolor="#334155", label=r"$\mathrm{SiO_2{:}HfO_2}$ (Med-High $n$, Low Loss)"))
    if not is_binary and any(s is not None and s.get("has_clean_split", False) for s in (split_hppo, split_nsga2, split_craig)):
        legend_patches.append(plt.Line2D([0], [0], color="#dc2626", linestyle="--", lw=1.5, label="Detected Split Boundary ($z^*$)"))

    fig.legend(
        handles=legend_patches,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=len(legend_patches),
        fontsize=8.5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )

    if save_path_png:
        p_png = Path(save_path_png)
        p_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_png, dpi=300, bbox_inches="tight")
        print(f"Saved publication anatomy PNG: {p_png}")

    if save_path_pdf:
        p_pdf = Path(save_path_pdf)
        p_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_pdf, format="pdf", bbox_inches="tight")
        print(f"Saved publication anatomy PDF: {p_pdf}")

    return fig


def export_interactive_anatomy_dashboard(
    anatomy_hppo: Dict[str, Any],
    anatomy_nsga2: Dict[str, Any],
    anatomy_craig: Dict[str, Any],
    split_hppo: Optional[Dict[str, Any]] = None,
    split_nsga2: Optional[Dict[str, Any]] = None,
    split_craig: Optional[Dict[str, Any]] = None,
    output_html_path: Union[str, Path] = "coating_anatomy_interactive.html",
) -> Path:
    """
    Generate an interactive Plotly HTML dashboard allowing synchronized crosshair
    inspection of layer identities, thicknesses, EFI, absorption, and CTN contributions.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=4, cols=3,
        shared_xaxes=True,
        vertical_spacing=0.06,
        horizontal_spacing=0.05,
        subplot_titles=(
            f"HPPO (T: {anatomy_hppo['transmission_ppm']:.1f} ppm, Abs: {anatomy_hppo['absorption_ppm']:.2f} ppm)",
            f"NSGA-II (T: {anatomy_nsga2['transmission_ppm']:.1f} ppm, Abs: {anatomy_nsga2['absorption_ppm']:.2f} ppm)",
            f"Craig (T: {anatomy_craig['transmission_ppm']:.1f} ppm, Abs: {anatomy_craig['absorption_ppm']:.2f} ppm)",
            "", "", "",
            "", "", "",
            "", "", ""
        ),
        row_heights=[0.22, 0.28, 0.25, 0.25],
    )

    designs = [
        (1, "HPPO", anatomy_hppo, split_hppo),
        (2, "NSGA-II", anatomy_nsga2, split_nsga2),
        (3, "Craig", anatomy_craig, split_craig),
    ]

    for col, d_name, anat, split in designs:
        z_interfaces_um = anat["z_interfaces_nm"] * 1e-3
        z_centers_um = anat["z_centers_nm"] * 1e-3
        d_phys_nm = anat["d_phys_nm"]
        dOpt = anat["dOpt"]
        mLayer = anat["materialLayer"]
        mNames = anat["material_names"]
        n_layers = anat["n_layers"]

        # 1. Layer Thickness Bar Chart
        colors = [MATERIAL_COLORS.get(m, "#94a3b8") for m in mLayer]
        widths_um = (anat["z_interfaces_nm"][1:] - anat["z_interfaces_nm"][:-1]) * 1e-3

        fig.add_trace(
            go.Bar(
                x=z_centers_um,
                y=d_phys_nm,
                width=widths_um * 0.95,
                marker_color=colors,
                name=f"{d_name} Physical Thk",
                customdata=np.stack([mNames, dOpt, [f"{w*1e3:.1f}" for w in widths_um]], axis=-1),
                hovertemplate="<b>Layer %{pointNumber}</b> (%{customdata[0]})<br>"
                              "Depth: %{x:.3f} µm<br>"
                              "Physical Thk: %{y:.1f} nm<br>"
                              "Optical Thk: %{customdata[1]:.3f} λ<extra></extra>",
                showlegend=(col == 1),
            ),
            row=1, col=col
        )

        # 2. Electric Field Intensity (EFI)
        ds_um = anat["ds"] * 1e-3
        in_coat = (ds_um >= 0) & (ds_um <= anat["total_thickness_nm"] * 1e-3)
        fig.add_trace(
            go.Scatter(
                x=ds_um[in_coat],
                y=anat["E"][in_coat],
                mode="lines",
                line=dict(color="#0284c7", width=2),
                name=f"{d_name} EFI",
                hovertemplate="Depth: %{x:.3f} µm<br>EFI: %{y:.2e}<extra></extra>",
                showlegend=(col == 1),
            ),
            row=2, col=col
        )

        # 3. Per-Layer Absorption
        fig.add_trace(
            go.Bar(
                x=z_centers_um,
                y=anat["abs_layer_ppm"],
                width=widths_um * 0.95,
                marker_color=colors,
                name=f"{d_name} Absorption",
                customdata=mNames,
                hovertemplate="<b>Layer %{pointNumber}</b> (%{customdata})<br>"
                              "Absorption: %{y:.4f} ppm<extra></extra>",
                showlegend=False,
            ),
            row=3, col=col
        )

        # 4. Per-Layer CTN Contribution (%)
        ctn_pct = anat["ctn_layer_psd_frac"] * 100.0
        fig.add_trace(
            go.Bar(
                x=z_centers_um,
                y=ctn_pct,
                width=widths_um * 0.95,
                marker_color=colors,
                name=f"{d_name} CTN %",
                customdata=mNames,
                hovertemplate="<b>Layer %{pointNumber}</b> (%{customdata})<br>"
                              "CTN Contribution: %{y:.2f}%<extra></extra>",
                showlegend=False,
            ),
            row=4, col=col
        )

        # Add split line annotation if available
        if split and "split_physical_depth_nm" in split:
            s_um = split["split_physical_depth_nm"] * 1e-3
            for r in range(1, 5):
                fig.add_vline(
                    x=s_um, line_width=1.5, line_dash="dash", line_color="#dc2626",
                    row=r, col=col
                )

    fig.update_yaxes(title_text="Physical Thk (nm)", row=1, col=1)
    fig.update_yaxes(title_text="|E|² / |E₀|²", type="log", row=2, col=1)
    fig.update_yaxes(title_text="Absorption (ppm)", row=3, col=1)
    fig.update_yaxes(title_text="CTN Contrib (%)", row=4, col=1)

    for c in range(1, 4):
        fig.update_xaxes(title_text="Depth from Vacuum (µm)", row=4, col=c)

    fig.update_layout(
        title="<b>Coating Anatomy Comparison: HPPO vs NSGA-II vs Craig Benchmark</b><br>"
              "<sup>Continuous depth-resolved inspection of material identities, thickness, field decay, absorption, and thermal noise</sup>",
        template="plotly_dark",
        height=1000,
        width=1600,
        hovermode="closest",
        margin=dict(l=60, r=40, t=100, b=60),
    )

    out_p = Path(output_html_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_p))
    print(f"Saved interactive anatomy dashboard: {out_p}")
    return out_p
