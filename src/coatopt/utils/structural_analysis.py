"""
Structural Analysis and Physical Anatomy Engine for Thin-Film Optical Coatings.

Provides comprehensive diagnostic routines to analyze the internal architecture
of multi-material interference coatings (e.g. 50-layer cryogenic stacks):
- Coating Anatomy (depth-resolved Material, Thickness, EFI, Absorption, CTN)
- Automatic Upper/Lower Stack Split Detection (layer, optical depth, EFI threshold)
- Material-pair / Transition Bigram Frequencies vs Depth
- Bilayer, Triplet, and Higher-Order Motif Detection & Coverage
- Transition Complexity and Family Crossover Tracking
- Nanolayer Detection (<10 nm, <20 nm) and in silico Ablation Sensitivity
- Deviation from Quarter-Wave Structure & Optical Budget Breakdown
- Electric-Field-Weighted Material Placement Profiles
- Front-to-Back Shannon Material Entropy
- Sequence Similarity & Architectural Clustering
- Craig-likeness Metric Calculation
- Structural Comparison between RL (HPPO) and Evolutionary (NSGA-II) Designs
- In Silico Perturbation / Damage Testing
"""

import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from coatopt.environments.utils.YAM_CoatingBrownian import (
    getCoatAbsorption,
    getCoatNoise2,
    getCoatRefl2,
)
from coatopt.utils import dashboard_physics as p


def ensure_physics_loaded(verify_gold_standard: bool = True):
    """Ensure all physics engines are dynamically loaded and pass the gold standard pre-flight check."""
    p.load_physics_dependencies()
    if verify_gold_standard:
        from coatopt.utils.physics_verification import verify_aligo_gold_standard_physics
        verify_aligo_gold_standard_physics(verbose=False)


# Material Family Mapping for Craig 4-material system
# 1: SiO2 (Low Index, Low Loss, Low Absorption) -> Upper
# 2: Ta2O5 (High Index, High Loss, Low Absorption) -> Upper
# 3: aSi (Ultra-high Index, Low Loss, High Absorption) -> Lower
# 4: SiO2:HfO2 (Medium-High Index, Medium Loss, Medium Absorption) -> Lower
UPPER_FAMILY_MATERIALS = {1, 2}
LOWER_FAMILY_MATERIALS = {3, 4}


def parse_raw_design(
    row: Union[pd.Series, dict],
    n_layers: int = 50,
    materials_dict: Optional[dict] = None,
    vacuum_to_substrate: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract active thicknesses and material indices from a Pareto front row.

    In the underlying dataset storage, thickness_0 / material_0 corresponds to the
    layer adjacent to the SUBSTRATE, while the highest active index corresponds to
    the layer adjacent to VACUUM/AIR.

    When vacuum_to_substrate=True (default), returns arrays oriented from incident
    vacuum (z=0) down to the substrate (z=D).

    Returns:
        dOpt: 1D array of optical thicknesses (d / lambda)
        material_layer: 1D array of material IDs
        d_phys_nm: 1D array of physical thicknesses in nm (if materials_dict provided, else estimated)
    """
    dOpt_raw, mats_raw = p.parse_design(row)
    active_mask = (mats_raw != 0) & (dOpt_raw > 1e-12)
    active_dOpt = dOpt_raw[active_mask]
    active_mats = mats_raw[active_mask]

    if vacuum_to_substrate:
        active_dOpt = active_dOpt[::-1]
        active_mats = active_mats[::-1]

    d_phys_nm = []
    lambda_nm = 1550.0
    for opt_t, m_idx in zip(active_dOpt, active_mats):
        n_val = 1.45
        if materials_dict and m_idx in materials_dict:
            n_val = materials_dict[m_idx].get("n", 1.45)
        d_phys_nm.append(float(opt_t * lambda_nm / n_val))

    return np.array(active_dOpt), np.array(active_mats), np.array(d_phys_nm)


def compute_coating_anatomy(
    dOpt: np.ndarray,
    materialLayer: np.ndarray,
    materialParams: dict,
    lambda_m: float = 1550e-9,
    wBeam: float = 0.09,
    Temp: float = 10.0,
    f: float = 100.0,
    substrate_index: int = 1,
    air_index: int = 0,
    num_efi_points: int = 600,
    lambda_nm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute full spatial anatomy of the coating from vacuum (z=0) to substrate (z=D):
    - Physical coordinates of all layer interfaces
    - Per-layer physical and optical thickness
    - High-resolution Electric Field Intensity (EFI) profile E(z)^2
    - Per-layer absorption contribution (ppm and fraction)
    - Per-layer Coating Thermal Noise (CTN) contribution (PSD fraction and amplitude)
    - Summary objectives (T, A, CTN, total thickness)
    """
    ensure_physics_loaded()

    if lambda_nm is not None:
        lambda_m = float(lambda_nm) * 1e-9

    dOpt = np.asarray(dOpt, dtype=float)
    materialLayer = np.asarray(materialLayer, dtype=int)
    n_layers = len(dOpt)

    # 1. Physical thicknesses and interfaces
    n_vals = np.array([materialParams[m]["n"] for m in materialLayer], dtype=float)
    lambda_nm_val = lambda_m * 1e9
    d_phys_nm = (dOpt * lambda_nm_val) / n_vals
    d_phys_m = d_phys_nm * 1e-9

    z_interfaces_nm = np.insert(np.cumsum(d_phys_nm), 0, 0.0)
    z_centers_nm = 0.5 * (z_interfaces_nm[:-1] + z_interfaces_nm[1:])
    total_thickness_nm = float(z_interfaces_nm[-1])

    # 2. Thermal noise and reflectivity amplitudes
    noise_summary, rCoat, dcdp, rbar, r, _ = p.getCoatingThermalNoise(
        dOpt=dOpt,
        materialLayer=materialLayer,
        materialParams=materialParams,
        materialSub=substrate_index,
        lambda_=lambda_m,
        f=f,
        wBeam=wBeam,
        Temp=Temp,
        plots=False,
    )
    if isinstance(noise_summary["Frequency"], (float, np.floating)):
        total_ctn = float(noise_summary["BrownianNoise"])
    else:
        total_ctn = float(noise_summary["BrownianNoise"][0])

    # 3. Per-layer Brownian noise PSD
    SbrZ, _, _, _, brLayer = getCoatNoise2(
        f, lambda_m, wBeam, Temp, materialParams, substrate_index, materialLayer, dOpt, dcdp
    )
    kBT = 1.3807e-23 * Temp
    w = 2.0 * np.pi * f
    phiN = np.array([materialParams[m]["phiM"] for m in materialLayer], dtype=float)
    pratSub = materialParams[substrate_index]["prat"]
    ySub = materialParams[substrate_index]["Y"]
    sub_factor = (1.0 - pratSub - 2.0 * pratSub**2) / ySub

    dSbr = (4.0 * kBT / (np.pi * wBeam**2 * w)) * d_phys_m * brLayer * phiN * sub_factor
    ctn_layer_psd_frac = dSbr / max(1e-50, SbrZ)
    ctn_layer_amp = np.sqrt(np.maximum(0.0, dSbr))

    # 4. Per-layer Absorption
    aLayer = np.array([materialParams[m]["a"] for m in materialLayer], dtype=float)
    nLayer = np.array([materialParams[m]["n"] for m in materialLayer], dtype=float)
    abs_coat, abs_layer, power_layer, rho = getCoatAbsorption(
        lambda_m, dOpt, aLayer, nLayer, rbar, r
    )
    total_abs_ppm = float(abs_coat * 1e6)
    abs_layer_ppm = abs_layer * 1e6
    abs_layer_frac = abs_layer / max(1e-50, abs_coat)

    # Transmission
    trans_ppm = float(max(0.0, (1.0 - np.abs(rCoat) ** 2) * 1e6 - total_abs_ppm))

    # 5. Continuous Electric Field Intensity (EFI)
    t_air_nm = 150.0
    E_total, layer_idx_efi, ds, E, poyn, total_abs_efi, refl_efi = p.CalculateEFI_tmm(
        dOpt=dOpt,
        materialLayer=materialLayer,
        materialParams=materialParams,
        lambda_=lambda_m,
        t_air=t_air_nm,
        polarisation="p",
        plots=False,
        air_index=air_index,
        substrate_index=substrate_index,
    )
    if total_abs_efi is not None and not np.isnan(total_abs_efi):
        total_abs_ppm = float(total_abs_efi)
        abs_layer_ppm = abs_layer_frac * total_abs_ppm
        if refl_efi is not None and not np.isnan(refl_efi):
            trans_ppm = float(max(0.0, (1.0 - float(refl_efi)) * 1e6 - total_abs_ppm))
    ds = np.asarray(ds, dtype=float)
    E = np.asarray(E, dtype=float)

    # Compute mean EFI per layer by integrating over the physical depth of each layer
    layer_mean_efi = np.zeros(n_layers)
    for j in range(n_layers):
        z_start = z_interfaces_nm[j]
        z_end = z_interfaces_nm[j + 1]
        in_layer_mask = (ds >= z_start) & (ds <= z_end)
        if np.any(in_layer_mask):
            layer_mean_efi[j] = float(np.mean(E[in_layer_mask]))
        else:
            # Interpolate if resolution missed the interval
            layer_mean_efi[j] = float(np.interp(z_centers_nm[j], ds, E))

    # Material names
    material_names = [materialParams[m].get("name", f"Mat_{m}") for m in materialLayer]

    return {
        "n_layers": n_layers,
        "lambda_nm": lambda_nm,
        "total_thickness_nm": total_thickness_nm,
        "transmission_ppm": trans_ppm,
        "absorption_ppm": total_abs_ppm,
        "thermal_noise": total_ctn,
        "SbrZ": float(SbrZ),
        "dOpt": dOpt,
        "materialLayer": materialLayer,
        "material_names": material_names,
        "d_phys_nm": d_phys_nm,
        "z_interfaces_nm": z_interfaces_nm,
        "z_centers_nm": z_centers_nm,
        "abs_layer_ppm": abs_layer_ppm,
        "abs_layer_frac": abs_layer_frac,
        "dSbr": dSbr,
        "ctn_layer_psd_frac": ctn_layer_psd_frac,
        "ctn_layer_amp": ctn_layer_amp,
        "layer_mean_efi": layer_mean_efi,
        "ds": ds,
        "E": E,
        "t_air_nm": t_air_nm,
    }


def detect_upper_lower_split(
    materialLayer: np.ndarray,
    dOpt: np.ndarray,
    anatomy_dict: Optional[dict] = None,
    window_size: int = 6,
    crossover_threshold: float = 0.5,
    materials_dict: Optional[dict] = None,
    lambda_nm: float = 1550.0,
) -> Dict[str, Any]:
    """
    Detect the upper/lower stack transition via exact optimal changepoint partitioning.

    Finds the split boundary `k` in [0, N] maximising the number of upper-family layers in
    [:k] plus lower-family layers in [k:], choosing the earliest maximum (immediately
    preceding the first lower-family/a-Si block):
    - 4-material Craig system: upper = {SiO2 (1), Ta2O5 (2)}, lower = {a-Si (3), SiO2:HfO2 (4)}.
    - 3-material Tait system (shared SiO2): partitions on distinguishing high-index layers
      upper = {Ta2O5 (2)} vs lower = {a-Si (3)}.
    """
    del window_size, crossover_threshold  # Retained in signature for caller compatibility
    materialLayer = np.asarray(materialLayer, dtype=int)
    dOpt = np.asarray(dOpt, dtype=float)
    n = len(materialLayer)

    if n < 4:
        return {
            "split_layer_idx": 0,
            "split_layer_num": 0,
            "split_physical_depth_nm": 0.0,
            "split_optical_depth": 0.0,
            "split_efi": 1.0,
            "split_sharpness": 0.0,
            "has_clean_split": False,
            "upper_fraction_before": 0.0,
            "lower_fraction_after": 0.0,
        }

    has_mat4 = (4 in materialLayer) or (materials_dict is not None and 4 in materials_dict)
    if has_mat4:
        is_up = np.isin(materialLayer, list(UPPER_FAMILY_MATERIALS))
        is_lo = np.isin(materialLayer, list(LOWER_FAMILY_MATERIALS))
    else:
        # 3-material system (e.g. Tait): SiO2 is shared, so partition on {Ta2O5 (2), a-Si (3)}
        is_up = materialLayer == 2
        is_lo = materialLayer == 3

    if not np.any(is_lo):
        split_idx = n
    elif not np.any(is_up):
        split_idx = 0
    else:
        cum_up = np.concatenate([[0], np.cumsum(is_up.astype(int))])
        rem_lo = np.concatenate([np.cumsum(is_lo.astype(int)[::-1])[::-1], [0]])
        # argmax picks the earliest k attaining the maximum -> right after last upper doublet
        split_idx = int(np.argmax(cum_up + rem_lo))

    if anatomy_dict is not None:
        z_interfaces = anatomy_dict["z_interfaces_nm"]
        split_phys_nm = float(z_interfaces[split_idx])
        ds = anatomy_dict["ds"]
        E = anatomy_dict["E"]
        split_efi = float(np.interp(split_phys_nm, ds, E))
    else:
        split_phys_nm = 0.0
        for i in range(split_idx):
            mat_idx = int(materialLayer[i])
            n_val = 1.45
            if materials_dict and mat_idx in materials_dict:
                n_val = materials_dict[mat_idx].get("n", 1.45)
            split_phys_nm += float(dOpt[i] * lambda_nm / n_val)
        split_efi = np.nan

    split_opt_depth = float(np.sum(dOpt[:split_idx]))

    # Family purity before/after split (restricted to active upper/lower indicators)
    relevant = is_up | is_lo
    rel_before_lo = is_lo[:split_idx][relevant[:split_idx]]
    rel_before_up = is_up[:split_idx][relevant[:split_idx]]
    rel_after_lo = is_lo[split_idx:][relevant[split_idx:]]
    del rel_before_lo  # readability
    upper_before = float(np.mean(rel_before_up)) if len(rel_before_up) > 0 else 0.0
    lower_after = float(np.mean(rel_after_lo)) if len(rel_after_lo) > 0 else 0.0
    has_clean_split = bool(
        (0 < split_idx < n)
        and (upper_before >= 0.75)
        and (lower_after >= 0.75)
        and (len(rel_before_up) > 0)
        and (len(rel_after_lo) > 0)
    )

    # Local gradient over family indicator
    ind = np.where(is_lo, 1.0, np.where(is_up, 0.0, np.nan))
    valid_ind = ~np.isnan(ind)
    if np.any(valid_ind):
        ind_filled = np.interp(np.arange(n), np.flatnonzero(valid_ind), ind[valid_ind])
        left_i = max(0, split_idx - 2)
        right_i = min(n - 1, max(left_i + 1, split_idx + 2))
        split_sharpness = float(
            (ind_filled[right_i] - ind_filled[left_i]) / max(1, right_i - left_i)
        )
    else:
        split_sharpness = 0.0

    return {
        "split_layer_idx": split_idx,
        "split_layer_num": split_idx,
        "split_physical_depth_nm": split_phys_nm,
        "split_optical_depth": split_opt_depth,
        "split_efi": split_efi,
        "split_sharpness": split_sharpness,
        "has_clean_split": has_clean_split,
        "upper_fraction_before": upper_before,
        "lower_fraction_after": lower_after,
    }


def compute_transition_frequencies(
    material_sequences: List[np.ndarray],
    depth_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute adjacent transition bigram frequencies (e.g. SiO2->Ta2O5, SiO2:HfO2->aSi)
    overall and as a function of normalized coating depth z / D.
    """
    all_bigrams = Counter()
    depth_bigrams = {b: Counter() for b in range(depth_bins)}
    total_transitions = 0

    for seq in material_sequences:
        n = len(seq)
        if n < 2:
            continue
        for i in range(n - 1):
            pair = (int(seq[i]), int(seq[i + 1]))
            norm_depth = (i + 0.5) / (n - 1)
            b_idx = min(depth_bins - 1, int(norm_depth * depth_bins))

            all_bigrams[pair] += 1
            depth_bigrams[b_idx][pair] += 1
            total_transitions += 1

    # Format into probability profiles vs normalized depth
    common_pairs = all_bigrams.most_common(12)
    pair_depth_profiles = {}
    bin_centers = np.linspace(0.5 / depth_bins, 1.0 - 0.5 / depth_bins, depth_bins)

    for pair, _ in common_pairs:
        probs = []
        for b in range(depth_bins):
            total_in_bin = sum(depth_bigrams[b].values())
            p_val = depth_bigrams[b][pair] / max(1, total_in_bin)
            probs.append(float(p_val))
        pair_depth_profiles[f"{pair[0]}->{pair[1]}"] = probs

    return {
        "total_transitions": total_transitions,
        "overall_bigram_counts": {f"{k[0]}->{k[1]}": v for k, v in all_bigrams.items()},
        "bin_centers": list(bin_centers),
        "pair_depth_profiles": pair_depth_profiles,
    }


def detect_motifs(
    material_seq: np.ndarray,
    max_motif_len: int = 5,
) -> Dict[str, Any]:
    """
    Scan material sequence for repeating motifs of length 2, 3, 4, 5 (e.g. AB, ABC, ABAC).
    Quantifies the fraction of the coating explained by its dominant repeating motif.
    """
    material_seq = np.asarray(material_seq, dtype=int)
    n = len(material_seq)
    if n < 4:
        return {"dominant_motif": None, "motif_len": 0, "explained_fraction": 0.0, "all_motifs": []}

    seq_tuple = tuple(material_seq)
    best_motif = None
    best_coverage = 0
    best_repeats = 0
    all_found = []

    for length in range(2, min(max_motif_len + 1, n // 2 + 1)):
        # Extract all non-trivial candidate patterns (must have >=2 distinct materials)
        candidate_patterns = set()
        for i in range(n - length + 1):
            cand = seq_tuple[i : i + length]
            if len(set(cand)) >= 2:
                candidate_patterns.add(cand)

        for cand in candidate_patterns:
            # Count non-overlapping contiguous repetitions
            cand_len = len(cand)
            i = 0
            matches = 0
            max_contiguous = 0
            current_contig = 0
            while i <= n - cand_len:
                if seq_tuple[i : i + cand_len] == cand:
                    matches += 1
                    current_contig += 1
                    max_contiguous = max(max_contiguous, current_contig)
                    i += cand_len
                else:
                    current_contig = 0
                    i += 1

            total_covered = matches * cand_len
            frac = total_covered / n
            if frac > 0.25:
                all_found.append({
                    "motif": list(cand),
                    "length": cand_len,
                    "matches": matches,
                    "max_contiguous": max_contiguous,
                    "coverage_fraction": float(frac),
                })
                if total_covered > best_coverage:
                    best_coverage = total_covered
                    best_motif = list(cand)
                    best_repeats = matches

    return {
        "dominant_motif": best_motif,
        "motif_len": len(best_motif) if best_motif else 0,
        "dominant_matches": best_repeats,
        "explained_fraction": float(best_coverage / n) if n > 0 else 0.0,
        "all_motifs": sorted(all_found, key=lambda x: x["coverage_fraction"], reverse=True),
    }


def compute_transition_complexity(material_seq: np.ndarray) -> Dict[str, Any]:
    """
    Count switches between material families (Upper: {SiO2, Ta2O5} vs Lower: {aSi, SiO2:HfO2}).
    Craig-like architectures have 1 clean transition. Oscillations indicate multi-cavity designs.
    """
    material_seq = np.asarray(material_seq, dtype=int)
    families = [
        "Upper" if m in UPPER_FAMILY_MATERIALS else ("Lower" if m in LOWER_FAMILY_MATERIALS else "Other")
        for m in material_seq
    ]

    # Compress adjacent identical families
    compressed = [families[0]]
    for f in families[1:]:
        if f != compressed[-1]:
            compressed.append(f)

    crossovers = len(compressed) - 1
    is_pure_craig = bool(compressed == ["Upper", "Lower"])

    return {
        "family_sequence_compressed": compressed,
        "num_family_crossovers": crossovers,
        "is_pure_craig_family_order": is_pure_craig,
    }


def detect_nanolayers_and_ablate(
    dOpt: np.ndarray,
    materialLayer: np.ndarray,
    materialParams: dict,
    thickness_threshold_nm: float = 10.0,
    lambda_m: float = 1550e-9,
    wBeam: float = 0.09,
    Temp: float = 10.0,
) -> Dict[str, Any]:
    """
    Detect nanolayers (<10 nm or <20 nm physical thickness) and test their functional impact
    by in silico ablation (merging/removing each nanolayer and recalculating T, A, and CTN).
    """
    ensure_physics_loaded()
    dOpt = np.asarray(dOpt, dtype=float)
    materialLayer = np.asarray(materialLayer, dtype=int)
    n = len(dOpt)
    lambda_nm = lambda_m * 1e9

    n_vals = np.array([materialParams[m]["n"] for m in materialLayer], dtype=float)
    d_phys_nm = (dOpt * lambda_nm) / n_vals

    nanolayer_indices = np.where(d_phys_nm < thickness_threshold_nm)[0]
    nanolayer_count = len(nanolayer_indices)

    if nanolayer_count == 0:
        return {
            "nanolayer_count": 0,
            "nanolayer_indices": [],
            "nanolayer_materials": [],
            "nanolayer_thicknesses_nm": [],
            "ablation_results": [],
            "are_nanolayers_redundant": False,
        }

    # Baseline objectives
    noise_summary, rCoat, dcdp, rbar, r, _ = p.getCoatingThermalNoise(
        dOpt=dOpt, materialLayer=materialLayer, materialParams=materialParams,
        materialSub=1, lambda_=lambda_m, f=100.0, wBeam=wBeam, Temp=Temp, plots=False
    )
    base_ctn = float(noise_summary["BrownianNoise"]) if isinstance(noise_summary["Frequency"], (float, np.floating)) else float(noise_summary["BrownianNoise"][0])
    aLayer = np.array([materialParams[m]["a"] for m in materialLayer], dtype=float)
    base_abs_coat, _, _, _ = getCoatAbsorption(lambda_m, dOpt, aLayer, n_vals, rbar, r)
    base_abs_ppm = float(base_abs_coat * 1e6)
    base_trans_ppm = float(max(0.0, (1.0 - np.abs(rCoat) ** 2) * 1e6 - base_abs_ppm))

    ablation_results = []
    redundant_count = 0

    for idx in nanolayer_indices:
        # Create ablated stack with nanolayer removed
        abl_dOpt = np.delete(dOpt, idx)
        abl_mats = np.delete(materialLayer, idx)
        abl_n = np.delete(n_vals, idx)

        # Recalculate
        noise_sum_abl, rCoat_abl, _, rbar_abl, r_abl, _ = p.getCoatingThermalNoise(
            dOpt=abl_dOpt, materialLayer=abl_mats, materialParams=materialParams,
            materialSub=1, lambda_=lambda_m, f=100.0, wBeam=wBeam, Temp=Temp, plots=False
        )
        abl_ctn = float(noise_sum_abl["BrownianNoise"]) if isinstance(noise_sum_abl["Frequency"], (float, np.floating)) else float(noise_sum_abl["BrownianNoise"][0])
        abl_aLayer = np.array([materialParams[m]["a"] for m in abl_mats], dtype=float)
        abl_abs_coat, _, _, _ = getCoatAbsorption(lambda_m, abl_dOpt, abl_aLayer, abl_n, rbar_abl, r_abl)
        abl_abs_ppm = float(abl_abs_coat * 1e6)
        abl_trans_ppm = float(max(0.0, (1.0 - np.abs(rCoat_abl) ** 2) * 1e6 - abl_abs_ppm))

        rel_delta_trans = abs(abl_trans_ppm - base_trans_ppm) / max(1.0, base_trans_ppm)
        rel_delta_abs = abs(abl_abs_ppm - base_abs_ppm) / max(0.1, base_abs_ppm)
        rel_delta_ctn = abs(abl_ctn - base_ctn) / max(1e-25, base_ctn)

        # Nanolayer is functionally redundant if removal alters objectives by <1%
        is_redundant = bool((rel_delta_trans < 0.01) and (rel_delta_abs < 0.01) and (rel_delta_ctn < 0.01))
        if is_redundant:
            redundant_count += 1

        ablation_results.append({
            "layer_idx": int(idx),
            "material": int(materialLayer[idx]),
            "material_name": materialParams[materialLayer[idx]].get("name", f"Mat_{materialLayer[idx]}"),
            "thickness_nm": float(d_phys_nm[idx]),
            "delta_transmission_ppm": float(abl_trans_ppm - base_trans_ppm),
            "delta_absorption_ppm": float(abl_abs_ppm - base_abs_ppm),
            "delta_ctn": float(abl_ctn - base_ctn),
            "rel_delta_trans": float(rel_delta_trans),
            "rel_delta_abs": float(rel_delta_abs),
            "rel_delta_ctn": float(rel_delta_ctn),
            "is_redundant": is_redundant,
        })

    return {
        "nanolayer_count": nanolayer_count,
        "nanolayer_indices": list(nanolayer_indices.astype(int)),
        "nanolayer_materials": [int(materialLayer[i]) for i in nanolayer_indices],
        "nanolayer_thicknesses_nm": [float(d_phys_nm[i]) for i in nanolayer_indices],
        "ablation_results": ablation_results,
        "redundant_nanolayer_count": redundant_count,
        "are_nanolayers_redundant": bool(redundant_count == nanolayer_count),
    }


def compute_quarter_wave_deviation(dOpt: np.ndarray) -> Dict[str, Any]:
    """
    Quantify deviation of layer optical thicknesses (n * d / lambda) from 0.25 (quarter-wave).
    Identifies if front is QW while rear is detuned, or if half-wave / eighth-wave modes appear.
    """
    dOpt = np.asarray(dOpt, dtype=float)
    abs_dev = np.abs(dOpt - 0.25)
    mean_dev = float(np.mean(abs_dev))
    max_dev = float(np.max(abs_dev))

    # Split stack into front half and rear half
    mid = len(dOpt) // 2
    front_dev = float(np.mean(abs_dev[:mid])) if mid > 0 else 0.0
    rear_dev = float(np.mean(abs_dev[mid:])) if mid > 0 else 0.0

    # Fraction near quarter-wave (+/- 10%)
    near_qw_frac = float(np.mean((dOpt >= 0.225) & (dOpt <= 0.275)))

    return {
        "mean_abs_deviation": mean_dev,
        "max_abs_deviation": max_dev,
        "front_mean_dev": front_dev,
        "rear_mean_dev": rear_dev,
        "near_quarter_wave_fraction": near_qw_frac,
        "is_front_more_qw_than_rear": bool(front_dev < rear_dev),
    }


def compute_optical_budget_spending(
    dOpt: np.ndarray,
    materialLayer: np.ndarray,
    materialParams: dict,
    lambda_nm: float = 1550.0,
) -> Dict[str, Any]:
    """
    Compare physical thickness and optical thickness occupied by each material.
    Answers: where does the optimizer spend its optical thickness?
    """
    dOpt = np.asarray(dOpt, dtype=float)
    materialLayer = np.asarray(materialLayer, dtype=int)

    n_vals = np.array([materialParams[m]["n"] for m in materialLayer], dtype=float)
    d_phys_nm = (dOpt * lambda_nm) / n_vals

    total_phys_nm = float(np.sum(d_phys_nm))
    total_opt = float(np.sum(dOpt))

    budget_by_material = {}
    for mat_id, mat_info in materialParams.items():
        if mat_id == 0 or mat_id == 999:
            continue
        mask = materialLayer == mat_id
        layer_count = int(np.sum(mask))
        phys_nm = float(np.sum(d_phys_nm[mask])) if layer_count > 0 else 0.0
        opt_thick = float(np.sum(dOpt[mask])) if layer_count > 0 else 0.0
        mean_opt = float(np.mean(dOpt[mask])) if layer_count > 0 else 0.0
        mean_phys = float(np.mean(d_phys_nm[mask])) if layer_count > 0 else 0.0

        budget_by_material[mat_id] = {
            "name": mat_info.get("name", f"Mat_{mat_id}"),
            "layer_count": layer_count,
            "physical_thickness_nm": phys_nm,
            "physical_fraction": phys_nm / max(1e-12, total_phys_nm),
            "optical_thickness": opt_thick,
            "optical_fraction": opt_thick / max(1e-12, total_opt),
            "mean_optical_thickness": mean_opt,
            "mean_physical_thickness_nm": mean_phys,
        }

    return {
        "total_physical_nm": total_phys_nm,
        "total_optical": total_opt,
        "budget_by_material": budget_by_material,
    }


def compute_material_entropy(
    materialLayer: np.ndarray,
    d_phys_nm: np.ndarray,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """
    Divide stack into depth segments and compute Shannon material entropy H(z).
    Strongly partitioned multimaterial designs have low entropy at front and rear,
    with an entropy peak at the transition zone.
    """
    materialLayer = np.asarray(materialLayer, dtype=int)
    d_phys_nm = np.asarray(d_phys_nm, dtype=float)

    z_interfaces = np.insert(np.cumsum(d_phys_nm), 0, 0.0)
    total_depth = z_interfaces[-1]

    bin_edges = np.linspace(0.0, total_depth, n_bins + 1)
    bin_entropies = []
    bin_compositions = []

    unique_mats = sorted([int(m) for m in np.unique(materialLayer) if m not in (0, 999)])
    if not unique_mats or total_depth <= 0:
        return {
            "n_bins": n_bins,
            "bin_edges_nm": list(bin_edges),
            "bin_entropies": [0.0] * n_bins,
            "mean_entropy": 0.0,
            "max_entropy": 0.0,
            "max_entropy_bin_idx": 0,
            "bin_compositions": [{} for _ in range(n_bins)],
        }

    for b in range(n_bins):
        z_start = bin_edges[b]
        z_end = bin_edges[b + 1]
        bin_width = z_end - z_start

        # Accumulate physical thickness of each active material in this bin
        mat_thicknesses = {m: 0.0 for m in unique_mats}
        for j in range(len(materialLayer)):
            m = int(materialLayer[j])
            if m in (0, 999):
                continue
            l_start = z_interfaces[j]
            l_end = z_interfaces[j + 1]
            overlap = max(0.0, min(z_end, l_end) - max(z_start, l_start))
            if overlap > 0:
                mat_thicknesses[m] += overlap

        total_bin_thick = sum(mat_thicknesses.values())
        if total_bin_thick > 0 and len(unique_mats) > 1:
            probs = [t / total_bin_thick for t in mat_thicknesses.values() if t > 0]
            # Shannon entropy in bits, normalized by log2(len(unique_mats))
            norm = math.log2(len(unique_mats))
            entropy = -sum(p * math.log2(p) for p in probs) / norm if norm > 0 else 0.0
        else:
            entropy = 0.0

        bin_entropies.append(float(entropy))
        bin_compositions.append({m: float(t / max(1e-12, total_bin_thick)) for m, t in mat_thicknesses.items()})

    return {
        "n_bins": n_bins,
        "bin_edges_nm": list(bin_edges),
        "bin_entropies": bin_entropies,
        "mean_entropy": float(np.mean(bin_entropies)),
        "max_entropy": float(np.max(bin_entropies)),
        "max_entropy_bin_idx": int(np.argmax(bin_entropies)),
        "bin_compositions": bin_compositions,
    }


def compute_craig_likeness(
    materialLayer: np.ndarray,
    split_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute quantitative 'Craig-likeness' score on [0, 1]:
    - fraction of Ta2O5 / SiO2 before split
    - fraction of aSi / SiO2:HfO2 after split
    - penalty for family crossovers beyond 1
    """
    materialLayer = np.asarray(materialLayer, dtype=int)
    n = len(materialLayer)
    if n < 4:
        return {"craig_likeness_score": 0.0, "details": {}}

    if split_idx is None:
        # Detect split index
        split_res = detect_upper_lower_split(materialLayer, np.full(n, 0.25))
        split_idx = split_res["split_layer_idx"]

    upper_part = materialLayer[:split_idx]
    lower_part = materialLayer[split_idx:]

    frac_upper_before = float(np.mean([m in UPPER_FAMILY_MATERIALS for m in upper_part])) if len(upper_part) > 0 else 0.0
    frac_lower_after = float(np.mean([m in LOWER_FAMILY_MATERIALS for m in lower_part])) if len(lower_part) > 0 else 0.0

    complexity = compute_transition_complexity(materialLayer)
    crossovers = complexity["num_family_crossovers"]
    crossover_penalty = max(0.0, 1.0 - 0.5 * max(0, crossovers - 1))

    # Balanced Craig-likeness score
    score = (frac_upper_before + frac_lower_after + crossover_penalty) / 3.0

    return {
        "craig_likeness_score": float(np.clip(score, 0.0, 1.0)),
        "fraction_upper_before": frac_upper_before,
        "fraction_lower_after": frac_lower_after,
        "crossover_penalty": float(crossover_penalty),
        "num_crossovers": crossovers,
        "split_idx": int(split_idx),
    }


def compute_levenshtein_distance(seq1: Union[str, List[int]], seq2: Union[str, List[int]]) -> int:
    """Compute Levenshtein edit distance between two material sequences."""
    s1 = list(seq1)
    s2 = list(seq2)
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return int(dp[m, n])


def cluster_designs_by_sequence(
    designs_list: List[np.ndarray],
    n_clusters: int = 3,
) -> Dict[str, Any]:
    """
    Cluster material sequences using pairwise edit distance into recurring architectural families.
    """
    num_designs = len(designs_list)
    if num_designs < n_clusters:
        return {"cluster_labels": [0] * num_designs, "cluster_representatives": [0]}

    # Pairwise distance matrix
    dist_mat = np.zeros((num_designs, num_designs))
    for i in range(num_designs):
        for j in range(i + 1, num_designs):
            d = compute_levenshtein_distance(designs_list[i], designs_list[j])
            dist_mat[i, j] = d
            dist_mat[j, i] = d

    # Medoid-based clustering
    from sklearn.cluster import AgglomerativeClustering
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
    ).fit(dist_mat)

    labels = clustering.labels_

    # Find medoid for each cluster (design with minimal sum of distances within cluster)
    reps = []
    for c in range(n_clusters):
        c_indices = np.where(labels == c)[0]
        if len(c_indices) == 0:
            continue
        sub_dist = dist_mat[np.ix_(c_indices, c_indices)]
        medoid_local = np.argmin(np.sum(sub_dist, axis=1))
        reps.append(int(c_indices[medoid_local]))

    return {
        "cluster_labels": [int(x) for x in labels],
        "cluster_representatives": reps,
        "mean_intra_cluster_distance": float(np.mean([dist_mat[i, j] for i in range(num_designs) for j in range(i + 1, num_designs) if labels[i] == labels[j]]) if num_designs > 1 else 0.0),
    }


def build_aligo_benchmark_design(
    n_layers: int = 38,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct canonical proprietary aLIGO LMA 38-layer baseline design from tests/test_aligo_gold_standard.py:
    1 top SiO2 layer (0.0617 QW), followed by 18 pairs of [Ti:Ta2O5 (0.8591 QW), SiO2 (1.1371 QW)],
    and 1 bottom Ti:Ta2O5 layer (1.1068 QW) adjacent to substrate.
    Oriented from vacuum (z=0) down to substrate (z=D).
    Total = 38 layers, physical thickness ~5875 nm at 1064 nm.
    """
    coating_design_qw = [(2, 1.1068)]
    coating_design_qw += [(1, 1.1371), (2, 0.8591)] * 18
    coating_design_qw += [(1, 0.0617)]

    # Reverse order as done in cell 26 of real_aLIGO.ipynb (df.iloc[::-1])
    coating_design_qw = coating_design_qw[::-1]

    materialLayer = np.array([material for material, _ in coating_design_qw], dtype=int)
    dOpt = np.array([thickness_qw for _, thickness_qw in coating_design_qw], dtype=float) / 4.0
    return dOpt, materialLayer


def build_craig_benchmark_design(
    n_layers: int = 24,
    n_top_pairs: int = 2,
    lambda_m: float = 1550e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct canonical Craig et al. (PRL 122, 231102, 2019) benchmark design:
    - n_top_pairs bilayers of [Ta2O5 (2), SiO2 (1)] on top (incident from vacuum) (default: 2 pairs = 4 layers)
    - (n_layers - 2*n_top_pairs)//2 bilayers of [aSi (3), SiO2:HfO2 (4)] in lower stack (default: 10 pairs = 20 layers)
    Total = 24 layers (12 bilayers), total physical thickness ~4059 nm.
    All layers set to quarter-wave thickness (dOpt = 0.25).
    """
    layers = []
    # Top pairs (vacuum side)
    for _ in range(n_top_pairs):
        layers.append((0.25, 2))  # Ta2O5
        layers.append((0.25, 1))  # SiO2

    # Bottom pairs (substrate side)
    n_bot_pairs = (n_layers - len(layers)) // 2
    for _ in range(n_bot_pairs):
        layers.append((0.25, 3))  # aSi
        layers.append((0.25, 4))  # SiO2:HfO2

    # Pad with SiO2 if odd layer count remains
    while len(layers) < n_layers:
        layers.append((0.25, 1))

    dOpt = np.array([l[0] for l in layers], dtype=float)
    materialLayer = np.array([l[1] for l in layers], dtype=int)
    return dOpt, materialLayer


def build_tait_benchmark_design(
    n_layers: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct canonical Tait et al. (PRL 125, 011102, 2020) multimaterial benchmark design:
    - Upper stack: 5 bilayers of [SiO2 (1), Ta2O5 (2)] (incident from vacuum)
    - Lower stack: 5 bilayers of [SiO2 (1), aSi (3)] adjacent to substrate
    Total = 20 layers (10 bilayers), total physical thickness ~5320 nm at 2000 nm.
    All layers set to quarter-wave optical thickness (dOpt = 0.25).
    """
    layers = []
    # 5 bilayers SiO2 (1) / Ta2O5 (2)
    for _ in range(5):
        layers.append((0.25, 1))  # SiO2
        layers.append((0.25, 2))  # Ta2O5
    # 5 bilayers SiO2 (1) / aSi (3)
    for _ in range(5):
        layers.append((0.25, 1))  # SiO2
        layers.append((0.25, 3))  # aSi

    if n_layers != len(layers):
        layers = layers[:n_layers]

    dOpt = np.array([l[0] for l in layers], dtype=float)
    materialLayer = np.array([l[1] for l in layers], dtype=int)
    return dOpt, materialLayer


def get_study_benchmark_design(
    materials_params: Optional[dict] = None,
    n_layers: Optional[int] = None,
    wavelength_nm: float = 1064.0,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Dynamically resolve the appropriate benchmark design for a given study:
    - 1064 nm / 38 layers / 2 materials: aLIGO Gold Standard (38-L)
    - 2000 nm / 20 layers / 3 materials: Tait et al. PRL (20-L)
    - 1550 nm / 24-50 layers / 4 materials: Craig et al. (24-L)
    Returns: (dOpt, materialLayer, benchmark_name)
    """
    study_key = None
    if materials_params is not None:
        real_mats = {
            k for k in materials_params.keys()
            if k not in (0, 999, "air", "Air")
        }
        if len(real_mats) >= 4:
            study_key = "craig"
        elif len(real_mats) == 3:
            study_key = "tait" if abs(wavelength_nm - 1550.0) > 100.0 else "craig"
        else:
            study_key = "tait" if abs(wavelength_nm - 2000.0) < 100.0 else "aligo"

    if study_key is None:
        if abs(wavelength_nm - 2000.0) < 100.0:
            study_key = "tait"
        elif abs(wavelength_nm - 1550.0) < 100.0:
            study_key = "craig"
        elif abs(wavelength_nm - 1064.0) < 50.0:
            study_key = "aligo"
        elif n_layers == 20:
            study_key = "tait"
        elif n_layers == 38:
            study_key = "aligo"
        else:
            study_key = "craig"

    if study_key == "tait":
        dOpt, mats = build_tait_benchmark_design(n_layers=20 if n_layers is None else n_layers)
        return dOpt, mats, "Tait et al. PRL (20-L)"
    elif study_key == "aligo":
        dOpt, mats = build_aligo_benchmark_design(n_layers=38)
        return dOpt, mats, "aLIGO Gold Standard (38-L)"
    else:
        dOpt, mats = build_craig_benchmark_design(n_layers=24)
        return dOpt, mats, "Craig et al. (24-L)"


def compute_benchmark_likeness(
    dOpt: np.ndarray,
    materialLayer: np.ndarray,
    benchmark_dOpt: np.ndarray,
    benchmark_materialLayer: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute quantitative likeness score to a benchmark design on [0, 1]:
    - Material sequence agreement (Levenshtein edit similarity)
    - Optical thickness profile correlation / MAE
    """
    dOpt = np.asarray(dOpt, dtype=float)
    materialLayer = np.asarray(materialLayer, dtype=int)
    bm_dOpt = np.asarray(benchmark_dOpt, dtype=float)
    bm_mats = np.asarray(benchmark_materialLayer, dtype=int)

    # 1. Sequence edit distance
    dist = compute_levenshtein_distance(materialLayer, bm_mats)
    max_len = max(len(materialLayer), len(bm_mats), 1)
    seq_sim = max(0.0, 1.0 - (dist / max_len))

    # 2. Thickness profile alignment
    min_len = min(len(dOpt), len(bm_dOpt))
    if min_len > 0:
        mae = float(np.mean(np.abs(dOpt[:min_len] - bm_dOpt[:min_len])))
        thick_sim = float(np.exp(-mae / 0.1))  # 1.0 if identical, decays with MAE
    else:
        thick_sim = 0.0

    score = 0.5 * seq_sim + 0.5 * thick_sim
    return {
        "benchmark_likeness_score": float(np.clip(score, 0.0, 1.0)),
        "sequence_similarity": float(seq_sim),
        "thickness_similarity": float(thick_sim),
        "edit_distance": int(dist),
    }


def run_perturbation_suite(
    dOpt: np.ndarray,
    materialLayer: np.ndarray,
    materialParams: dict,
    lambda_m: float = 1550e-9,
    wBeam: float = 0.09,
    Temp: float = 10.0,
) -> Dict[str, Any]:
    """
    Perform targeted perturbation/ablation tests to test feature indispensability:
    1. Swap top Ta2O5 layer with high-absorption aSi
    2. Move split boundary earlier by 1 doublet (replace 1 Ta2O5/SiO2 with aSi/SiO2:HfO2)
    3. Move split boundary later by 1 doublet
    4. Force all layers to strict quarter-wave (dOpt = 0.25)
    """
    ensure_physics_loaded()
    dOpt = np.asarray(dOpt, dtype=float)
    materialLayer = np.asarray(materialLayer, dtype=int)
    n = len(dOpt)

    # Base values
    base_anat = compute_coating_anatomy(dOpt, materialLayer, materialParams, lambda_m, wBeam, Temp)

    tests = {}

    # Test 1: Swap layer 0 (front high-index) with aSi (3)
    p1_mats = materialLayer.copy()
    p1_mats[0] = 3
    t1_anat = compute_coating_anatomy(dOpt, p1_mats, materialParams, lambda_m, wBeam, Temp)
    tests["swap_front_with_asi"] = {
        "description": "Replace front layer with high-absorption aSi",
        "absorption_ppm": t1_anat["absorption_ppm"],
        "delta_absorption_ppm": t1_anat["absorption_ppm"] - base_anat["absorption_ppm"],
        "thermal_noise": t1_anat["thermal_noise"],
        "delta_thermal_noise": t1_anat["thermal_noise"] - base_anat["thermal_noise"],
    }

    # Test 2: Force all layers to quarter-wave (dOpt = 0.25)
    p2_dOpt = np.full(n, 0.25)
    t2_anat = compute_coating_anatomy(p2_dOpt, materialLayer, materialParams, lambda_m, wBeam, Temp)
    tests["force_all_quarter_wave"] = {
        "description": "Clamp all layers to exact quarter-wave thickness (dOpt = 0.25)",
        "transmission_ppm": t2_anat["transmission_ppm"],
        "absorption_ppm": t2_anat["absorption_ppm"],
        "thermal_noise": t2_anat["thermal_noise"],
        "delta_transmission_ppm": t2_anat["transmission_ppm"] - base_anat["transmission_ppm"],
        "delta_absorption_ppm": t2_anat["absorption_ppm"] - base_anat["absorption_ppm"],
        "delta_thermal_noise": t2_anat["thermal_noise"] - base_anat["thermal_noise"],
    }

    # Test 3: Shift split boundary
    split_info = detect_upper_lower_split(materialLayer, dOpt)
    s_idx = split_info["split_layer_idx"]
    if s_idx >= 4 and s_idx <= n - 4:
        # Move split 2 layers earlier (more aSi)
        p3_mats = materialLayer.copy()
        p3_mats[s_idx - 2] = 3
        p3_mats[s_idx - 1] = 4
        t3_anat = compute_coating_anatomy(dOpt, p3_mats, materialParams, lambda_m, wBeam, Temp)
        tests["shift_split_earlier"] = {
            "description": "Shift split 1 doublet earlier toward vacuum",
            "absorption_ppm": t3_anat["absorption_ppm"],
            "delta_absorption_ppm": t3_anat["absorption_ppm"] - base_anat["absorption_ppm"],
            "thermal_noise": t3_anat["thermal_noise"],
            "delta_thermal_noise": t3_anat["thermal_noise"] - base_anat["thermal_noise"],
        }

    return {
        "base_transmission_ppm": base_anat["transmission_ppm"],
        "base_absorption_ppm": base_anat["absorption_ppm"],
        "base_thermal_noise": base_anat["thermal_noise"],
        "perturbations": tests,
    }


def evaluate_single_design_record(
    dOpt: np.ndarray,
    materialLayer: np.ndarray,
    materials_params: dict,
    substrate_index: int = 1,
    lambda_m: float = 1550e-9,
    f: float = 100.0,
    wBeam: float = 0.09,
    Temp: float = 10.0,
) -> Dict[str, Any]:
    """
    Fast evaluation of all noise sources (Brownian, Thermo-Optic, Thermo-Elastic,
    Thermo-Refractive, Total Thermal Noise) and structural/physical metrics for
    a single design without requiring high-resolution continuous EFI grids.
    """
    materialLayer = np.asarray(materialLayer, dtype=int)
    dOpt = np.asarray(dOpt, dtype=float)

    nSub = materials_params[substrate_index]["n"]
    nLayer = np.array([materials_params[m]["n"] for m in materialLayer], dtype=float)
    aLayer = np.array([materials_params[m]["a"] for m in materialLayer], dtype=float)

    # 1. Optical reflection & phase derivatives
    rCoat, dcdp, rbar, r = getCoatRefl2(1, nSub, nLayer, dOpt)

    # 2. Absorption & Transmission (continuous EFI integration via CalculateEFI_tmm)
    lambda_nm = float(lambda_m * 1e9)
    try:
        from coatopt.environments.utils.EFI_tmm import CalculateEFI_tmm
        air_idx = 0 if 0 in materials_params else "air"
        _, _, _, _, _, abs_efi_ppm, refl_efi = CalculateEFI_tmm(
            dOpt=dOpt,
            materialLayer=materialLayer,
            materialParams=materials_params,
            lambda_=lambda_nm,
            t_air=500,
            polarisation="p",
            plots=False,
            air_index=air_idx,
            substrate_index=substrate_index,
        )
        abs_ppm = float(abs_efi_ppm)
        refl = float(refl_efi)
        trans_ppm = float(max(0.0, (1.0 - refl) * 1e6 - abs_ppm))
    except Exception:
        absCoat, absLayer, powerLayer, rho = getCoatAbsorption(lambda_m, dOpt, aLayer, nLayer, rbar, r)
        abs_ppm = float(absCoat * 1e6)
        refl = float(np.abs(rCoat) ** 2)
        trans_ppm = float(max(0.0, (1.0 - refl) * 1e6 - abs_ppm))

    # 3. All Thermal Noise Sources
    SbrZ, StoZ, SteZ, StrZ, brLayer = getCoatNoise2(
        f, lambda_m, wBeam, Temp, materials_params, substrate_index, materialLayer, dOpt, dcdp
    )

    ctn_brownian = float(np.sqrt(max(0.0, SbrZ)))
    noise_to = float(np.sqrt(max(0.0, StoZ)))
    noise_te = float(np.sqrt(max(0.0, SteZ)))
    noise_tr = float(np.sqrt(max(0.0, StrZ)))
    noise_total = float(np.sqrt(max(0.0, SbrZ + StoZ)))

    # 4. Physical thickness
    d_phys_nm = (dOpt * lambda_m / nLayer) * 1e9
    total_phys_thickness_nm = float(np.sum(d_phys_nm))
    total_opt_depth = float(np.sum(dOpt))

    # Mechanical loss disentanglement components
    phiN = np.array([materials_params[m].get("phiM", 0.0) for m in materialLayer], dtype=float)
    dGeo = dOpt * lambda_m / nLayer
    sum_d_phi_m = float(np.sum(dGeo * phiN))
    sum_d_phi_nm = float(sum_d_phi_m * 1e9)
    sum_b_d_phi_m = float(np.sum(brLayer * dGeo * phiN))
    sum_b_d_phi_nm = float(sum_b_d_phi_m * 1e9)
    optical_leverage = float(sum_b_d_phi_m / sum_d_phi_m) if sum_d_phi_m > 0 else 0.0

    # 5. Structural metrics
    split_res = detect_upper_lower_split(
        materialLayer, dOpt, materials_dict=materials_params, lambda_nm=lambda_m * 1e9
    )
    motif_res = detect_motifs(materialLayer)
    comp_res = compute_transition_complexity(materialLayer)
    craig_res = compute_craig_likeness(materialLayer, split_res["split_layer_idx"])
    qw_res = compute_quarter_wave_deviation(dOpt)
    ent_res = compute_material_entropy(materialLayer, d_phys_nm, n_bins=5)

    bm_dOpt, bm_mats, bm_name = get_study_benchmark_design(materials_params, len(materialLayer), lambda_m * 1e9)
    bm_res = compute_benchmark_likeness(dOpt, materialLayer, bm_dOpt, bm_mats)

    return {
        "recalc_trans_ppm": trans_ppm,
        "recalc_abs_ppm": abs_ppm,
        "ctn_brownian": ctn_brownian,
        "noise_thermo_optic": noise_to,
        "noise_thermo_elastic": noise_te,
        "noise_thermo_refractive": noise_tr,
        "noise_total_thermal": noise_total,
        "sum_d_phi_m": sum_d_phi_m,
        "sum_d_phi_nm": sum_d_phi_nm,
        "sum_b_d_phi_m": sum_b_d_phi_m,
        "sum_b_d_phi_nm": sum_b_d_phi_nm,
        "optical_leverage": optical_leverage,
        "total_phys_thickness_nm": total_phys_thickness_nm,
        "total_opt_depth": total_opt_depth,
        "split_layer_num": split_res["split_layer_num"],
        "split_phys_depth_nm": split_res["split_physical_depth_nm"],
        "split_opt_depth": split_res["split_optical_depth"],
        "split_sharpness": split_res["split_sharpness"],
        "has_clean_split": split_res["has_clean_split"],
        "upper_fraction_before": split_res["upper_fraction_before"],
        "lower_fraction_after": split_res["lower_fraction_after"],
        "craig_likeness_score": craig_res["craig_likeness_score"],
        "benchmark_likeness_score": bm_res["benchmark_likeness_score"],
        "num_family_crossovers": comp_res["num_family_crossovers"],
        "dominant_motif": str(motif_res["dominant_motif"]),
        "dominant_motif_len": motif_res["motif_len"],
        "motif_explained": motif_res["explained_fraction"],
        "qw_mean_abs_dev": qw_res["mean_abs_deviation"],
        "qw_max_abs_dev": qw_res["max_abs_deviation"],
        "nanolayer_count_10nm": int(np.sum(d_phys_nm < 10.0)),
        "nanolayer_count_20nm": int(np.sum(d_phys_nm < 20.0)),
        "entropy_bin_1": ent_res["bin_entropies"][0],
        "entropy_bin_2": ent_res["bin_entropies"][1],
        "entropy_bin_3": ent_res["bin_entropies"][2],
        "entropy_bin_4": ent_res["bin_entropies"][3],
        "entropy_bin_5": ent_res["bin_entropies"][4],
    }


def enrich_dataset_mechanical_loss(
    df: pd.DataFrame,
    materials_params: Dict[int, Any],
    lambda_m: float = 1550e-9,
    Temp: float = 10.0,
    wBeam: float = 0.09,
    f: float = 100.0,
    substrate_index: int = 1,
) -> pd.DataFrame:
    """
    Vectorized computation of unweighted loss, phase-weighted loss, material thicknesses,
    and optical leverage factor across a Pareto dataframe.
    """
    out = df.copy()

    phi_map = {m: materials_params[m].get("phiM", 0.0) for m in materials_params}
    phi_map[0] = 0.0
    n_map = {m: materials_params[m].get("n", 1.0) for m in materials_params}
    n_map[0] = 1.0

    kB = 1.380649e-23
    kBT = kB * Temp
    w = 2 * np.pi * f
    ySub = materials_params[substrate_index]["Y"]
    pratSub = materials_params[substrate_index]["prat"]

    # Brownian noise scalar constant: S_br = C_const * sum(b_j * d_j * phi_j)
    C_const = (4 * kBT / (np.pi * wBeam**2 * w)) * (1 - pratSub - 2 * pratSub**2) / ySub

    thick_cols = [c for c in df.columns if c.startswith("thickness_")]
    mat_cols = [c for c in df.columns if c.startswith("material_")]

    if thick_cols and mat_cols:
        dOpt_mat = out[thick_cols].values
        mat_mat = out[mat_cols].values.astype(int)

        n_mat = np.vectorize(lambda x: n_map.get(x, 1.0))(mat_mat)
        phi_mat = np.vectorize(lambda x: phi_map.get(x, 0.0))(mat_mat)

        dGeo_m = np.where(mat_mat == 0, 0.0, dOpt_mat * lambda_m / n_mat)
        dGeo_nm = dGeo_m * 1e9

        out["sum_d_phi_m"] = np.sum(dGeo_m * phi_mat, axis=1)
        out["sum_d_phi_nm"] = out["sum_d_phi_m"] * 1e9

        # Phase-weighted loss from CTN: sum_b_d_phi_m = S_br / C_const
        if "ctn_brownian" in out.columns:
            out["sum_b_d_phi_m"] = (out["ctn_brownian"].values ** 2) / C_const
            out["sum_b_d_phi_nm"] = out["sum_b_d_phi_m"] * 1e9
            out["optical_leverage"] = np.where(
                out["sum_d_phi_m"] > 0, out["sum_b_d_phi_m"] / out["sum_d_phi_m"], 0.0
            )

        # Total and individual material physical thicknesses
        out["total_phys_thickness_nm"] = np.sum(dGeo_nm, axis=1)
        out["total_thickness_nm"] = out["total_phys_thickness_nm"]
        out["d_ta2o5_nm"] = np.sum(np.where(mat_mat == 2, dGeo_nm, 0.0), axis=1)
        out["d_sio2_nm"] = np.sum(np.where(mat_mat == 1, dGeo_nm, 0.0), axis=1)
        out["d_asi_nm"] = np.sum(np.where(mat_mat == 3, dGeo_nm, 0.0), axis=1)
        out["d_sio2hfo2_nm"] = np.sum(np.where(mat_mat == 4, dGeo_nm, 0.0), axis=1)

    return out


def compute_partial_correlations(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    ctrl_col: str,
) -> Tuple[float, float, float, float]:
    """
    Computes raw and partial Pearson and Spearman correlations between x_col and y_col
    controlling for ctrl_col.
    Returns: (raw_pearson, raw_spearman, partial_pearson, partial_spearman)
    """
    from scipy import stats

    valid = df[[x_col, y_col, ctrl_col]].dropna()
    if len(valid) < 3:
        return 0.0, 0.0, 0.0, 0.0

    x = valid[x_col].values
    y = valid[y_col].values
    z = valid[ctrl_col].values

    std_x = np.std(x)
    std_y = np.std(y)
    std_z = np.std(z)

    if std_x == 0 or std_y == 0 or std_z == 0 or np.isnan(std_x) or np.isnan(std_y) or np.isnan(std_z):
        return 0.0, 0.0, 0.0, 0.0

    raw_r = float(stats.pearsonr(x, y)[0])
    raw_rho = float(stats.spearmanr(x, y)[0])

    sx, ix, _, _, _ = stats.linregress(z, x)
    rx = x - (sx * z + ix)

    sy, iy, _, _, _ = stats.linregress(z, y)
    ry = y - (sy * z + iy)

    std_rx = np.std(rx)
    std_ry = np.std(ry)
    if std_rx == 0 or std_ry == 0 or np.isnan(std_rx) or np.isnan(std_ry):
        return raw_r, raw_rho, 0.0, 0.0

    part_r = float(stats.pearsonr(rx, ry)[0])
    part_rho = float(stats.spearmanr(rx, ry)[0])

    return raw_r, raw_rho, part_r, part_rho


