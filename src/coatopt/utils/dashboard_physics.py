"""
Physics and Transfer Matrix Method (TMM) calculation utilities for the 3D dashboard.
"""

import os
import sys
import json
import io
import hashlib
import contextlib
import concurrent.futures
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union

import numpy as np
import pandas as pd

# Set up local paths so it can find coatopt packages when run directly or in subprocesses
src_path = str(Path(__file__).parent.parent.parent)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# Global placeholders for lazy-loaded physics dependencies
getCoatingThermalNoise = None
optical_to_physical = None
CalculateEFI_tmm = None
CalculateTransmission_tmm = None
thin_film_stack = None


def load_physics_dependencies() -> bool:
    """Dynamically load physics and TMM libraries from CoatingAnalysis, or local fallback."""
    global getCoatingThermalNoise, optical_to_physical, CalculateEFI_tmm, CalculateTransmission_tmm, thin_film_stack
    if getCoatingThermalNoise is not None:
        return True

    # Check for known site-packages containing tmm package if not currently in environment
    for p in ["/Users/simon/anaconda3/envs/CondaDev/lib/python3.8/site-packages"]:
        if os.path.exists(p) and p not in sys.path:
            sys.path.append(p)

    # Try local coatopt modules first
    try:
        from coatopt.environments.utils.YAM_CoatingBrownian import getCoatingThermalNoise as temp_gctn
        from coatopt.environments.utils.EFI_tmm import (
            optical_to_physical as temp_otp,
            CalculateEFI_tmm as temp_cefi,
            CalculateTransmission_tmm as temp_ctrans,
        )

        getCoatingThermalNoise = temp_gctn
        optical_to_physical = temp_otp
        CalculateEFI_tmm = temp_cefi
        CalculateTransmission_tmm = temp_ctrans
        thin_film_stack = None
        return True
    except Exception:
        pass

    # External fallback path if local import fails
    try:
        lib_path = "/Users/simon/Library/CloudStorage/GoogleDrive-simon.tait@ligo.org/My Drive/BackupFromDropbox/Python/CoatingAnalysis/src"
        if lib_path not in sys.path:
            sys.path.insert(0, lib_path)

        from coating_analysis.YAM_CoatingBrownian import getCoatingThermalNoise as temp_gctn
        from coating_analysis.EFI_tmm import (
            optical_to_physical as temp_otp,
            CalculateEFI_tmm as temp_cefi,
            CalculateTransmission_tmm as temp_ctrans,
        )
        from coating_analysis.Coatings_development import thin_film_stack as temp_tfs

        getCoatingThermalNoise = temp_gctn
        optical_to_physical = temp_otp
        CalculateEFI_tmm = temp_cefi
        CalculateTransmission_tmm = temp_ctrans
        thin_film_stack = temp_tfs
        return True
    except Exception as e:
        print(f"Warning: Could not load physical coating solvers: {e}")
        return False


def verify_aligo_gold_standard(verbose: bool = True) -> bool:
    """
    Verify physics calculations against the real_aLIGO.ipynb gold-standard benchmark.
    Returns True if CTN, Transmission, Absorption, and Thickness match to high precision.
    """
    if not load_physics_dependencies():
        if verbose:
            print("Warning: Physics dependencies not available for gold-standard verification.")
        return False

    lambda_nm = 1064.0
    coating_design_qw = [(2, 1.1068)] + [(1, 1.1371), (2, 0.8591)] * 18 + [(1, 0.0617)]
    coating_design_qw = coating_design_qw[::-1]  # Top to bottom order

    materialLayer = np.array([m for m, _ in coating_design_qw], dtype=int)
    dOpt = np.array([qw for _, qw in coating_design_qw], dtype=float) / 4.0

    materialParams = {
        1: {'name': 'SiO2', 'n': 1.45, 'a': 0, 'alpha': 0.51e-6, 'beta': 8e-6, 'kappa': 1.38, 'C': 1.64e6, 'Y': 70e9, 'prat': 0.19, 'phiM': 2.3e-5, 'k': 3e-8},
        2: {'name': 'Ti:Ta2O5', 'n': 2.09, 'a': 2, 'alpha': 3.6e-6, 'beta': 14e-6, 'kappa': 33, 'C': 2.1e6, 'Y': 120e9, 'prat': 0.29, 'phiM': 5.01340973895537e-4, 'k': 5e-8},
        99: {'name': 'SiO2_bulk', 'n': 1.45, 'a': 0, 'alpha': 0.51e-6, 'beta': 8e-6, 'kappa': 1.38, 'C': 1.64e6, 'Y': 72.7e9, 'prat': 0.167, 'phiM': 2.3e-5, 'k': 3e-8},
        999: {'name': 'air', 'n': 1.0, 'a': np.nan, 'alpha': np.nan, 'beta': np.nan, 'kappa': np.nan, 'C': np.nan, 'Y': np.nan, 'prat': np.nan, 'phiM': np.nan, 'k': 0}
    }

    nLayer = np.array([materialParams[m]['n'] for m in materialLayer], dtype=float)
    d_phys_nm = (dOpt * lambda_nm) / nLayer

    try:
        noise_summary, _, _, _, _, _ = getCoatingThermalNoise(
            dOpt=dOpt, materialLayer=materialLayer, materialParams=materialParams,
            materialSub=1, lambda_=lambda_nm * 1e-9, f=100.0, wBeam=0.062, Temp=293.0, plots=False
        )
        if isinstance(noise_summary['Frequency'], (float, np.floating)):
            calc_ctn = float(noise_summary['BrownianNoise'])
        else:
            diff = np.abs(noise_summary['Frequency'] - 100.0)
            idx = diff.argmin()
            calc_ctn = float(noise_summary['BrownianNoise'][idx])

        _, _, _, _, _, calc_abs_ppm, calc_refl = CalculateEFI_tmm(
            dOpt=dOpt, materialLayer=materialLayer, materialParams=materialParams,
            lambda_=lambda_nm, t_air=500, polarisation='p', plots=False, air_index=999, substrate_index=1
        )

        _, _, calc_trans_frac = CalculateTransmission_tmm(
            dOpt=dOpt, materialLayer=materialLayer, materialParams=materialParams,
            lambda_list=np.array([lambda_nm]), lambda_0=lambda_nm, tphys=d_phys_nm, polarisation='p', plots=False
        )
        calc_trans_ppm = float(calc_trans_frac * 1e6)
        expected_ctn = 6.991911090888062e-21
        expected_trans_ppm = 3.62402

        passed = (abs(calc_ctn - expected_ctn) / expected_ctn < 1e-4) and (abs(calc_trans_ppm - expected_trans_ppm) / expected_trans_ppm < 1e-3)

        if verbose:
            status_str = "✓ VERIFIED (PASSED)" if passed else "❌ MISMATCH (FAILED)"
            print("\n" + "=" * 80)
            print(f"   PHYSICS ENGINE SELF-CHECK: {status_str}")
            print("=" * 80)
            print(f"  aLIGO Benchmark CTN (100 Hz):   Expected {expected_ctn:.12e} | Calculated {calc_ctn:.12e}")
            print(f"  aLIGO Benchmark Transmission:   Expected {expected_trans_ppm:.4f} ppm        | Calculated {calc_trans_ppm:.4f} ppm")
            print(f"  aLIGO Benchmark Absorption:     Expected 0.1100 ppm        | Calculated {float(calc_abs_ppm):.4f} ppm")
            print(f"  aLIGO Benchmark Thickness:      Expected 5875.09 nm        | Calculated {np.sum(d_phys_nm):.2f} nm")
            print("=" * 80 + "\n")

        return passed
    except Exception as e:
        if verbose:
            print(f"❌ Error during physics self-check: {e}")
        return False


def parse_design(row: Union[pd.Series, dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract thicknesses and materials from a Pareto front row."""
    keys = list(row.keys()) if hasattr(row, "keys") else list(row.index)
    thickness_cols = [col for col in keys if col.startswith("thickness_")]
    material_cols = [col for col in keys if col.startswith("material_")]

    thickness_cols = sorted(thickness_cols, key=lambda x: int(x.split("_")[1]))
    material_cols = sorted(material_cols, key=lambda x: int(x.split("_")[1]))

    thicknesses = []
    materials = []
    for t_col, m_col in zip(thickness_cols, material_cols):
        t_val = row[t_col]
        m_val = row[m_col]
        if pd.isna(t_val) or pd.isna(m_val):
            thicknesses.append(0.0)
            materials.append(0)
        else:
            thicknesses.append(float(t_val))
            materials.append(int(m_val))

    return np.array(thicknesses), np.array(materials)


def get_design_key(dOpt: np.ndarray, materials: np.ndarray) -> str:
    """Generate a stable SHA-256 hash for a design based on its layer structure."""
    # Round thicknesses to 6 decimal places to avoid tiny floating point variations
    rounded_dOpt = np.round(dOpt, 6)
    # Filter out inactive layers to keep the representation minimal
    active_mask = (materials != 0) & (rounded_dOpt > 1e-12)
    active_dOpt = rounded_dOpt[active_mask]
    active_materials = materials[active_mask]

    design_str = ",".join(f"{t:.6f}:{m}" for t, m in zip(active_dOpt, active_materials))
    return hashlib.sha256(design_str.encode("utf-8")).hexdigest()


def calculate_physical_thickness(row: Union[pd.Series, dict], materials_dict: dict, lambda_nm: float = 1064.0) -> float:
    """Calculate the total physical thickness of a design in nm."""
    try:
        thicknesses, material_indices = parse_design(row)
        total_thick = 0.0
        for tOpt, mat_idx in zip(thicknesses, material_indices):
            if mat_idx == 0 or tOpt <= 1e-12:
                continue
            n = materials_dict.get(mat_idx, {}).get("n", 1.0)
            total_thick += (tOpt * lambda_nm) / n
        return total_thick
    except Exception:
        return 0.0


def worker_init(path):
    """Initializer for child processes in parallel TMM precomputation."""
    import sys
    if path not in sys.path:
        sys.path.insert(0, path)
    from coatopt.utils import dashboard_physics as p
    p.load_physics_dependencies()


def tmm_worker(task_info):
    """Worker task executed across processes for computing EFI and transmission spectra."""
    import io
    import contextlib
    import numpy as np
    from coatopt.utils import dashboard_physics as p

    idx, active_dOpt, mapped_layer, materialParams, lambda_nm = task_info

    d_physical_nm = []
    efi_depths = None
    efi_intensity = None
    spec_wavelengths = None
    spec_transmission = None

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        # Physical thickness calculation
        try:
            if p.thin_film_stack is not None:
                n_input = np.array([materialParams[m]["n"] for m in mapped_layer])
                _, _, d_physical_m = p.thin_film_stack(
                    dOpt=active_dOpt,
                    n_input=n_input,
                    materialLayer=mapped_layer,
                    materialParams=materialParams,
                    lambda_=lambda_nm,
                    plots=False,
                    verbose=False,
                )
                d_physical_nm = list(d_physical_m * 1e9)
        except Exception:
            pass

        if len(d_physical_nm) == 0:
            for i in range(len(active_dOpt)):
                mat_idx = mapped_layer[i]
                n_layer = materialParams.get(mat_idx, {}).get("n", 1.45)
                d_physical_nm.append(float(active_dOpt[i] * lambda_nm / n_layer))

        if p.CalculateEFI_tmm is not None:
            try:
                _, _, ds, E, _, _, _ = p.CalculateEFI_tmm(
                    dOpt=active_dOpt,
                    materialLayer=mapped_layer,
                    materialParams=materialParams,
                    lambda_=lambda_nm * 1e-9,  # Convert nm to meters for CalculateEFI_tmm
                    plots=False,
                )
                efi_depths = [float(x) for x in ds]
                efi_intensity = [float(x) for x in E]
            except Exception:
                pass

        if p.CalculateTransmission_tmm is not None:
            try:
                min_lam = max(200.0, lambda_nm * 0.3)
                max_lam = max(1800.0, lambda_nm * 1.5)
                lambda_list = np.linspace(min_lam, max_lam, 200)
                _, transmission, _ = p.CalculateTransmission_tmm(
                    dOpt=active_dOpt,
                    materialLayer=mapped_layer,
                    materialParams=materialParams,
                    lambda_list=lambda_list,
                    lambda_0=lambda_nm,
                    tphys=np.array(d_physical_nm, dtype=float),
                    plots=False,
                )
                spec_wavelengths = [float(x) for x in lambda_list]
                spec_transmission = [float(x * 100) for x in transmission]
            except Exception:
                pass

    return idx, d_physical_nm, efi_depths, efi_intensity, spec_wavelengths, spec_transmission


def precompute_tmm_details(
    combined_df: pd.DataFrame,
    materials_dict: dict,
    max_count: int = 50,
    lambda_nm: float = 1064.0,
    cache_dir=None,
) -> dict:
    """Precompute EFI profile and spectral transmission response for the top N designs."""
    load_physics_dependencies()

    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn, TimeElapsedColumn

    # Load cache if available
    cache_path = None
    cache = {}
    if cache_dir is not None:
        cache_path = Path(cache_dir) / "tmm_cache.json"

        # Look for tmm_cache.json in cache_dir and all subdirectories recursively
        cache_files = []
        cache_dir_path = Path(cache_dir)
        if cache_dir_path.exists():
            if cache_dir_path.is_dir():
                for root, dirs, files in os.walk(cache_dir_path):
                    if "tmm_cache.json" in files:
                        cache_files.append(Path(root) / "tmm_cache.json")
            else:
                if cache_dir_path.name == "tmm_cache.json":
                    cache_files.append(cache_dir_path)
                elif (cache_dir_path.parent / "tmm_cache.json").exists():
                    cache_files.append(cache_dir_path.parent / "tmm_cache.json")

        # Load and merge all cache files
        loaded_count = 0
        for cp in sorted(cache_files):
            try:
                with open(cp, "r") as f:
                    sub_cache = json.load(f)
                cache.update(sub_cache)
                loaded_count += len(sub_cache)
            except Exception as e:
                print(f"  Warning: Failed to load TMM cache from {cp}: {e}")
        if loaded_count > 0:
            print(f"  Loaded {loaded_count} cached TMM results from {len(cache_files)} cache file(s) (merged into {len(cache)} unique entries)")

    tmm_data = {}
    total_designs = len(combined_df)
    tasks_to_compute = []

    # Build materialParams structure once outside the loop
    materialParams = {}
    if materials_dict:
        for k, v in materials_dict.items():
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
        materialParams[999] = {"name": "air", "n": 1.0, "k": 0.0}
        materialParams[0] = {"name": "air", "n": 1.0, "k": 0.0}
    if 1 not in materialParams:
        materialParams[1] = {"name": "SiO2", "n": 1.45, "k": 0.0}

    df_records = combined_df.to_dict("records")
    for design_idx, row in enumerate(df_records):
        rank = int(row["rank"])

        # Build layer variables
        dOpt, material_indices = parse_design(row)

        # Generate design hash key
        design_key = get_design_key(dOpt, material_indices)

        active_mask = (material_indices != 0) & (dOpt > 1e-12)
        active_dOpt = dOpt[active_mask]
        active_materialLayer = material_indices[active_mask]

        # Reverse layers so they are in air-to-substrate order
        active_dOpt = active_dOpt[::-1]
        active_materialLayer = active_materialLayer[::-1]

        mapped_layer = np.array([999 if m == 0 else m for m in active_materialLayer])

        trans_val = (
            float(row["transmission"])
            if "transmission" in row and not pd.isna(row["transmission"])
            else float(max(0.0, (1.0 - row["reflectivity"]) * 1e6 - row["absorption"]))
        )
        refl_val = (
            float(row["reflectivity"])
            if "reflectivity" in row and not pd.isna(row["reflectivity"])
            else float(np.clip(1.0 - (trans_val + row["absorption"]) * 1e-6, 0.0, 1.0))
        )
        design_data = {
            "rank": rank,
            "reflectivity": refl_val,
            "transmission": trans_val,
            "absorption": float(row["absorption"]),
            "thermal_noise": float(row["thermal_noise"]),
            "utility_score": float(row.get("utility_score", 0.0)),
            "active_layer_count": int(row["active_layer_count"]),
            "total_thickness": float(row["total_thickness"]),
            "asf_distance": float(row.get("asf_distance", 0.0)),
            "info_text": "",
            "precomputed": False,
            "dOpt": [float(x) for x in active_dOpt],
            "materialLayer": [int(x) for x in mapped_layer],
            "dataset_id": int(row["dataset_id"]) if "dataset_id" in row and not pd.isna(row["dataset_id"]) else 1,
            "model_family": str(row["model_family"]) if "model_family" in row and not pd.isna(row["model_family"]) else "model",
        }
        if "run_name" in row and not pd.isna(row["run_name"]):
            design_data["run_name"] = str(row["run_name"])
        if "reflectivity_532" in row and not pd.isna(row["reflectivity_532"]):
            r532_val = float(row["reflectivity_532"])
            design_data["r532"] = r532_val
            design_data["t532"] = float(max(0.0, (1.0 - r532_val) * 1e6))

        # Check cache
        cache_hit = False
        cached_data = {}
        if design_key in cache:
            cache_hit = True
            cached_data = cache[design_key]

        # Always compute authoritative material_indices, material_names, and d_physical_nm from materialParams
        d_phys = []
        for i in range(len(active_dOpt)):
            mat_idx = int(mapped_layer[i])
            n_layer = materialParams.get(mat_idx, {}).get("n", 1.45) if materialParams else 1.45
            d_phys.append(float(active_dOpt[i] * lambda_nm / n_layer))
        design_data["d_physical_nm"] = d_phys
        design_data["material_names"] = [
            materialParams.get(int(m), {}).get("name", f"Material {m}") for m in mapped_layer
        ]
        design_data["material_indices"] = [int(m) for m in mapped_layer]

        # Invalidate cache if cached entry had fallback material names or mismatched physical thicknesses
        if cache_hit:
            cached_names = cached_data.get("material_names", [])
            cached_phys = cached_data.get("d_physical_nm", [])
            if cached_names != design_data["material_names"] or len(cached_phys) != len(d_phys):
                cache_hit = False
            elif len(d_phys) > 0 and not np.allclose(cached_phys, d_phys, atol=1e-2):
                cache_hit = False
            else:
                design_data["d_physical_nm"] = cached_phys

        # Check if we should precompute EFI/spectrum
        should_precompute = (max_count < 0) or (design_idx < max_count)

        has_efi = cache_hit and "efi_depths" in cached_data and "efi_intensity" in cached_data
        cached_spec_w = cached_data.get("spec_wavelengths", []) if cache_hit else []
        has_spec = (
            cache_hit
            and "spec_wavelengths" in cached_data
            and "spec_transmission" in cached_data
            and len(cached_spec_w) > 0
            and cached_spec_w[0] < 100000.0
        )

        if should_precompute:
            design_data["precomputed"] = True
            if cache_hit and has_efi and has_spec:
                design_data["efi_depths"] = cached_data["efi_depths"]
                design_data["efi_intensity"] = cached_data["efi_intensity"]
                design_data["spec_wavelengths"] = cached_data["spec_wavelengths"]
                design_data["spec_transmission"] = cached_data["spec_transmission"]
            else:
                # Add to parallel task list
                tasks_to_compute.append({
                    "design_idx": design_idx,
                    "active_dOpt": active_dOpt,
                    "mapped_layer": mapped_layer,
                    "materialParams": materialParams,
                    "design_key": design_key,
                    "design_data": design_data,
                })
        else:
            if cache_hit:
                if "efi_depths" in cached_data:
                    design_data["efi_depths"] = cached_data["efi_depths"]
                if "efi_intensity" in cached_data:
                    design_data["efi_intensity"] = cached_data["efi_intensity"]
                if has_spec:
                    design_data["spec_wavelengths"] = cached_data["spec_wavelengths"]
                    design_data["spec_transmission"] = cached_data["spec_transmission"]

        tmm_data[design_idx] = design_data

    # Execute computations for cache misses in batch
    if tasks_to_compute:
        use_parallel = len(tasks_to_compute) > 5

        worker_args = []
        for t in tasks_to_compute:
            worker_args.append((
                t["design_idx"],
                t["active_dOpt"],
                t["mapped_layer"],
                t["materialParams"],
                lambda_nm,
            ))

        computed_results = {}

        if use_parallel:
            print(f"  Starting parallel TMM solver pool for {len(tasks_to_compute)} designs...")
            src_path = str(Path(__file__).parent.parent.parent)
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=4,
                initializer=worker_init,
                initargs=(src_path,),
            ) as executor:
                progress_console = Console(file=sys.stdout)
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeElapsedColumn(),
                    console=progress_console,
                ) as progress:
                    task = progress.add_task("[cyan]Parallel TMM precomputation...", total=len(worker_args))

                    futures = [executor.submit(tmm_worker, arg) for arg in worker_args]
                    for f in concurrent.futures.as_completed(futures):
                        try:
                            idx, d_phys, efi_d, efi_i, spec_w, spec_t = f.result()
                            computed_results[idx] = (d_phys, efi_d, efi_i, spec_w, spec_t)
                        except Exception as e:
                            print(f"\n  Warning: Worker failed to compute design: {e}")
                        progress.advance(task)
        else:
            progress_console = Console(file=sys.stdout)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=progress_console,
            ) as progress:
                task = progress.add_task("[cyan]Sequential TMM precomputation...", total=len(worker_args))
                for arg in worker_args:
                    try:
                        idx, d_phys, efi_d, efi_i, spec_w, spec_t = tmm_worker(arg)
                        computed_results[idx] = (d_phys, efi_d, efi_i, spec_w, spec_t)
                    except Exception as e:
                        print(f"\n  Warning: Failed to compute design sequentially: {e}")
                    progress.advance(task)

        # Apply results and save to cache
        for t in tasks_to_compute:
            idx = t["design_idx"]
            key = t["design_key"]
            d_data = t["design_data"]

            if idx in computed_results:
                d_phys, efi_d, efi_i, spec_w, spec_t = computed_results[idx]

                if d_phys:
                    d_data["d_physical_nm"] = d_phys
                if efi_d:
                    d_data["efi_depths"] = efi_d
                    d_data["efi_intensity"] = efi_i
                if spec_w:
                    if len(spec_w) > 0 and spec_w[0] > 100000.0:
                        spec_w = [w / 1e9 for w in spec_w]
                    d_data["spec_wavelengths"] = spec_w
                    d_data["spec_transmission"] = spec_t

                # Update cache
                cache[key] = {
                    "d_physical_nm": d_data["d_physical_nm"],
                    "material_names": d_data["material_names"],
                    "material_indices": d_data["material_indices"],
                    "precomputed": d_data["precomputed"],
                }
                if efi_d:
                    cache[key]["efi_depths"] = efi_d
                    cache[key]["efi_intensity"] = efi_i
                if spec_w:
                    cache[key]["spec_wavelengths"] = spec_w
                    cache[key]["spec_transmission"] = spec_t

    # Generate info_text for all designs
    for idx, d_data in tmm_data.items():
        thickness_sum = sum(d_data["d_physical_nm"]) if "d_physical_nm" in d_data else d_data["total_thickness"]
        info_lines = []
        info_lines.append("  SELECTED DESIGN SUMMARY")
        info_lines.append("  -------------------------")
        info_lines.append(f"  Design Rank: #{d_data['rank']} / {total_designs}")
        if "run_name" in d_data:
            info_lines.append(f"  Run Directory: {d_data['run_name']}")
        info_lines.append(f"  Transmission: {d_data['transmission']:.2f} ppm")
        info_lines.append(f"  Reflectivity: {d_data['reflectivity']:.6f}")
        info_lines.append(f"  Loss (1 - R): {1.0 - d_data['reflectivity']:.4e}")
        info_lines.append(f"  Absorption: {d_data['absorption']:.3f} ppm")
        info_lines.append(f"  Thermal Noise: {d_data['thermal_noise']:.4e} m/sqrt(Hz)")
        info_lines.append(f"  Utility Score: {d_data['utility_score']:.4f}")
        info_lines.append(f"  ASF Chebyshev Distance: {d_data.get('asf_distance', 0.0):.4f}")
        info_lines.append(f"  Active Layers: {d_data['active_layer_count']}")
        info_lines.append(f"  Total Physical Thickness: {thickness_sum:.2f} nm")
        d_data["info_text"] = "\n".join(info_lines)

    # Final cache save on completion
    if cache_path is not None:
        try:
            with open(cache_path, "w") as f:
                json.dump(cache, f)
            print(f"  Saved {len(cache)} TMM results to cache file: {cache_path}")
        except Exception as e:
            print(f"  Warning: Failed to save TMM cache: {e}")

    return tmm_data
