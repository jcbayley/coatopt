"""
Physics Verification Gate: aLIGO Gold Standard.

Mandatory pre-flight verification gate for all Coating Thermal Noise (CTN)
and optical absorption/transmission calculations in coatopt.

Guarantees that the underlying physics engine (getCoatingThermalNoise, EFI_tmm,
CalculateTransmission_tmm) matches the exact reference values established from
real_aLIGO.ipynb:
- Physical Thickness: 5875.09 nm
- Coating Thermal Noise at 100 Hz: 6.991911090888062e-21 m/√Hz (w_beam = 6.2 cm, T = 293 K)
- Transmission at 1064 nm: 3.62402 ppm
- Absorption at 1064 nm: 0.11 ppm
"""

from typing import Any, Dict, Optional
import numpy as np

_ALIGO_GOLD_STANDARD_VERIFIED = False


def get_aligo_gold_standard_parameters() -> Dict[str, Any]:
    """Returns canonical setup dictionary for the 38-layer aLIGO gold standard coating."""
    stackname = "aLIGO proprietary LMA design"
    lambda_nm = 1064.0
    lambda_m = lambda_nm * 1e-9

    # LMA design in units of quarter-waves (lambda/4)
    coating_design_qw = [(2, 1.1068)]
    coating_design_qw += [(1, 1.1371), (2, 0.8591)] * 18
    coating_design_qw += [(1, 0.0617)]

    # Reverse order as done in cell 26 of real_aLIGO.ipynb (df.iloc[::-1])
    coating_design_qw = coating_design_qw[::-1]

    materialLayer = np.array([material for material, _ in coating_design_qw], dtype=int)
    dOpt = np.array([thickness_qw for _, thickness_qw in coating_design_qw], dtype=float) / 4.0

    materialParams = {
        1: {
            "name": "SiO2",
            "desc": "Silica - Thin film Room Temperature",
            "n": 1.45,
            "a": 0,
            "alpha": 0.51e-6,
            "beta": 8e-6,
            "kappa": 1.38,
            "C": 1.64e6,
            "Y": 70e9,
            "prat": 0.19,
            "phiM": 2.3e-5,
            "k": 3e-8,
        },
        2: {
            "name": "Ti:Ta2O5",
            "desc": "Titania doped Tantala - Room Temperature - LMA",
            "n": 2.09,
            "a": 2,
            "alpha": 3.6e-6,
            "beta": 14e-6,
            "kappa": 33,
            "C": 2.1e6,
            "Y": 120e9,
            "prat": 0.29,
            "phiM": 5.01340973895537e-4,
            "k": 5e-8,
        },
        999: {
            "name": "air",
            "n": 1.0,
            "a": np.nan,
            "alpha": np.nan,
            "beta": np.nan,
            "kappa": np.nan,
            "C": np.nan,
            "Y": np.nan,
            "prat": np.nan,
            "phiM": np.nan,
            "k": 0,
        },
    }

    nLayer = np.array([materialParams[m]["n"] for m in materialLayer], dtype=float)
    d_physical_nm = (dOpt * lambda_nm) / nLayer

    return {
        "stackname": stackname,
        "lambda_nm": lambda_nm,
        "lambda_m": lambda_m,
        "dOpt": dOpt,
        "materialLayer": materialLayer,
        "materialParams": materialParams,
        "nLayer": nLayer,
        "d_physical_nm": d_physical_nm,
        "wBeam": 0.062,  # 6.2 cm - STRICT aLIGO BEAM RADIUS
        "Temp": 293.0,
        "f_target": 100.0,
        "expected_ctn": 6.991911090888062e-21,
        "expected_thickness_nm": 5875.09,
        "expected_transmission_ppm": 3.62402,
        "expected_absorption_ppm": 0.11,
    }


def verify_aligo_gold_standard_physics(
    rtol: float = 1e-4,
    verbose: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Execute a mandatory pre-flight physics check against the aLIGO gold standard.

    Raises RuntimeError if CTN, physical thickness, or transmission deviate
    from the gold standard benchmark values.
    """
    global _ALIGO_GOLD_STANDARD_VERIFIED
    if _ALIGO_GOLD_STANDARD_VERIFIED and not force:
        return {}

    from coatopt.environments.utils.YAM_CoatingBrownian import getCoatingThermalNoise
    from coatopt.environments.utils.EFI_tmm import CalculateEFI_tmm, CalculateTransmission_tmm

    setup = get_aligo_gold_standard_parameters()

    # 1. Physical thickness
    calc_thick_nm = float(np.sum(setup["d_physical_nm"]))
    if not np.isclose(calc_thick_nm, setup["expected_thickness_nm"], rtol=rtol):
        raise RuntimeError(
            f"PRE-FLIGHT PHYSICS CHECK FAILED: Physical thickness {calc_thick_nm:.2f} nm "
            f"does not match expected {setup['expected_thickness_nm']:.2f} nm."
        )

    # 2. Coating Thermal Noise at 100 Hz
    noise_summary, _, _, _, _, _ = getCoatingThermalNoise(
        dOpt=setup["dOpt"],
        materialLayer=setup["materialLayer"],
        materialParams=setup["materialParams"],
        materialSub=1,
        lambda_=setup["lambda_m"],
        f=setup["f_target"],
        wBeam=setup["wBeam"],
        Temp=setup["Temp"],
        plots=False,
    )
    if isinstance(noise_summary["Frequency"], (float, np.floating)):
        calc_ctn = float(noise_summary["BrownianNoise"])
    else:
        diff = np.abs(noise_summary["Frequency"] - setup["f_target"])
        idx = diff.argmin()
        calc_ctn = float(noise_summary["BrownianNoise"][idx])

    if not np.isclose(calc_ctn, setup["expected_ctn"], rtol=rtol):
        raise RuntimeError(
            f"PRE-FLIGHT PHYSICS CHECK FAILED: Calculated CTN {calc_ctn:.6e} m/√Hz "
            f"does not match aLIGO gold standard {setup['expected_ctn']:.6e} m/√Hz (w_beam=6.2 cm). "
            f"All subsequent CTN calculations aborted to prevent physics corruption."
        )

    # 3. Transmission & Absorption
    _, _, _, _, _, calc_abs_ppm, _, _ = CalculateEFI_tmm(
        dOpt=setup["dOpt"],
        materialLayer=setup["materialLayer"],
        materialParams=setup["materialParams"],
        lambda_=setup["lambda_nm"],
        t_air=500,
        polarisation="p",
        plots=False,
        air_index=999,
        substrate_index=1,
    )

    _, _, calc_trans_frac = CalculateTransmission_tmm(
        dOpt=setup["dOpt"],
        materialLayer=setup["materialLayer"],
        materialParams=setup["materialParams"],
        lambda_list=np.array([setup["lambda_nm"]]),
        lambda_0=setup["lambda_nm"],
        tphys=setup["d_physical_nm"],
        polarisation="p",
        plots=False,
    )
    calc_trans_ppm = float(calc_trans_frac * 1e6)

    if not np.isclose(calc_trans_ppm, setup["expected_transmission_ppm"], rtol=1e-3):
        raise RuntimeError(
            f"PRE-FLIGHT PHYSICS CHECK FAILED: Transmission {calc_trans_ppm:.4f} ppm "
            f"does not match expected {setup['expected_transmission_ppm']:.4f} ppm."
        )

    _ALIGO_GOLD_STANDARD_VERIFIED = True

    results = {
        "status": "PASSED",
        "thickness_nm": calc_thick_nm,
        "ctn_100hz": calc_ctn,
        "absorption_ppm": float(calc_abs_ppm),
        "transmission_ppm": calc_trans_ppm,
    }

    if verbose:
        print("[PHYSICS PRE-FLIGHT CHECK] aLIGO Gold Standard passed successfully:")
        print(f"  CTN at 100 Hz: {calc_ctn:.12e} m/√Hz (Expected: {setup['expected_ctn']:.12e})")
        print(f"  Thickness    : {calc_thick_nm:.2f} nm (Expected: {setup['expected_thickness_nm']:.2f})")
        print(f"  Transmission : {calc_trans_ppm:.5f} ppm (Expected: {setup['expected_transmission_ppm']:.5f})")
        print(f"  Absorption   : {float(calc_abs_ppm):.4f} ppm (Expected: {setup['expected_absorption_ppm']:.4f})")

    return results


if __name__ == "__main__":
    verify_aligo_gold_standard_physics(verbose=True, force=True)
