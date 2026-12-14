import numpy as np
import pytest
from coatopt.utils.metrics import (
    compute_target_yield,
    compute_objective_breakdown,
    compute_asf_scores,
    compute_roi_hypervolume,
    evaluate_dataset_proximity_metrics,
)


def create_sample_designs():
    # 3 sample designs
    # Design 1: Transmission 5 ppm, Abs 0.2 ppm, TN 3.5e-21 (meets all targets: T <= 10, Abs <= 0.3, TN <= 4.0e-21)
    # Design 2: Transmission 12 ppm, Abs 0.25 ppm, TN 3.8e-21 (T fails at alpha=0, but meets at alpha=0.25)
    # Design 3: Transmission 25 ppm, Abs 0.5 ppm, TN 5.0e-21 (fails all)
    designs = [
        {
            "transmission": 5.0,
            "reflectivity": 1.0 - 5.0e-6,
            "absorption": 0.20,
            "thermal_noise": 3.5e-21,
            "total_thickness": 4500.0,
        },
        {
            "transmission": 12.0,
            "reflectivity": 1.0 - 12.0e-6,
            "absorption": 0.25,
            "thermal_noise": 3.8e-21,
            "total_thickness": 5000.0,
        },
        {
            "transmission": 25.0,
            "reflectivity": 1.0 - 25.0e-6,
            "absorption": 0.50,
            "thermal_noise": 5.0e-21,
            "total_thickness": 5500.0,
        },
    ]
    return designs


def test_compute_target_yield_transmission():
    designs = create_sample_designs()
    targets = {
        "reflectivity": 0.999990,
        "transmission": 10.0,
        "absorption": 0.30,
        "thermal_noise": 4.0e-21,
    }
    res = compute_target_yield(
        designs,
        targets=targets,
        primary_metric="transmission",
    )
    # At alpha = 0: only Design 1 passes (1/3 = 33.33%)
    assert res["count_zero"] == 1
    assert pytest.approx(res["yield_zero"], 0.1) == 33.33

    # At alpha = 0.25 (tolerance 25%):
    # T thresh: 10 * 1.25 = 12.5 -> Design 1 (5) and Design 2 (12) pass
    # Abs thresh: 0.3 * 1.25 = 0.375 -> Design 1 (0.2) and Design 2 (0.25) pass
    # TN thresh: 4.0e-21 * 1.25 = 5.0e-21 -> Design 1 (3.5e-21) and Design 2 (3.8e-21) pass
    # Count should be 2 (66.67%)
    curve = {point["tolerance"]: point["count"] for point in res["yield_curve"]}
    assert curve[0.25] == 2


def test_compute_target_yield_reflectivity():
    designs = create_sample_designs()
    targets = {
        "reflectivity": 0.999990,  # 1-R = 10 ppm
        "absorption": 0.30,
        "thermal_noise": 4.0e-21,
    }
    res = compute_target_yield(
        designs,
        targets=targets,
        primary_metric="reflectivity",
    )
    assert res["count_zero"] == 1


def test_compute_objective_breakdown_transmission():
    designs = create_sample_designs()
    targets = {
        "reflectivity": 0.999990,
        "transmission": 10.0,
        "absorption": 0.30,
        "thermal_noise": 4.0e-21,
    }
    breakdown = compute_objective_breakdown(
        designs,
        targets=targets,
        primary_metric="transmission",
    )
    assert len(breakdown) == 3
    t_obj = breakdown[0]
    assert t_obj["objective"] == "transmission"
    assert t_obj["pass_count"] == 1
    assert pytest.approx(t_obj["pass_pct"], 0.1) == 33.33


def test_compute_asf_scores_transmission():
    designs = create_sample_designs()
    targets = {
        "reflectivity": 0.999990,
        "transmission": 10.0,
        "absorption": 0.30,
        "thermal_noise": 4.0e-21,
    }
    scores = compute_asf_scores(
        designs,
        targets=targets,
        primary_metric="transmission",
    )
    # Design 1 exceeds all targets so its score is negative
    assert scores[0] < 0
    assert np.argmin(scores) == 0


def test_compute_roi_hypervolume_transmission():
    designs = create_sample_designs()
    targets = {
        "reflectivity": 0.999990,
        "transmission": 10.0,
        "absorption": 0.30,
        "thermal_noise": 4.0e-21,
    }
    res = compute_roi_hypervolume(
        designs,
        targets=targets,
        roi_factor=1.5,
        primary_metric="transmission",
    )
    # Target trans 10 * 1.5 = 15 ppm, Abs 0.3 * 1.5 = 0.45, TN 4.0e-21 * 1.5 = 6.0e-21
    # Designs 1 and 2 pass
    assert res["roi_points_count"] == 2
    assert pytest.approx(res["roi_fraction"], 0.01) == 2 / 3


def test_evaluate_dataset_proximity_metrics_transmission():
    designs = create_sample_designs()
    targets = {
        "reflectivity": 0.999990,
        "transmission": 10.0,
        "absorption": 0.30,
        "thermal_noise": 4.0e-21,
        "primary_metric": "transmission",
    }
    metrics = evaluate_dataset_proximity_metrics(
        designs,
        targets=targets,
    )
    assert metrics["yield"]["yield_zero"] > 0
    assert metrics["roi_hypervolume"]["roi_points_count"] == 2
    assert metrics["asf"]["best_index"] == 0
    assert metrics["asf"]["exceeds_all_targets"] is True


def test_recompute_pareto_dominance_and_epsilon_merge(tmp_path):
    import pandas as pd
    from coatopt.utils.plot_interactive_3d_metrics import (
        load_front_with_optional_epsilon,
        recompute_pareto_dominance,
    )

    # Strict pareto_front.csv: 2 non-dominated designs
    pf = pd.DataFrame(
        {
            "thickness_0": [100.0, 110.0],
            "material_0": [0, 0],
            "reflectivity": [0.999995, 0.999990],
            "absorption": [0.20, 0.10],
            "thermal_noise": [5.0e-21, 6.0e-21],
        }
    )
    pf.to_csv(tmp_path / "pareto_front.csv", index=False)

    # epsilon_pareto_front.csv: 1 dominated design + 1 actually non-dominated design
    epf = pd.DataFrame(
        {
            "thickness_0": [105.0, 120.0],
            "material_0": [0, 0],
            "reflectivity": [0.999985, 0.999996],
            "absorption": [0.25, 0.30],
            "thermal_noise": [7.0e-21, 4.5e-21],
            "is_on_pareto": [True, False],  # intentionally stale labels
            "pareto_tier": ["on_pareto", "near_pareto"],
        }
    )
    epf.to_csv(tmp_path / "epsilon_pareto_front.csv", index=False)

    _, val_only = load_front_with_optional_epsilon(tmp_path, include_non_pareto=False)
    assert len(val_only) == 2

    _, val_merged = load_front_with_optional_epsilon(tmp_path, include_non_pareto=True)
    assert len(val_merged) == 4

    classified = recompute_pareto_dominance(val_merged, primary_metric="reflectivity")
    # Row 2 (0.999985, 0.25, 7e-21) is strictly dominated by row 0; row 3 (0.999996, 0.30, 4.5e-21) is non-dominated
    assert list(classified["is_on_pareto"]) == [True, True, False, True]
    assert list(classified["pareto_tier"]) == ["on_pareto", "on_pareto", "near_pareto", "on_pareto"]


def test_dashboard_html_pareto_tier_and_strict_metrics(tmp_path, monkeypatch):
    import json
    import re
    import sys
    import pandas as pd
    from coatopt.utils.plot_interactive_3d_metrics import main as plot_main

    run_dir = tmp_path / "run_dir"
    run_dir.mkdir()

    # 2 ON-Pareto designs in pareto_front.csv
    pf = pd.DataFrame(
        {
            "thickness_0": [100.0, 110.0],
            "material_0": [0, 0],
            "thickness_1": [120.0, 130.0],
            "material_1": [1, 1],
            "reflectivity": [0.999995, 0.999990],
            "absorption": [0.20, 0.10],
            "thermal_noise": [5.0e-21, 6.0e-21],
        }
    )
    pf.to_csv(run_dir / "pareto_front.csv", index=False)

    # 1 dominated Near-Pareto design in epsilon_pareto_front.csv
    epf = pd.DataFrame(
        {
            "thickness_0": [105.0],
            "material_0": [0],
            "thickness_1": [125.0],
            "material_1": [1],
            "reflectivity": [0.999980],
            "absorption": [0.50],
            "thermal_noise": [8.0e-21],
            "is_on_pareto": [False],
            "pareto_tier": ["near_pareto"],
        }
    )
    epf.to_csv(run_dir / "epsilon_pareto_front.csv", index=False)

    out_with_np = tmp_path / "with_np.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plot_interactive_3d_metrics.py",
            str(run_dir),
            "--output",
            str(out_with_np),
            "--color-mode",
            "pareto_tier",
            "--no-open",
        ],
    )
    plot_main()
    html_with_np = out_with_np.read_text(encoding="utf-8")
    assert 'value="pareto_tier"' in html_with_np
    assert 'id="check-display-non-pareto"' in html_with_np
    assert "syncNonParetoControlsState" in html_with_np

    m = re.search(r"var proximityMetrics = (\{.*?\});", html_with_np, flags=re.DOTALL)
    assert m is not None
    pm = json.loads(m.group(1))
    assert pm["has_non_pareto"] is True
    assert pm["non_pareto_count"] == 1
    # Summary metrics must be computed strictly on ON-Pareto designs only (2, not 3)
    assert pm["yield"]["total_designs"] == 2

    # With --exclude-non-pareto: only the 2 strict ON-Pareto designs are loaded
    out_strict = tmp_path / "strict_only.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plot_interactive_3d_metrics.py",
            str(run_dir),
            "--output",
            str(out_strict),
            "--exclude-non-pareto",
            "--no-open",
        ],
    )
    plot_main()
    html_strict = out_strict.read_text(encoding="utf-8")
    m2 = re.search(r"var proximityMetrics = (\{.*?\});", html_strict, flags=re.DOTALL)
    assert m2 is not None
    pm2 = json.loads(m2.group(1))
    assert pm2["has_non_pareto"] is False
    assert pm2["non_pareto_count"] == 0
    assert pm2["yield"]["total_designs"] == 2


def test_dashboard_selected_design_presentation_regression(tmp_path, monkeypatch):
    """Presentation-level regression test executing the generated JS formatter in Node."""
    import json
    import shutil
    import subprocess
    import sys
    import pandas as pd
    from coatopt.utils.plot_interactive_3d_metrics import main as plot_main

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for presentation regression test"

    run_dir = tmp_path / "run_3obj"
    run_dir.mkdir()
    pf = pd.DataFrame(
        {
            "thickness_0": [100.0, 110.0],
            "material_0": [1, 1],
            "thickness_1": [120.0, 130.0],
            "material_1": [2, 2],
            "reflectivity": [0.9999935645, 0.999985],
            "absorption": [0.121, 0.45],
            "thermal_noise": [6.463e-21, 7.5e-21],
        }
    )
    pf.to_csv(run_dir / "pareto_front.csv", index=False)

    out_html = tmp_path / "dash_3obj.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plot_interactive_3d_metrics.py",
            str(run_dir),
            "--output",
            str(out_html),
            "--target-tn",
            "7.0e-21",
            "--target-abs",
            "0.30",
            "--no-open",
        ],
    )
    plot_main()
    html = out_html.read_text(encoding="utf-8")

    # Run Node harness against the actual generated JS functions from the HTML
    js_harness = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
const sStart = html.indexOf('<script>') + 8;
const sEnd = html.lastIndexOf('</script>');
const script = html.slice(sStart, sEnd);

function extractFn(name) {
  const idx = script.indexOf('function ' + name + '(');
  if (idx === -1) throw new Error('Missing function ' + name);
  let depth = 0, started = false, end = idx;
  for (let i = idx; i < script.length; i++) {
    if (script[i] === '{') { depth++; started = true; }
    else if (script[i] === '}') {
      depth--;
      if (started && depth === 0) { end = i + 1; break; }
    }
  }
  return script.slice(idx, end);
}

const cfgMatch = script.match(/var OBJECTIVE_DISPLAY_CONFIG = \{[\s\S]*?\n\s*\};/);
if (!cfgMatch) throw new Error('Missing OBJECTIVE_DISPLAY_CONFIG');

const els = {
  'input-target-refl': { value: '0.999990' },
  'input-target-abs': { value: '0.30' },
  'input-target-tn': { value: '7.0000e-21' },
  'input-target-trans': { value: '10.00' },
  'sd-matrix-tbody': { innerHTML: '' },
  'sd-targets-pill': { innerText: '', className: '' },
  'sd-pop-scope-label': { innerText: '', style: { display: '' } },
  'sd-rank-title': { innerText: '', style: {} },
  'sd-comp-badge': { innerText: '', style: {} },
  'sd-empty-state': { style: {} },
  'sd-row-upper': { style: {} },
  'sd-row-lower': { style: {} },
  'sd-raw-run-summary': { innerText: '' },
  'btn-sd-run-info': { setAttribute: () => {} },
};

global.document = { getElementById: (id) => els[id] || null };
global.primaryMetric = 'reflectivity';
global.sdProxScaleMode = 'margin';
global.hasObj4 = false;
global.targetR532 = 0.95;
global.designsList = [
  { reflectivity: 0.9999935645, absorption: 0.121, thermal_noise: 6.463e-21, is_on_pareto: true, rank: 1, run_name: 'my_long_run_dir' },
  { reflectivity: 0.999985, absorption: 0.45, thermal_noise: 7.5e-21, is_on_pareto: true, rank: 2, run_name: 'my_long_run_dir' }
];
global.computeObjectiveBreakdownJS = (list) => [
  { passCount: 1, passPct: 50.0, isBottleneck: true },
  { passCount: 1, passPct: 50.0, isBottleneck: false },
  { passCount: 1, passPct: 50.0, isBottleneck: false }
];

const code = [
  cfgMatch[0],
  extractFn('formatObjectivePresentation'),
  extractFn('getSelectedDesignConstraintRows'),
  extractFn('renderPerformanceAndProximity'),
].join('\n\n');

eval(code);
renderPerformanceAndProximity(global.designsList[0]);
const tbody3 = els['sd-matrix-tbody'].innerHTML;
const scope3 = els['sd-pop-scope-label'].innerText;

// Also test 4-obj (R @ 532 nm)
global.hasObj4 = true;
global.designsList[0].r532 = 0.128058;
global.designsList[1].r532 = 0.96;
renderPerformanceAndProximity(global.designsList[0]);
const tbody4 = els['sd-matrix-tbody'].innerHTML;

console.log(JSON.stringify({ tbody3, scope3, tbody4 }));
"""
    res = subprocess.run([node_bin, "-e", js_harness, str(out_html)], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    tbody3 = out["tbody3"]
    tbody4 = out["tbody4"]

    # 3-obj assertions
    assert out["scope3"] == ""
    assert "sd-val-supp" not in tbody3
    assert "sd-bottleneck-tag" not in tbody3
    assert "sd-row-bottleneck" in tbody3
    assert "sd-info-icon-btn bottleneck" in tbody3
    assert "#FFB74D" in tbody3
    assert "non-reflected fraction" in tbody3
    assert "Target (0%)" in tbody3
    assert '<span class="sd-obj-name">Reflectivity</span><span class="sd-obj-unit">(%)</span>' in tbody3
    assert '<span class="sd-val-primary">99.999356</span>' in tbody3
    assert '<span class="sd-val-target">≥ 99.999000</span>' in tbody3
    assert '<span class="sd-obj-name">Absorption</span><span class="sd-obj-unit">(ppm)</span>' in tbody3
    assert '<span class="sd-val-primary">0.121</span>' in tbody3
    assert '<span class="sd-val-target">≤ 0.30</span>' in tbody3
    assert '<span class="sd-obj-name">CTN</span><span class="sd-obj-unit">(×10<sup>−21</sup> m/√Hz)</span>' in tbody3
    assert '<span class="sd-val-primary">6.4630</span>' in tbody3
    assert '<span class="sd-val-target">≤ 7.00</span>' in tbody3
    import re
    visible3 = re.sub(r'data-tooltip="[^"]*"', "", tbody3)
    assert "Loss (1" not in visible3
    assert "99.999356%" not in visible3
    assert "0.121 ppm" not in visible3
    assert "≤ 0.30 ppm" not in visible3
    assert "6.4630 ×" not in visible3

    # 4-obj assertions
    assert '<span class="sd-obj-name">R @ 532 nm</span><span class="sd-obj-unit">(%)</span>' in tbody4
    assert '<span class="sd-val-primary">12.8058</span>' in tbody4
    assert '<span class="sd-val-target">≥ 95.00</span>' in tbody4

