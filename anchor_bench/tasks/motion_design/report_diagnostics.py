# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fisher diagnostics and sensitivity plots."""

from pathlib import Path

import numpy as np

from .report_layout import GREEN, INK, PALE, _box, _text


def parameter_gains(scores, baseline, joint):
    """Percent reduction in marginal standard error versus the full measured baseline."""
    if not baseline:
        return {}
    base = np.sum([scores[path][joint] for path in baseline], axis=0)
    if np.linalg.matrix_rank(base) < len(base):
        return {}
    variance = np.diag(np.linalg.inv(base))
    return {
        path: 100
        * (1 - np.sqrt(np.diag(np.linalg.inv(base + blocks[joint])) / variance))
        for path, blocks in scores.items()
        if path not in baseline
    }


def _score_label(data):
    values = [
        d["identifiable_score"] for d in data if d["identifiable_score"] is not None
    ]
    return f"{min(values):.4g}" if values else "—"


def _score_cell(fig, x, y, data):
    warning = any(d["coupling_warning"] for d in data)
    if warning:
        _box(fig, x - 27, y - 9, 54, 18, "#ffdc92")
    _text(
        fig,
        x,
        y,
        _score_label(data) + (" *" if warning else ""),
        8,
        INK,
        True,
        ha="center",
    )


def _ranking(fig, paths, report, prefix):
    scores = report["individual_min_eigenvalue"]
    ranks = {name: i for i, name in enumerate(report["selected"], 1)}
    _text(
        fig,
        46,
        107,
        f"All {len(scores)} recordings were evaluated. Score shows the weakest identifiable direction across joints.",
    )
    _text(
        fig,
        46,
        123,
        "Shaded joint cells count directions meeting the target. Total sums those counts across joints.",
        9.5,
    )
    _text(
        fig,
        46,
        143,
        f"Target {report['design']['fisher']['target']:g}    /    R rotation    P pitch    E elbow    WP wrist pitch    WR wrist roll",
        9,
        GREEN,
        True,
    )
    for x, label in zip(
        [49, 263, 292, 321, 350, 379, 426, 484, 544],
        ["Pick", "R", "P", "E", "WP", "WR", "Total", "Combined", "Score"],
    ):
        _text(fig, x, 171, label, 8, INK, True, ha="center")
    _text(fig, 68, 171, "Recording", 8, INK, True)
    for i, path in enumerate(paths):
        y = 192 + 19 * i
        data = report["recording_diagnostics"][path.name]
        counts = [data[name]["effective_rank"] for name in report["joint_order"]]
        _text(fig, 49, y, str(ranks.get(path.name, "")), 8, GREEN, True, ha="center")
        _text(fig, 68, y, path.stem.removeprefix(prefix)[:36], 8)
        for j, count in enumerate(counts):
            x = 263 + 29 * j
            _box(
                fig,
                x - 14,
                y - 9,
                28,
                18,
                ["#fbe0db", "#f9ebdb", "#fff0bf", "#e0efdc", "#b6e3ce", "#68c7ac"][
                    count
                ],
            )
            _text(fig, x, y, str(count), 8, ha="center")
        combined = min(v["combined_damping_score"] for v in data.values())
        _text(fig, 426, y, f"{sum(counts)}/25", 8, ha="center")
        _text(fig, 484, y, f"{combined:.4g}" if combined else "—", 8, ha="center")
        _score_cell(fig, 544, y, list(data.values()))
    _text(
        fig,
        46,
        680,
        "* Amber flags missing directions or parameter effects that are hard to separate (|correlation| ≥ 0.95).",
        9,
    )
    _text(
        fig,
        46,
        696,
        "Both scores are dimensionless. Combined uses one damping sum on unclipped samples.",
        9,
    )
    _text(
        fig,
        46,
        718,
        "Pick shows standalone order. Held-out recordings are scored and excluded from selection.",
        9,
        GREEN,
        True,
    )


def _heatmap(fig, paths, gains, prefix):
    _text(
        fig,
        46,
        112,
        "Each cell shows the predicted reduction in each parameter’s standard error (%) when adding",
    )
    _text(
        fig,
        46,
        130,
        "one recording to the measured baseline. Larger values indicate greater predicted precision.",
    )
    _text(fig, 46, 149, "Excluded recordings are diagnostic comparisons only.")
    for i, title in enumerate(
        ["Stiffness", "Damping", "Dry friction", "Viscous", "Armature"]
    ):
        _text(fig, 245 + 71 * i, 185, title, 9, INK, True, ha="center")
    colors = ["#f9bdbc", "#fce395", "#a3dfbc"]
    for j, path in enumerate(paths):
        y = 208 + j * 21
        _text(
            fig,
            46,
            y,
            path.stem.removeprefix(prefix)
            .removeprefix("train-")
            .removeprefix("heldout-")[:33],
            8,
        )
        for i, value in enumerate(gains[path]):
            x = 245 + 71 * i
            _box(
                fig,
                x - 35,
                y - 10,
                70,
                20,
                colors[0 if value < 1 else 1 if value <= 1.5 else 2],
            )
            _text(fig, x, y, f"{value:.2f}", 9, ha="center")
    for i, title in enumerate(["Below 1.0%", "1.0% to 1.5%", "Above 1.5%"]):
        _box(fig, 46 + i * 175, 678, 14, 14, colors[i])
        _text(fig, 67 + i * 175, 685, title, 9)


def _method(fig, design):
    settings = design.fisher
    sections = [
        (
            "Signal alignment",
            [
                "Align measured and commanded angles at 50 Hz. Skip gaps above 100 ms. Use 11 samples",
                "per centered cubic fit for speed and acceleration. Tracking error is command minus position.",
            ],
        ),
        (
            "Local torque balance",
            [
                f"Drive effort = clip({design.stiffness:g} × error − {design.damping:g} × speed, ±{design.effort_limit:g} N·m). Clipping removes drive sensitivity.",
                "The five columns are active error, negative active speed, negative smoothed friction sign,",
                "negative speed and negative acceleration. Active means the drive is below its effort limit.",
                f"Friction smoothing speed {np.rad2deg(settings.friction_speed_rad_s):.3g} °/s. Independent torque noise {settings.noise_nm:g} N·m.",
                f"Stiffness {settings.tolerances.stiffness:g} N·m/rad, damping {settings.tolerances.damping:g} N·m·s/rad, dry friction {settings.tolerances.dry_friction:g} N·m.",
                f"Viscous friction {settings.tolerances.viscous_friction:g} N·m·s/rad, armature {settings.tolerances.armature:g} kg·m². Calculations use radians.",
            ],
        ),
        (
            "Selection",
            [
                "Scale each column by tolerance divided by noise. Sum row outer products per joint.",
                "Rank by the sum of log determinants after adding an identity matrix to each block.",
                f"Stop when the weakest unregularized eigenvalue reaches {settings.target:g} or training files run out.",
                "This measures local excitation. Test fitted parameters separately with held-out position replay.",
            ],
        ),
        (
            "Parameter sensitivity",
            [
                "For each full-rank baseline block, compare adding each other recording independently.",
                "Standard errors scale with the square roots of the inverse block's diagonal entries.",
                "Cells show 100 × (1 − combined error / baseline error). Omit joints without a full-rank baseline.",
            ],
        ),
        (
            "Reproduce the run",
            [
                "Run uv run python -m anchor_bench.tasks.motion_design from the repository root.",
                "See ../config.yaml for inputs and docs/motion-profiler.md for options.",
            ],
        ),
    ]
    y = 119
    for title, lines in sections:
        _text(fig, 46, y, title, 13, GREEN, True)
        y += 26
        for line in lines:
            _text(fig, 46, y, line, 9.5)
            y += 18
        y += 27


def _comparison(fig, report, prefix):
    baseline = report["baseline"]
    _text(
        fig,
        46,
        117,
        "Measured baseline (training recordings only)",
        11,
        GREEN,
        True,
    )
    for i, name in enumerate(report["design"]["baseline"][:6]):
        _text(
            fig,
            46 + 260 * (i // 3),
            143 + 20 * (i % 3),
            Path(name).stem.removeprefix(prefix)[:35]
            if i != 5 or len(report["design"]["baseline"]) <= 6
            else f"and {len(report['design']['baseline']) - 5} more (see config.yaml)",
            9,
        )
    _text(
        fig,
        46,
        218,
        "Scores are dimensionless. Each row shows rank and the weakest identifiable direction.",
    )
    for i, head in enumerate(
        ["Joint", "Baseline rank", "Baseline score", "Selected rank", "Selected score"]
    ):
        _text(fig, 46 + 105 * i, 255, head, 9, INK, True)
    for i, (name, diag) in enumerate(report["joint_diagnostics"].items()):
        ref = baseline["joint_diagnostics"].get(name)
        y = 285 + 32 * i
        if i % 2 == 0:
            _box(fig, 42, y - 13, 525, 26, PALE)
        _text(fig, 46, y, name, 10)
        for x, item in [(151, ref), (361, diag)]:
            _text(fig, x, y, str(item["rank"]) if item else "—", 10)
            if item:
                _score_cell(fig, x + 123, y, [item])
            else:
                _text(fig, x + 123, y, "—", 10)
    ref_score = _score_label(list(baseline["joint_diagnostics"].values()))
    selected_score = _score_label(list(report["joint_diagnostics"].values()))
    _text(
        fig,
        46,
        475,
        f"Identifiable score    /    Baseline {ref_score}    /    Selected {selected_score}",
        12,
        GREEN,
        True,
    )
    _text(
        fig,
        46,
        513,
        "A rank below five means at least one parameter combination cannot be distinguished.",
    )
    _text(
        fig,
        46,
        534,
        "Controller damping and viscous friction share the same velocity dependence until clipping.",
    )
    _text(
        fig,
        46,
        555,
        "* Amber warns of rank loss or strong parameter correlation. Scores omit missing directions.",
    )
    _text(
        fig,
        46,
        590,
        "Scores accumulate with recording length. This comparison uses the full recordings.",
    )
    _text(
        fig,
        46,
        611,
        "It does not measure the position error of a fitted Newton simulation.",
    )

    _text(
        fig, 46, 650, "Weakest five-parameter score per valid second", 12, GREEN, True
    )
    for y, label, data in [(676, "Baseline", baseline), (697, "Selected", report)]:
        rate = data["min_eigenvalue_per_second"]
        value = (
            "Unavailable"
            if rate is None
            else f"{rate:.4g} per second over {data['valid_seconds']:.2f} valid seconds"
        )
        _text(fig, 46, y, label, 10, INK, True)
        _text(fig, 150, y, value)
    _text(
        fig,
        46,
        722,
        "This score includes all directions. Rank loss gives zero. Each usable window contributes 0.02 s.",
        9,
    )


def _damping(fig, report):
    design = report["design"]
    target = design["fisher"]["target"]
    tolerance = design["fisher"]["tolerances"]["damping"]
    _text(
        fig,
        46,
        111,
        "Controller damping and viscous friction both oppose velocity. Below the effort limit, the",
    )
    _text(
        fig,
        46,
        128,
        "model can identify their sum even when it cannot determine how much each contributes.",
    )
    for group, (title, data) in enumerate(
        [
            ("Measured baseline", report["baseline"]["joint_diagnostics"]),
            ("Standalone selection", report["joint_diagnostics"]),
        ]
    ):
        y = 165 + 192 * group
        samples = next(iter(data.values()))["samples"] if data else 0
        _text(fig, 46, y, title, 12, GREEN, True)
        if not samples:
            _text(
                fig,
                46,
                y + 36,
                "No complete recording set available for this comparison.",
            )
            continue
        _text(fig, 565, y, f"{samples:,} evaluated samples per joint", 9, ha="right")
        xs = [46, 152, 228, 301, 371, 450, 530]
        for j, label in enumerate(
            [
                "Joint",
                "Effective",
                "Combined",
                "D–V corr.",
                "Clipped",
                "Clip %",
                "Score",
            ]
        ):
            _text(
                fig, xs[j], y + 26, label, 8.5, INK, True, ha="center" if j else "left"
            )
        for i, (name, diag) in enumerate(data.items()):
            row = y + 50 + i * 23
            if i % 2 == 0:
                _box(fig, 42, row - 11, 525, 22, PALE)
            corr = diag["damping_correlation"]
            values = [
                name,
                f"{diag['effective_rank']}/5",
                f"{diag['combined_damping_score']:.4g}",
                "—" if corr is None else f"{corr:.3f}",
                str(diag["clipped_samples"]),
                f"{diag['saturation_percent']:.4f}",
            ]
            _score_cell(fig, 530, row, [diag])
            for j, value in enumerate(values):
                _text(fig, xs[j], row, value, 9, ha="center" if j else "left")
    _text(fig, 46, 552, "Reading the two dimensionless scores", 12, GREEN, True)
    for i, line in enumerate(
        [
            f"Effective rank counts independent directions meeting the precision target of {target:.4g}.",
            "Score uses identifiable directions. Amber (*) warns of rank loss or high correlation.",
            "Combined scores four directions using one damping sum on unclipped samples only.",
            f"The sum uses a tolerance of {tolerance:.4g} N·m·s/rad. This diagnostic does not affect selection.",
            "D–V corr. is the estimated parameter correlation from the inverse five-parameter matrix.",
            "A dash means the inverse is undefined. Values near ±1 indicate strong coupling.",
            f"Clipped counts samples at or beyond the modeled {design['effort_limit']:.4g} N·m limit. Clip % uses all valid",
            "window centers. These are estimates from nominal gains. A single sample can change rank.",
        ]
    ):
        _text(fig, 46, 580 + i * 18, line, 9.5)


def _correlations(fig, report):
    _text(
        fig,
        46,
        112,
        "Baseline correlations and sensitivity cosines are dimensionless.",
    )
    _text(
        fig,
        46,
        130,
        "Singular blocks show sensitivity cosines instead. Dashes mark zero sensitivity.",
    )
    _text(
        fig,
        46,
        150,
        "K = stiffness, D = controller damping, F = dry friction, V = viscous friction, A = armature.",
        9,
    )
    for i, (name, diag) in enumerate(report["baseline"]["joint_diagnostics"].items()):
        x = 96 + (i % 2) * 250
        y = 189 + (i // 2) * 182
        _text(fig, x - 25, y, f"{name}   /   {diag['kind']}", 9, GREEN, True)
        for j, label in enumerate("KDFVA"):
            _text(fig, x + 33 * j, y + 23, label, 8, ha="center")
            _text(fig, x - 30, y + 44 + 23 * j, label, 8)
            for k, value in enumerate(diag["matrix"][j]):
                color = (
                    "#eeeeee"
                    if value is None
                    else (
                        1 - 0.55 * max(0, value),
                        1 - 0.35 * abs(value),
                        1 - 0.55 * max(0, -value),
                    )
                )
                _box(fig, x + 33 * k - 16, y + 33 + j * 23, 32, 22, color)
                _text(
                    fig,
                    x + 33 * k,
                    y + 44 + 23 * j,
                    "—" if value is None else f"{value:.2f}",
                    8,
                    ha="center",
                )
    _text(fig, 325, 618, "Values near +1 or −1 indicate", 10, INK, True)
    _text(fig, 325, 638, "a strongly coupled pair.", 10, INK, True)
    _text(fig, 325, 669, "Blue is positive. Red is negative.", 9)
