# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input provenance, command traces and linked summary."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.image import imread

from .report_layout import GREEN, INK, PALE, _box, _text


def _cover(fig, report, training, source, pack, prefix, local_dir):
    _text(
        fig,
        46,
        113,
        "The profiler helps decide which motions to record before fitting an actuator model. It uses",
    )
    _text(
        fig,
        46,
        129,
        "Fisher information to estimate how well each motion separates the effects of five parameters",
    )
    _text(
        fig,
        46,
        145,
        "at each arm joint. With no recordings, it can suggest a first experiment from a motion library.",
    )
    # Projected joint centers in the fixed USD illustration, in page points.
    ax = fig.add_axes([46 / 612, 1 - 400 / 792, 316 / 612, 221 / 792])
    ax.imshow(
        imread(Path(__file__).with_name("so101_usd.png")), extent=(0, 316, 221, 0)
    )
    ax.axis("off")
    _text(fig, 367, 190, "SO101 joint frames", 12, GREEN, True)
    markers = [
        (82, 141, 150, 166),
        (94, 115, 149, 113),
        (110, 50, 48, 30),
        (188, 62, 177, 13),
        (229, 66, 209, 126),
    ]
    for i, ((x, y, u, v), joint) in enumerate(zip(markers, report["joint_order"]), 1):
        ax.plot([x, u], [y, v], lw=1, color=INK)
        ax.scatter(x, y, s=21, fc="white", ec=INK, zorder=3)
        ax.text(
            u,
            v,
            str(i),
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=9,
            bbox={"boxstyle": "circle,pad=.3", "fc": GREEN, "ec": "none"},
        )
        _text(fig, 368, 198 + 20 * i, str(i), 10, GREEN, True)
        _text(fig, 390, 198 + 20 * i, joint.replace("_", " ").capitalize())
    _text(fig, 367, 334, "Markers show joint origins in", 9.5)
    _text(fig, 367, 350, "the rest pose. The jaw is", 9.5)
    _text(fig, 367, 366, "excluded from scoring.", 9.5)
    _text(
        fig,
        46,
        417,
        "Rendered from assets/robots/so101/files/so101.usd using its visual meshes and material colors.",
        8.5,
        GREEN,
    )
    _text(fig, 46, 454, "Run log", 14, INK, True)
    n = len(report["individual_min_eigenvalue"])
    rows = [
        (
            "Source",
            source.repo_id
            if source
            else ("Local Parquet files" if n else "No recordings"),
        ),
        (
            "Dataset path",
            source.paths[0]
            if source
            else (f"{local_dir}/{prefix}*.parquet" if n else "No measured input"),
        ),
        (
            "Revision",
            source.revision
            if source
            else "Unverified local source"
            if n
            else "Not applicable",
        ),
        (
            "Inputs",
            f"{n} recordings   /   {len(training)} training   /   {n - len(training)} excluded from selection",
        ),
        (
            "Signal",
            "Input in rad at 50 Hz after resampling. Plots use degrees."
            if n
            else "Command angles only, assuming ideal tracking",
        ),
        ("Motion pack", str(pack) if not pack.is_absolute() else pack.name),
        (
            "Baseline score",
            f"{report['baseline']['min_eigenvalue'] or 0:.4g}   /   target {report['design']['fisher']['target']:g}   /   {len(report['design']['baseline'])} recordings (score is unitless)",
        ),
    ]
    for i, (key, value) in enumerate(rows):
        y = 482 + 25 * i
        if i % 2 == 0:
            _box(fig, 46, y - 12, 520, 24, PALE)
        _text(fig, 54, y, key, 9, GREEN, True)
        _text(fig, 152, y, str(value)[:72], 9)
    _text(
        fig,
        46,
        680,
        "Assess the data first, then compare possible additions",
        12,
        GREEN,
        True,
    )
    _text(
        fig,
        46,
        704,
        "The score describes parameter uncertainty under a local model. Check fitted error independently.",
        9.5,
    )
    _text(
        fig,
        46,
        722,
        "Review tracking and limits before collecting new data. The profiler does not execute commands.",
        9.5,
    )


def _label(name, prefix):
    return (
        Path(name)
        .stem.removeprefix(prefix + "train-")
        .replace("-", " ")
        .replace("_", " ")
        .replace("prbs", "PRBS")
    )


def _additions(fig, report, prefix):
    _text(
        fig,
        46,
        111,
        "Each list starts with the measured baseline. Each row includes the effect of earlier picks.",
        10,
    )
    _text(
        fig,
        46,
        130,
        "Rank uses the gain in log determinant (unitless). The score includes all directions (unitless).",
        10,
    )
    for idx, (key, title) in enumerate(
        [
            ("recorded_additions", "Additional recordings available for comparison"),
            ("generated_additions", "New commands under ideal tracking"),
        ]
    ):
        y = 172 + 214 * idx
        _text(fig, 46, y, title, 12, GREEN, True)
        items = report[key]
        if not items:
            _text(
                fig, 46, y + 38, "No unused candidates with a positive estimated gain."
            )
        for i, item in enumerate(items):
            row = y + 34 + i * 55
            _box(fig, 46, row - 14, 520, 46, PALE)
            _text(
                fig,
                54,
                row,
                f"{i + 1}. {_label(item['name'], prefix)[:34]}",
                10,
                INK,
                True,
            )
            _text(
                fig,
                291,
                row,
                f"Gain {item['logdet_gain']:.3g}    /    Score {item['before']:.4g} → {item['after']:.4g}",
                9,
            )
            reason = (
                item["strongest_joint"] + " " + item["strongest_parameter"]
            ).replace("_", " ")
            _text(
                fig,
                54,
                row + 19,
                f"Largest estimated reduction in parameter uncertainty   /   {reason}   {item['reduction_percent']:.2f}%",
                9,
            )
    _text(fig, 46, 608, "How to interpret the estimates", 12, GREEN, True)
    for i, line in enumerate(
        [
            "Percentages use the diagonal of the inverse of I + F to estimate each parameter’s standard",
            "error before and after an addition. The identity stabilizes singular designs. Longer motions",
            "can add more information. Ideal tracking has no direct stiffness sensitivity, but correlations",
            "can reduce stiffness uncertainty indirectly. Record actual motion and rerun after each pick.",
            "The predicted percentages do not measure reductions in held-out position error.",
        ]
    ):
        _text(fig, 46, 634 + 18 * i, line, 9.5)


def _commands(fig, output, report, prefix):
    frame = pd.read_csv(output / "additional_profiles.csv")
    picks = [
        report[key][0]["name"]
        for key in ("recorded_additions", "generated_additions")
        if report[key]
    ]
    _text(
        fig,
        46,
        113,
        "First pick in each available list. The jaw is excluded. Each panel uses its own angle scale.",
    )
    axes = fig.subplots(5, len(picks), squeeze=False, sharex="col")
    fig.subplots_adjust(
        left=0.18, right=0.93, bottom=0.13, top=0.78, wspace=0.38, hspace=0.4
    )
    for col, name in enumerate(picks):
        rows = frame.loc[frame.recording == name]
        start = rows.time_ns.min()
        axes[0, col].set_title(_label(name, prefix)[:32], fontsize=10, color=GREEN)
        for i, joint in enumerate(report["joint_order"]):
            data = rows.loc[rows.field == joint + "/command_q"]
            ax = axes[i, col]
            ax.plot(
                (data.time_ns - start) * 1e-9,
                np.rad2deg(data.value),
                lw=0.8,
                color=INK if col == 0 else GREEN,
            )
            ax.set_ylabel(joint.replace("_", " ") + " (°)", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.2)
        axes[-1, col].set_xlabel("Time (s)", fontsize=9)


def _summary(fig, report, paths, prefix, sections):
    baseline = report["baseline"]
    names = report["design"]["baseline"]
    picks = report["recorded_additions"] or report["generated_additions"]
    count = sum(
        item["effective_rank"] for item in baseline["joint_diagnostics"].values()
    )
    _text(
        fig,
        46,
        112,
        f"{len(names)} baseline motions   /   {count} of 25 directions meet the target",
        13,
        GREEN,
        True,
    )
    _text(
        fig,
        46,
        137,
        f"Weakest score {baseline['min_eigenvalue'] or 0:.4g} (unitless)   /   target {report['design']['fisher']['target']:g}   /   {baseline['valid_seconds']:.2f} valid seconds",
    )
    _text(
        fig,
        46,
        159,
        "Target met. Additional tests are optional."
        if baseline["adequate"]
        else "The baseline needs more information. Check individual joint ranks and collect additional data.",
    )
    _text(
        fig,
        46,
        192,
        "Shoulder pitch command (°)   /   first 20 s, shared scale",
        10,
        INK,
        True,
    )
    traces = []
    for name in names[:5]:
        data = pd.read_parquet(
            paths[name],
            columns=["time_ns", "value"],
            filters=[("field", "=", "pitch/command_q")],
        ).sort_values("time_ns")
        t = (data.time_ns - data.time_ns.min()) * 1e-9
        traces.append((name, t[t <= 20], np.rad2deg(data.value[t <= 20])))
    if traces:
        values = np.concatenate([v for _, _, v in traces])
        margin = max(0.1, np.ptp(values) * 0.08)
        for i, (name, t, v) in enumerate(traces):
            y = 218 + 30 * i
            _text(fig, 46, y, _label(name, prefix)[:30], 9, INK, True)
            _box(fig, 215, y - 12, 351, 24, PALE)
            ax = fig.add_axes([215 / 612, (792 - y - 12) / 792, 351 / 612, 24 / 792])
            ax.plot(t, v, lw=0.9, color=INK)
            ax.set_xlim(0, 20)
            ax.set_ylim(values.min() - margin, values.max() + margin)
            ax.axis("off")
        _text(fig, 215, 368, f"{values.min():.1f}° to {values.max():.1f}°", 8)
        _text(fig, 566, 368, "0–20 s", 8, ha="right")
        if len(names) > 5:
            _text(fig, 46, 368, "First five shown", 8)
    else:
        _text(
            fig,
            46,
            237,
            "No measured baseline. Generated commands assume ideal tracking.",
        )
    _text(fig, 46, 396, "Additional motions in priority order", 12, GREEN, True)
    for i, item in enumerate(picks):
        y = 421 + 21 * i
        _text(fig, 46, y, f"{i + 1}. {_label(item['name'], prefix)[:29]}", 9, INK, True)
        reason = (item["strongest_joint"] + " " + item["strongest_parameter"]).replace(
            "_", " "
        )
        _text(
            fig,
            241,
            y,
            f"{reason}   /   {item['reduction_percent']:.2f}% lower estimated uncertainty",
            8.7,
        )
    if not picks:
        _text(fig, 46, 431, "No additional candidates with positive estimated gain.")
    _text(
        fig,
        46,
        486,
        "See page 3 for assumptions. Estimated uncertainty and replay error are different measures.",
        9,
    )
    _text(fig, 46, 516, "Contents", 14, INK, True)
    _text(
        fig,
        566,
        516,
        "Select a section to jump to its first page",
        8.5,
        GREEN,
        ha="right",
    )
    links = []
    for i, (label, page) in enumerate(sections.items()):
        col, row = divmod(i, 7)
        x = 46 + 265 * col
        y = 546 + 27 * row
        _box(fig, x, y - 12, 254, 24, PALE)
        _text(fig, x + 8, y, label, 9, GREEN, True)
        _text(fig, x + 244, y, str(page), 9, INK, True, ha="right")
        links.append(((x, 792 - y - 12, x + 254, 792 - y + 12), page))
    return links
