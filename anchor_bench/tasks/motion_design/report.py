# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an SO101 design report from the planner's unregularized Fisher blocks."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link

from .report_diagnostics import (
    _comparison,
    _correlations,
    _damping,
    _heatmap,
    _method,
    _ranking,
    parameter_gains,
)
from .report_layout import _page
from .report_overview import _additions, _commands, _cover, _summary


def _assemble(path, summary, target, links, sections):
    writer = PdfWriter()
    writer.append(path, pages=(0, 1))
    writer.append(summary)
    writer.append(path, pages=(1, len(PdfReader(path).pages)))
    for rect, page in links:
        writer.add_annotation(
            page_number=1, annotation=Link(rect=rect, target_page_index=page - 1)
        )
    for label, page in sections.items():
        writer.add_outline_item(title=label, page_number=page - 1)
    writer.add_metadata({"/Title": "SO101 motion profiler"})
    writer.write(target)


def write_report(report_hash, output, scores, report, pack, source, prefix, design):
    today = datetime.now(tz=timezone.utc).astimezone().date()
    target = output / f"so101_{report_hash}.pdf"
    training = sorted(p for p in scores if p.name.startswith(prefix + "train-"))
    excluded = sorted(set(scores) - set(training))
    baseline = [p for p in training if p.name in design.baseline]

    groups = [("Training", training), ("Excluded", excluded)]
    with TemporaryDirectory(dir=output) as temp:
        path = Path(temp) / target.name
        with PdfPages(
            path, metadata={"Title": f"SO101 motion profiler | {today}"}
        ) as pdf:
            sections = {"Overview and inputs": 1}

            def section(label, title):
                page = pdf.get_pagecount() + 2
                sections.setdefault(label, page)
                return _page(page, today, title)

            fig = _page(1, today, "Choosing motions for actuator calibration")
            _cover(
                fig,
                report,
                training,
                source,
                pack,
                prefix,
                next(iter(scores)).parent.name if scores else "",
            )
            pdf.savefig(fig)
            fig = section("Additional motions", "What to run next")
            _additions(fig, report, prefix)
            pdf.savefig(fig)
            if report["recorded_additions"] or report["generated_additions"]:
                fig = section("Command traces", "Additional motion commands")
                _commands(fig, output, report, prefix)
                pdf.savefig(fig)
            values = report["individual_min_eigenvalue"]
            ranked = [
                p
                for _, group in groups
                for p in sorted(group, key=lambda p: -values[p.name])
            ]
            for i in range(0, len(ranked), 25):
                fig = section("Recording scores", "Recording scores")
                _ranking(fig, ranked[i : i + 25], report, prefix)
                pdf.savefig(fig)
            fig = section("Scoring method", "How the profiler scores motions")
            _method(fig, design)
            pdf.savefig(fig)
            if scores:
                fig = section(
                    "Joint comparison", "Baseline versus standalone selection"
                )
                _comparison(fig, report, prefix)
                pdf.savefig(fig)
                fig = section(
                    "Damping and saturation", "Can the two damping terms be separated?"
                )
                _damping(fig, report)
                pdf.savefig(fig)
            if baseline:
                fig = section("Parameter correlations", "Parameter coupling by joint")
                _correlations(fig, report)
                pdf.savefig(fig)
            for joint, name in enumerate(report["joint_order"]):
                gains = parameter_gains(scores, baseline, joint)
                for label, group in groups:
                    rows = [p for p in group if p in gains]
                    for i in range(0, len(rows), 21):
                        fig = section(
                            name.replace("_", " ").title() + " sensitivity",
                            f"{name.replace('_', ' ').title()}   /   {label} sensitivity",
                        )
                        _heatmap(fig, rows[i : i + 21], gains, prefix)
                        pdf.savefig(fig)
        summary = Path(temp) / "summary.pdf"
        fig = _page(2, today, "Baseline and recommended motions")
        links = _summary(fig, report, {p.name: p for p in scores}, prefix, sections)
        fig.savefig(summary)
        assembled = Path(temp) / "linked.pdf"
        _assemble(path, summary, assembled, links, sections)
        assembled.replace(target)
    return target
