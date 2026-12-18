# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared PDF page layout and drawing helpers."""

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

INK = "#0b304b"
GREEN = "#12765e"
PALE = "#edf5f4"


def _text(fig, x, y, label, size: float = 10, color=INK, bold=False, **kwargs):
    fig.text(
        x / 612,
        1 - y / 792,
        label,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        va="center",
        parse_math=False,
        **kwargs,
    )


def _box(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x / 612, 1 - (y + h) / 792),
            w / 612,
            h / 792,
            transform=fig.transFigure,
            fc=color,
            ec="none",
            zorder=-1,
        )
    )


def _page(number, today, title):
    fig = Figure(figsize=(8.5, 11))
    _text(fig, 46, 34, "ANCHOR BENCH   /   SO101", 9, GREEN, True)
    _text(fig, 566, 34, today.isoformat(), 9, GREEN, True, ha="right")
    _text(fig, 46, 77, title, 21, INK, True)
    _box(fig, 46, 744, 520, 1, PALE)
    _text(fig, 46, 763, "SO101   /   Motion profiler", 9, GREEN, True)
    _text(fig, 566, 763, str(number), 10, GREEN, True, ha="right")
    return fig
