"""Figures for the paper. matplotlib only, PDF out, no LaTeX in the loop."""

from __future__ import annotations

import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = pathlib.Path("results")
FIG = pathlib.Path("paper/figs")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "font.family": "serif",
    "axes.linewidth": 0.6,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.1,
    "lines.markersize": 3,
})

C = ["#1f3b73", "#c0392b", "#2e7d32", "#8e44ad", "#b7791f", "#7f8c8d"]


def fig_breakdown():
    data = json.loads((RES / "e6_breakdown.json").read_text(encoding="utf-8"))
    order = ["absorbed@0", "absorbed@4096", "materialized@4096"]
    labels = ["absorbed s=0", "absorbed s=4K", "mat. s=4K"]
    groups = {"MoE experts": ("moe_experts",), "MLA scan": ("mla_attn",),
              "QKV+rope": ("attn_pre",), "lm head": ("head",),
              "other": ("dense_ffn", "ffn_router")}
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    left = np.zeros(len(order))
    for i, (name, keys) in enumerate(groups.items()):
        vals = np.array([sum(e["gm"] for e in data[k] if e["name"] in keys)
                         for k in order]) / 1e9
        ax.barh(range(len(order)), vals, left=left, color=C[i], height=0.6,
                edgecolor="white", linewidth=0.5, label=name)
        for j, (v, l) in enumerate(zip(vals, left)):
            if v > 4:
                ax.text(l + v / 2, j, f"{v:.0f}", ha="center", va="center",
                        color="white", fontsize=7)
        left += vals
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("GB per decode step")
    ax.set_xlim(0, 92)
    ax.legend(frameon=False, fontsize=6.5, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, 1.24),
              handlelength=0.9, columnspacing=0.7, handletextpad=0.4)
    ax.invert_yaxis()
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig_breakdown.pdf")
    plt.close(fig)


def fig_modes():
    rows = list(csv.DictReader(open(RES / "e1_plans.csv", encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.95), sharey=False)
    for ax, model, title in zip(axes, ("dsv3", "dsv2", "dsv2_lite"),
                                ("DeepSeek-V3 (671B/37B)",
                                 "V2 (236B/21B)", "V2-Lite (16B/2.4B)")):
        for i, mode in enumerate(("absorbed", "latent", "materialized")):
            xs = [int(e["ctx"]) / 1024 for e in rows
                  if e["model"] == model and e["mode"] == mode
                  and e["wdtype"] == "bf16"]
            ys = [float(e["ms"]) for e in rows
                  if e["model"] == model and e["mode"] == mode
                  and e["wdtype"] == "bf16"]
            ax.plot(xs, ys, "-o", color=C[i], label=mode)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("context (K tokens)")
        ax.set_xticks([0, 4, 16, 64])
        ax.set_xticklabels(["0", "4", "16", "64"])
        ax.set_xlim(-4, 140)
    axes[0].set_ylabel("ms per decode step")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "fig_modes.pdf")
    plt.close(fig)


def fig_tiling():
    rows = list(csv.DictReader(open(RES / "e2_tiling.csv", encoding="utf-8")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.85))
    for i, order in enumerate(("mnk", "nmk")):
        xs = [int(e["M"]) for e in rows if e["order"] == order]
        ys = [float(e["amplification"]) for e in rows if e["order"] == order]
        ms = [float(e["ms"]) for e in rows if e["order"] == order]
        a.plot(xs, ys, "-o", color=C[i], label=order)
        b.plot(xs, ms, "-o", color=C[i], label=order)
    a.axhline(1.0, color="k", linewidth=0.5, linestyle=":")
    a.set_xlabel("decode batch $M$")
    a.set_ylabel("weight bytes / ideal")
    a.set_yscale("log")
    a.legend(frameon=False, fontsize=6.5)
    b.set_xlabel("decode batch $M$")
    b.set_ylabel("ms")
    b.set_yscale("log")
    a.set_title("weight re-reads", fontsize=7)
    b.set_title("time per GEMM", fontsize=7)
    fig.tight_layout(pad=0.25, w_pad=1.4)
    fig.savefig(FIG / "fig_tiling.pdf")
    plt.close(fig)


def fig_roofline():
    data = json.loads((RES / "e5_roofline.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ctxs = sorted({p["ctx"] for p in data})
    for i, ctx in enumerate(ctxs):
        curve = [p for p in data if p["ctx"] == ctx]
        ax.plot([p["batch"] for p in curve], [p["tok_s"] for p in curve], "-",
                color=C[i],
                label="s=0" if ctx == 0 else f"s={ctx//1024}K")
    pts = json.loads((RES / "e5_vendor.json").read_text(encoding="utf-8"))
    ax.plot([p["batch"] for p in pts], [p["claimed"] for p in pts], "k*",
            markersize=5, label="vendor (A2, 32 cards)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("concurrent tokens per card")
    ax.set_ylabel("tokens/s per card")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig_roofline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_breakdown, fig_modes, fig_tiling, fig_roofline):
        try:
            fn()
            print(fn.__name__, "ok")
        except Exception as exc:
            print(fn.__name__, "failed:", exc)
