"""Generate the tables in paper/tables from the CSVs in results/."""

from __future__ import annotations

import csv
import json
import pathlib

RES = pathlib.Path("results")
TAB = pathlib.Path("paper/tables")
TAB.mkdir(parents=True, exist_ok=True)


def write(name, lines):
    path = TAB / name
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines + ["\\bottomrule"]) + "\n")


def rows(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def e5_vendor():
    pts = json.loads((RES / "e5_vendor.json").read_text(encoding="utf-8"))
    lines = []
    for p in pts:
        err = 100 * (p["predicted"] - p["claimed"]) / p["claimed"]
        lines.append(f"{100 * p['mtp']:.0f}\\% & {p['claimed']} & "
                     f"{p['predicted']:.0f} ({err:+.1f}\\%) & {p['batch']} \\\\")
    write("e5_vendor.tex", lines)


def e1_modes():
    r = rows("e1_plans.csv")
    keep = [(e["mode"], int(e["ctx"])) for e in r
            if e["model"] == "dsv3" and e["wdtype"] == "bf16"]
    idx = {(e["mode"], int(e["ctx"])): e for e in r
           if e["model"] == "dsv3" and e["wdtype"] == "bf16"}
    lines = []
    for mode in ("absorbed", "latent", "materialized"):
        a, b = idx.get((mode, 0)), idx.get((mode, 4096))
        if not (a and b):
            continue
        lines.append(f"{mode} & {float(a['ms']):.1f} & {float(b['ms']):.1f} & "
                     f"{float(b['gm_gb']):.1f}\\,GB \\\\")
    write("e1_modes.tex", lines)


def e3_numerics():
    r = rows("e3_numerics.csv")

    def pick(mode, cache, partial="fp32", split=1):
        for e in r:
            if (e["mode"] == mode and e["cache"] == cache and e["partial"] == partial
                    and int(e["split"]) == split):
                return e["rel_err"]
        return "--"

    lines = []
    for mode in ("absorbed", "latent", "materialized"):
        lines.append(f"{mode} & {pick(mode,'bf16')} & {pick(mode,'fp16')} & "
                     f"{pick(mode,'bf16',partial='fp16',split=8)} \\\\")
    write("e3_numerics.tex", lines)


def e4_knobs():
    r = [e for e in rows("e4_knobs.csv") if e["ctx"] == "4096"]
    lines = []
    for knob in dict.fromkeys(e["knob"] for e in r):
        for e in [x for x in r if x["knob"] == knob]:
            ms = f"{float(e['ms']):.1f}"
            d = "--" if not e["delta"] or float(e["delta"]) == 0 else \
                f"{float(e['delta']):+.0f}\\%"
            lines.append(f"{knob} & {e['setting']} & {ms} & {d} \\\\")
    write("e4_knobs.tex", lines)


def e4_planner():
    r = rows("e4_planner.csv")
    lines = []
    for ctx in ("0", "32768"):
        sub = [e for e in r if e["ctx"] == ctx]
        best = min(sub, key=lambda e: float(e["ms"]))
        base = [e for e in sub if (e["mode"], e["order"], e["baseN"], e["baseK"])
                == ("absorbed", "mnk", "128", "256")][0]
        gain = 100 * (float(base["ms"]) - float(best["ms"])) / float(base["ms"])
        lines.append(f"{int(ctx)//1000}K & {best['mode']} & {best['order']} & "
                     f"{best['baseN']}$\\times${best['baseK']} & {best['ms']:.1f} "
                     f"({gain:+.0f}\\%) \\\\")
    write("e4_planner.tex", lines)



def e7_transfer():
    r = rows("e7_transfer.csv")

    def get(hw, mode, wdtype, ctx):
        for e in r:
            if (e["hw"], e["mode"], e["wdtype"], int(e["ctx"])) == (hw, mode, wdtype, ctx):
                return e
        return None

    base = {"Ascend910B4": float(get("Ascend910B4", "absorbed", "bf16", 4096)["ms"]),
            "Ascend950DT": float(get("Ascend950DT", "absorbed", "bf16", 4096)["ms"])}
    specs = [
        ("absorbed", "bf16", 4096, "absorbed, 4K"),
        ("absorbed", "int8", 4096, "int8 weights, 4K"),
        ("latent", "bf16", 4096, "latent, 4K"),
        ("materialized", "bf16", 4096, "materialised K/V, 4K"),
        ("unfused", "bf16", 4096, "unfused, 4K"),
        ("absorbed", "bf16", 32768, "absorbed, 32K"),
    ]
    lines = []
    for mode, wdt, ctx, label in specs:
        cells = []
        for hw in ("Ascend910B4", "Ascend950DT"):
            e = get(hw, mode, wdt, ctx)
            ms = float(e["ms"])
            d = 100 * (ms - base[hw]) / base[hw]
            cells.append(f"{ms:.1f} & {d:+.1f}\\%")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("e7_transfer.tex", lines)


if __name__ == "__main__":
    for fn in (e5_vendor, e1_modes, e3_numerics, e4_knobs, e7_transfer):
        try:
            fn()
            print(fn.__name__, "ok")
        except Exception as exc:  # a missing run should not stop the others
            print(fn.__name__, "skipped:", exc)
