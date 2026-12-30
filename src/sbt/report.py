"""Check every number in the README Results section against results/*.json. `--write` regenerates the section."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SIGNALS = ["momentum", "reversal", "trend"]
START, END = "## Results\n", "\n## Limitations"


def num(x):
    return f"{x:.3f}"


def pct(x):
    return f"{x:.2%}"


def p4(x):
    return f"{x:.4f}"


def ci(x):
    return f"[{x[0]:.3f}, {x[1]:.3f}]"


def params(x):
    return ", ".join(f"{k}={v}" for k, v in x.items())


def yes_no(x):
    return "yes" if x else "no"


def by_year(x):
    """Consecutive years with the same choice, e.g. '100 (2018-2022), 200 (2023-2026)'."""
    runs = []
    for year, choice in x.items():
        value = next(iter(choice.values()))
        if runs and runs[-1][0] == value:
            runs[-1][2] = year
        else:
            runs.append([value, year, year])
    return ", ".join(f"{v} ({a})" if a == b else f"{v} ({a}-{b})" for v, a, b in runs)


BASIC = [("Test Sharpe", "sharpe", num), ("Interval, 3 signals", "sharpe_ci_bonferroni", ci)]
STRICT = [("Interval, all 21", "sharpe_ci_all_looks", ci)]
RISK = [("Ann. return", "ann_return", pct), ("Ann. vol", "ann_vol", pct), ("Max drawdown", "max_drawdown", pct)]
P_VALUE = [("p vs equal weight", "p_vs_equal_weight", p4)]
PASSES = [("Pass", "passes", yes_no)]
PARAMS = [("Parameters", "params", params), ("Train Sharpe", "train_sharpe", num)]


def load(out="results"):
    return {p.stem: json.loads(p.read_text()) for p in Path(out).glob("*.json")}


def tables(d):
    """name: (source file, columns, {row label: JSON object})."""
    frozen = d["test_results"]
    bench = d["beta_hedged_benchmark"]["results"]
    refit = d["rolling_refit_A"]["results"]
    cost = d["cost_sensitivity_B"]["results"]
    stocks = d["second_universe_C"]["results"]
    return {
        "zero": ("beta_hedged_benchmark", BASIC + [("Interval excludes zero", "interval_excludes_zero", yes_no)],
                 bench["signals_vs_zero"]),
        "frozen": ("test_results", PARAMS + BASIC + RISK + P_VALUE, {k: frozen[k] for k in SIGNALS}),
        "bench": ("test_results", BASIC[:1] + RISK, {"equal weight, long-only": frozen["equal_weight_benchmark"]}),
        "hedged": ("beta_hedged_benchmark",
                   [("Train beta", "train_beta", num), ("Leftover test beta", "leftover_test_beta", num)] + BASIC + RISK,
                   {"equal weight, beta-hedged": bench["beta_hedged_equal_weight"]}),
        "A": ("rolling_refit_A", [("Parameter by year", "params_by_year", by_year)] + BASIC + STRICT + RISK + P_VALUE + PASSES,
              refit),
        "B": ("cost_sensitivity_B", BASIC + STRICT + RISK + P_VALUE + PASSES,
              {f"{k}, {bps} bps": row for k in SIGNALS for bps, row in cost[k].items()}),
        "C": ("second_universe_C", PARAMS + BASIC + STRICT + RISK + P_VALUE + PASSES, {k: stocks[k] for k in SIGNALS}),
        "stocks": ("second_universe_C", BASIC[:1] + RISK, {"equal weight, 20 stocks": stocks["equal_weight_stocks"]}),
    }


def render_table(spec):
    _, columns, rows = spec
    lines = ["| Row | " + " | ".join(c[0] for c in columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for label, row in rows.items():
        lines.append(f"| {label} | " + " | ".join(fmt(row[key]) for _, key, fmt in columns) + " |")
    return "\n".join(lines)


def render(d):
    t = {name: render_table(spec) for name, spec in tables(d).items()}
    log = d["eval_log"]
    extra = d["beta_hedged_benchmark"]
    alpha = extra["results"]["alpha_bonferroni"]
    return f"""
**No signal shows evidence of an edge.** No signal's Sharpe interval lies above zero in the frozen test, and none
passes in any of the extra analyses. The intervals are wide, so this does not prove the signals have no edge, only
that this data does not show one.

Test period {extra["test_start"]} to {extra["test_end"]}, {log[0]["cost_bps"]:g} bps costs unless stated.
**Test-period evaluations logged: {len(log)}** (1 frozen run and {len(log) - 1} declared extra analyses).

### Main test: frozen signals against zero

{t["zero"]}

Intervals use alpha = {alpha:.4f}, a Bonferroni adjustment for three signals.

### Frozen run in full

{t["frozen"]}

{t["bench"]}

**The long-only comparison is not like for like.** The signals are dollar-neutral and pay costs. The benchmark is
fully invested in the market and pays none. The reversal p-value reflects underperformance, and does not pass
the {alpha:.4f} threshold.

### Beta-hedged benchmark (`beta_hedged_benchmark`)

{t["hedged"]}

With its market exposure hedged, the equal-weight portfolio's interval also includes zero. The signals' gap to the
long-only benchmark should therefore be read mainly as market exposure they do not take.

![Equity curves](results/equity_curves.png)

### A: rolling re-fit (`rolling_refit_A`)

{t["A"]}

No signal passes. Reversal kept the same parameter every year, so its result is identical to the frozen run.

### B: cost sensitivity (`cost_sensitivity_B`)

{t["B"]}

No signal passes at any cost level, including zero cost, so costs are not hiding an edge. Reversal trades the most and
is hurt the most: at 20 bps both of its intervals lie entirely below zero. A p-value of 0.0000 means that none of the
bootstrap resamples was as extreme. The 5 bps rows match the frozen run.

### C: second universe, 20 US stocks (`second_universe_C`)

{t["C"]}

{t["stocks"]}

No signal passes. **Survivorship bias warning:** these stocks were picked knowing they survived, which flatters the
equal-weight stock benchmark in particular. That comparison is also long-only, so it is not like for like.

![Sharpe ratios with intervals](results/sharpe_intervals.png)
"""


def section(readme):
    return readme.split(START, 1)[1].split(END, 1)[0]


def check(readme, d):
    """Rows of (item, README value, JSON value rounded the same way, source file)."""
    text, found = section(readme), []
    parsed, header = {}, None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
        elif header is None:
            header = [c.strip() for c in line.strip("|").split("|")]
        elif not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            parsed.setdefault((cells[0], tuple(header[1:])), []).append(cells[1:])
    for name, (source, columns, rows) in tables(d).items():
        for label, row in rows.items():
            matches = parsed.pop((label, tuple(c[0] for c in columns)), [])
            cells = matches[0] if len(matches) == 1 else ["MISSING"] * len(columns)
            for (title, key, fmt), cell in zip(columns, cells):
                found.append((f"{name}: {label}: {title}", cell, fmt(row[key]), source))
    for key in parsed:
        found.append((f"table row not in JSON: {key[0]}", "present", "absent", "-"))

    def prose(item, pattern, value, source):
        for got in re.findall(pattern, text) or ["MISSING"]:
            found.append((item, got, str(value), source))

    log, extra = d["eval_log"], d["beta_hedged_benchmark"]
    prose("test start", r"Test period (\S+) to", extra["test_start"], "beta_hedged_benchmark")
    prose("test end", r"Test period \S+ to ([\d-]+)", extra["test_end"], "beta_hedged_benchmark")
    prose("cost (bps)", r", ([\d.]+) bps costs", f"{log[0]['cost_bps']:g}", "eval_log")
    prose("evaluation count", r"evaluations logged: (\d+)", len(log), "eval_log")
    prose("extra analyses", r"and (\d+) declared", len(log) - 1, "eval_log")
    alpha = p4(extra["results"]["alpha_bonferroni"])
    prose("Bonferroni alpha", r"alpha = ([\d.]+\d)", alpha, "beta_hedged_benchmark")
    prose("Bonferroni threshold", r"the ([\d.]+\d) threshold", alpha, "beta_hedged_benchmark")
    prose("signal intervals", r"Interval, all (\d+)", extra["n_intervals"], "beta_hedged_benchmark")
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    path, d = Path("README.md"), load()
    if ap.parse_args(argv).write:
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(section(text), render(d)), encoding="utf-8")
    rows = check(path.read_text(encoding="utf-8"), d)
    print("| Item | README value | JSON value | Match | File |\n|---|---|---|---|---|")
    for item, got, want, source in rows:
        print(f"| {item} | {got} | {want} | {yes_no(got == want)} | {source} |")
    bad = sum(got != want for _, got, want, _ in rows)
    print(f"\n{len(rows)} values checked, {bad} mismatches")
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
