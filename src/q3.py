"""Question 3: validation, uncertainty at the deterministic prices, comparison of the stochastic pricing models, and the
studies of the number of scenarios N, of the protection parameter and of the conditions (penalty, uncertainty).

    python main.py --q3 validate     SDP with the expected scenario = DP of Question 2; limit case theta -> 1; exactness
                                     of the reformulation with N scenarios; size of the model as a function of N
    python main.py --q3 scenarios    draws and saves the in-sample and out-of-sample scenarios (seeds, theta of every
                                     member, daily reference energy) and their figure
    python main.py --q3 exposure     the deterministic prices (DP at theta = 1) and lambda^C under uncertainty: how often
                                     and how badly budget balance, IR and the cap fail out of sample
    python main.py --q3 compare      the deterministic baseline DP^BB and the stochastic models (E, CVaR, CC on the cap,
                                     no deficit in any scenario) on the same in-sample and
                                     out-of-sample scenarios (metrics side by side, distributions, solution times)
    python main.py --q3 nstudy       SDP^E for several N (nested scenarios, same out-of-sample set): convergence and cost
    python main.py --q3 sweep        the protection parameter (the safety margin B^min of the budget, the default; or
                                     --parameter epsilon, epsilon_cap, cvar_weight) in and out of sample
    python main.py --q3 conditions   baseline, SDP^E and one protective variant for two penalty levels and two levels of
                                     uncertainty: the value of the stochastic solution behind the recommendation

Every command writes q3_<name>.csv tables and q3_<name> figures (PNG and PDF) to results/<community>/. Every solved
MILP is cached in results/<community>/q3_runs/ (one JSON file per model, keyed on its configuration, scenarios, time
limit and threads), so a command re-evaluates the cached prices; delete q3_runs/ to solve the models again. Seeds:
in-sample SEED_IN (nested draws: the first N scenarios of one draw), out-of-sample SEED_OUT, the same for every model.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import CommunityModel
from src.plotstyle import BLUE, COLOR, GREY, GRID, INK, LIGHT, RED, STYLE, TEXT_WIDTH_IN, save
from src.pricing import PricingModel
from src.q2 import _check
from src.stochastic import (Evaluator, Scenario, StochasticPricingModel, draw_scenarios, expected_scenario, kkt_size,
                            summarize, uncertainty_spec)

SEED_IN, SEED_OUT = 1, 1001                 # in-sample and out-of-sample draws (reported in the report)
N_IN = 10                                   # in-sample size of compare, sweep and conditions (file: 5 and 10)
N_OUT = 100                                 # out-of-sample size (at least 100)
N_STUDY = (1, 2, 3, 5, 10)                  # in-sample sizes of the N study (nested)
TIME_LIMIT = 900                            # seconds per MILP; a point stopped at the limit is feasible and is labelled
GREEN = "#2f7d4f"

# The requirements and price structure shared by every model of Question 3: the uniform price of DP in Question 2 with
# budget balance (hard, in expectation unless a variant protects it per scenario). Individual rationality against R is
# not imposed, since no uniform price meets it even without uncertainty (Question 2): it is measured in every scenario
# (ir_benchmark) and reported as a metric. With requirements="bb_ir", ir_soft=True it would enter the MILP as in Q2.
COMMON = dict(requirements="bb", ir_benchmark="R", price_groups="uniform")

SURPLUS_WEIGHT = 1e-3   # budget as an inequality: among the cheapest prices, the smallest expected surplus (tie-break)

# Named configurations of the stochastic model (superscripts of the report); only what differs from COMMON
VARIANTS = {
    "SDP^E": dict(objective="expected", constraints="expectation"),                     # risk-neutral base model
    "SDP^CVaR": dict(objective="cvar", cvar_alpha=0.9, cvar_weight=0.5),                # hedges the tail of the cost
    "SDP^CC": dict(constraints="chance", protect=("cap",), epsilon=0.1),                # chance-constrained cap
    "SDP^noDeficit": dict(constraints="scenario", protect=("bb",), surplus_weight=SURPLUS_WEIGHT),   # no deficit, ever
    "SDP^CCBB": dict(constraints="chance", protect=("bb",), epsilon=0.0, surplus_weight=SURPLUS_WEIGHT),  # w.p. 1-eps
    "SDP^margin": dict(constraints="scenario", protect=("bb",), bb_margin=0.0, min_surplus=True),  # B_s >= B^min
}
COMPARE = ("SDP^E", "SDP^CVaR", "SDP^CC", "SDP^noDeficit")
SWEEPS = {        # name: (variant, parameter, values), ordered so that each solution is feasible for the next value
    "margin": ("SDP^margin", "bb_margin", (40.0, 20.0, 10.0, 5.0, 0.0)),   # safety margin B^min of the budget (DKK)
    "epsilon": ("SDP^CCBB", "epsilon", (0.0, 1 / 3, 2 / 3)),  # deficit allowed in eps of the scenarios (N = 3: 1/N steps)
    "epsilon_cap": ("SDP^CC", "epsilon", (0.0, 1 / 3, 2 / 3)),  # cap: not binding at N = 3 (SDP^E meets it in sample)
    "cvar_weight": ("SDP^CVaR", "cvar_weight", (0.0, 0.25, 0.5, 0.75, 1.0)),
}
PENALTIES = (10.0, 2.0)                                                                 # alpha^DSO (base 10)
UNCERTAINTY = {"wide [0.8, 1.2]": dict(lo=0.8, hi=1.2), "narrow [0.9, 1.1]": dict(lo=0.9, hi=1.1)}


# ======================================================================================================================
# Helpers
# ======================================================================================================================
COMPLETE_START = 120          # seconds to complete the warm start with the prices fixed (StochasticPricingModel.solve)
GUROBI_Q3 = {"MIPFocus": 1}   # the MILPs of Question 3 often stop at their limit: favour good feasible prices over proofs


def _params(threads):
    """Gurobi parameters of every Q3 MILP: GUROBI_Q3, plus the number of threads if given."""
    return {**GUROBI_Q3, **({"Threads": threads} if threads else {})}


def _now() -> str:
    """Clock time for the progress messages."""
    return time.strftime("%H:%M:%S")


def _penalty(com, penalty):
    """None when the penalty is the contract's (so that the base case is solved and cached once)."""
    return None if penalty is None or abs(penalty - com.contract.penalty_DKK_per_kWh) < 1e-12 else float(penalty)


def subset(scenarios: list[Scenario], n: int) -> list[Scenario]:
    """The first n scenarios of a nested draw, equiprobable."""
    return [Scenario(s.id, 1.0 / n, s.theta, s.members, s.seed) for s in scenarios[:n]]


def draw_sets(com, n_in: int = max(N_STUDY), n_out: int = N_OUT, seed_in: int = SEED_IN, seed_out: int = SEED_OUT,
              spec: dict | None = None) -> tuple[list[Scenario], list[Scenario]]:
    """In-sample (nested, take subset(..., N)) and out-of-sample scenarios with the reported seeds."""
    return (draw_scenarios(com, n_in, seed_in, spec=spec), draw_scenarios(com, n_out, seed_out, spec=spec))


def _reference_energy(sc: Scenario) -> float:
    """Daily reference energy of the community in a scenario (kWh): what the members want to consume."""
    return float(sum(m.reference_load.sum() for m in sc.members))


def _evaluator(com, scenarios, penalty=None) -> Evaluator:
    """Evaluator of posted prices on `scenarios`, with the IR benchmark of COMMON."""
    return Evaluator(com, scenarios, COMMON.get("ir_benchmark", "R"), penalty=penalty)


def _run_file(out_dir: Path, name: str, kw: dict, scenarios, penalty, time_limit, threads) -> Path:
    """Cache file of one solved model, keyed on everything that defines the MILP: the configuration, the penalty, the
    solver settings and the theta of every in-sample scenario."""
    config = {"common": COMMON, "kw": kw, "penalty": penalty, "time_limit": time_limit, "threads": threads,
              "gurobi": GUROBI_Q3, "theta": [[round(float(v), 10) for v in s.theta["profile"].values()] +
                                             [round(float(v), 10) for v in s.theta["cL"].values()] for s in scenarios]}
    key = hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return out_dir / "q3_runs" / f"N{len(scenarios)}_{key}.json"     # the same model under two names is solved once


def _certified(run: dict | None, kw: dict, tol: float = 1e-6) -> bool:
    """True if a solved run's own in-sample solution (its 'target' metrics) satisfies every constraint of the model kw:
    the protected properties in the required share of the scenarios, and budget balance in expectation otherwise.
    Its prices are then feasible for kw, and optimal too when kw only adds constraints to the run's model."""
    if not run or run.get("prices") is None or not run.get("target") or kw.get("objective", "expected") != "expected":
        return False
    t, mode = run["target"], kw.get("constraints", "expectation")
    eps = kw.get("epsilon", 0.1) if mode == "chance" else 0.0
    protect = tuple(kw.get("protect", ())) if mode != "expectation" else ()
    ok = True
    if "cap" in protect:
        ok &= t["P(cap exceeded)"] <= eps + tol and (eps > 0 or t["max exceedance"] <= tol)
    if "bb" in protect:
        ok &= t["P(deficit)"] <= eps + tol
    elif COMMON["requirements"] != "cap":
        ok &= abs(t["E[surplus]"]) <= 1e-3
    return bool(ok)


def _keep_start(run: dict, kw: dict, n: int, fallback: dict | None) -> dict:
    """A model with no feasible point within its time limit keeps its MIP start (`fallback`, solved on the same
    scenarios) if that start meets every constraint of the model in sample (_certified): its prices are then feasible.
    Applied in the same way when the model is solved and when it is read from its cache file."""
    same_sample = fallback is not None and fallback["row"].get("N") == n and fallback["name"] != "DP"
    if run["prices"] is None and same_sample and _certified(fallback, kw):
        print(f"[{_now()}]     {run['name']}: the start ({fallback['name']}) meets all its constraints in sample; kept",
              flush=True)
        run.update(prices=fallback["prices"], target=fallback["target"])
        run["row"].update(status=f"start kept ({fallback['name']})", objective=fallback["row"].get("objective"))
    return run


def _solve(com, out_dir: Path, scenarios, name: str, kw: dict, time_limit: float, threads=None, start=None,
           penalty=None, reuse: bool = True, fallback: dict | None = None) -> dict:
    """Build and solve one named model, or read it from its cache file (q3_runs/). Returns a dict with the prices
    {group: x_t}, the price groups {consumer_id: group}, a row (status, gap, time, size) and the summary of the
    metrics its MILP targets in sample (None if no feasible solution was found). A cached run without a feasible point
    is reused as such (delete its file to solve it again)."""
    penalty = _penalty(com, penalty)
    path = _run_file(out_dir, name, kw, scenarios, penalty, time_limit, threads)
    if reuse and path.exists():
        run = json.loads(path.read_text())
        run["name"], run["row"]["model"] = name, name
        run["prices"] = {g: np.array(x) for g, x in run["prices"].items()} if run["prices"] else None
        print(f"[{_now()}] {name} on {len(scenarios)} scenario(s): read from {path.name} ({run['row']['status']})", flush=True)
        return _keep_start(run, kw, len(scenarios), fallback)
    print(f"[{_now()}] Solving {name} on {len(scenarios)} scenario(s) (limit {time_limit:g} s) ...", flush=True)
    model = StochasticPricingModel(com, scenarios, time_limit=time_limit, gurobi_params=_params(threads),
                                   start_prices=start, penalty=penalty, **{**COMMON, **kw})
    r = model.solve(complete_start=COMPLETE_START if start is not None else 0.0)
    row = {"model": name, "variant": model.variant, "N": len(scenarios), "status": r.status, "gap": r.gap,
           "start completed": getattr(model, "start_completed", None), "surplus stage": r.checks.get("surplus stage"),
           "runtime [s]": r.runtime, "objective": r.objective, "bound": r.bound,
           **{f"size {k}": v for k, v in r.size.items()}}
    print(f"[{_now()}]     {r.status}, {r.runtime:.0f} s, gap {r.gap if r.gap is None else round(r.gap, 5)}", flush=True)
    run = {"name": name, "row": row, "groups": model.group, "prices": r.prices if r.feasible else None,
           "target": summarize(r.records) if r.feasible else None,
           "violated": None if r.violated is None else r.violated.tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)        # the cache keeps the outcome of the MILP itself
    path.write_text(json.dumps({**run, "prices": {g: x.tolist() for g, x in r.prices.items()} if r.feasible else None},
                               indent=1, default=float))
    return _keep_start(run, kw, len(scenarios), fallback)


def baseline(com, out_dir: Path, time_limit: float = TIME_LIMIT, threads=None, penalty=None) -> dict:
    """The deterministic baseline DP: the pricing model of Question 2 with the requirements of COMMON (DP^BB) solved on
    the expected scenario (theta = 1). Cached like every other model; its prices are also written to q3_baseline_prices[_alpha<a>].csv."""
    run = _solve(com, out_dir, [expected_scenario(com)], "DP", {}, time_limit, threads, penalty=penalty)
    if run["prices"] is None:
        raise RuntimeError("the deterministic baseline has no feasible solution within the time limit")
    tag = "" if _penalty(com, penalty) is None else f"_alpha{penalty:g}"
    pd.DataFrame(run["prices"]).rename_axis("hour").reset_index().to_csv(out_dir / f"q3_baseline_prices{tag}.csv",
                                                                         index=False)
    run["row"]["variant"] = "deterministic"
    return run


def _start(run: dict):
    """MIP start for a stochastic model: the deterministic prices (one array if uniform, else {group: x})."""
    p = run["prices"]
    return p["all"] if list(p) == ["all"] else p


def _frame(records: list[dict], scenarios: list[Scenario], model: str, sample: str) -> pd.DataFrame:
    """One row per scenario: theta, reference energy, the cost and its parts, budget, IR, cap."""
    rows = []
    for r, sc in zip(records, scenarios):
        theta = np.array(list(sc.theta["profile"].values()))
        rows.append({"model": model, "sample": sample, "scenario": sc.id, "seed": sc.seed, "probability": r["probability"],
                     "mean theta": theta.mean(), "reference energy [kWh]": _reference_energy(sc),
                     **{f"{k} [DKK]": v for k, v in r["cost"].items()}, "C cost [DKK]": r["C_cost"],
                     "DSO bill [DKK]": r["dso_bill"], "payments [DKK]": r["payments"], "surplus [DKK]": r["surplus"],
                     "IR violation [DKK]": sum(r["ir_violation"].values()),
                     "members violated": sum(v > 1e-3 for v in r["ir_violation"].values()),
                     "exceedance [kWh]": r["exceedance"], "hours above cap": r["hours_above_cap"], "peak [kW]": r["peak"],
                     "tie break": r.get("tie_break", "MILP")})
    return pd.DataFrame(rows)


def _prefixed(summary: dict | None, prefix: str) -> dict:
    """The metrics of summarize() with a prefix ("target", "in", "out") on every key."""
    return {f"{prefix} {k}": v for k, v in (summary or {}).items()}


def _evaluate(run: dict, ev_in, ev_out, scen_in, scen_out, frames, label: str | None = None, extra: dict | None = None):
    """Targeted (the MILP's own scenarios), in-sample (re-evaluated) and out-of-sample metrics of one solved model.
    A model without a feasible solution gets its status row only."""
    name = label or run["name"]
    row = {**run["row"], "model": name, **(extra or {})}
    if run["prices"] is None:
        print(f"[{_now()}]     {name}: no feasible prices, not evaluated", flush=True)
        return row
    print(f"[{_now()}] Evaluating {name} in sample ({len(scen_in)}) and out of sample ({len(scen_out)}) ...", flush=True)
    rec_in, rec_out = ev_in.evaluate(run["prices"], run["groups"]), ev_out.evaluate(run["prices"], run["groups"])
    frames += [_frame(rec_in, scen_in, name, "in"), _frame(rec_out, scen_out, name, "out")]
    row.update({**_prefixed(run["target"], "target"), **_prefixed(summarize(rec_in), "in"),
                **_prefixed(summarize(rec_out), "out"),
                "tie breaks not optimistic": sum(r["tie_break"] != "optimistic" for r in rec_in + rec_out)})
    print(f"[{_now()}]     in-sample E[cost] {row['in E[cost]']:.2f}, out-of-sample E[cost] {row['out E[cost]']:.2f} DKK, "
          f"P(deficit) {row['out P(deficit)']:.2f}, P(cap exceeded) {row['out P(cap exceeded)']:.2f}, "
          f"P(IR violated) {row['out P(IR violated)']:.2f} out of sample", flush=True)
    return row


def _write(out_dir: Path, **tables) -> None:
    """Save every table as q3_<name>.csv in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"q3_{name}.csv", index=False, float_format="%.6g")
    print(f"\nSaved to {out_dir}")


# ======================================================================================================================
# Experiments
# ======================================================================================================================
def validate(com, out_dir: Path, time_limit: float = 300, threads=None, n_limit: int = 3) -> bool:
    """Validation checks of SDP. Returns True if all pass. Saves q3_size.csv (size per member type and per N)."""
    ok = []
    params = {"Threads": threads} if threads else None
    print(f"[{_now()}] 1. With the expected scenario only, SDP is the pricing problem DP of Question 2")
    for req in ("cap", "bb"):
        dp = PricingModel(com, req, time_limit=time_limit, gurobi_params=params).solve()
        sdp = StochasticPricingModel(com, [expected_scenario(com)], requirements=req, time_limit=time_limit,
                                     gurobi_params=params).solve()
        ok.append(_check(dp.feasible and sdp.feasible and abs(dp.objective - sdp.objective) < 1e-3,
                         f"DP^{req}: J^DP = {dp.objective:.4f} ({dp.status}), J^SDP = {sdp.objective:.4f} DKK "
                         f"({sdp.status}, {sdp.runtime:.0f} s)"))

    print(f"[{_now()}] 2. Limit case (contract only, as DP^cap solves to optimality): N = {n_limit} scenarios")
    base_cost = CommunityModel(com, "C").solve().cost["total"]
    copies = [Scenario(k, 1.0 / n_limit, expected_scenario(com).theta, expected_scenario(com).members)
              for k in range(n_limit)]
    exact = StochasticPricingModel(com, copies, requirements="cap", time_limit=time_limit, gurobi_params=params).solve()
    ok.append(_check(exact.feasible and abs(exact.objective - base_cost) < 1e-3,
                     f"{n_limit} identical scenarios with theta = 1: E[J] = {exact.objective:.4f} DKK ({exact.status}, "
                     f"{exact.runtime:.0f} s) against J^C = {base_cost:.4f} DKK"))
    near = draw_scenarios(com, n_limit, SEED_IN, spec=uncertainty_spec(com, profile=dict(kappa=1e6)))
    sto = StochasticPricingModel(com, near, requirements="cap", time_limit=time_limit, gurobi_params=params).solve()
    spread = max(abs(t - 1) for sc in near for t in sc.theta["profile"].values())
    ok.append(_check(sto.feasible and abs(sto.objective - base_cost) < 1e-2 * abs(base_cost),
                     f"theta within 1 +- {spread:.1e} (kappa = 1e6): E[J] = {sto.objective:.4f} DKK ({sto.status}, "
                     f"{sto.runtime:.0f} s, gap {sto.gap:.1e}) against J^C = {base_cost:.4f} DKK"))

    print(f"[{_now()}] 3. With N = 2 scenarios the reformulation is exact and the anticipated responses are best responses")
    scen = draw_scenarios(com, 2, SEED_IN)
    model = StochasticPricingModel(com, scen, requirements="bb", time_limit=time_limit, gurobi_params=params)
    r = model.solve()
    print(f"     {r.status}, {r.runtime:.0f} s")
    ok.append(_check(r.checks["strong duality residual [DKK]"] < 1e-5,
                     f"strong duality residual {r.checks['strong duality residual [DKK]']:.1e} DKK"))
    ok.append(_check(r.checks["complementarity residual"] < 1e-6 and r.checks["pairs at big-M"] == 0,
                     f"complementarity residual {r.checks['complementarity residual']:.1e}, "
                     f"{r.checks['pairs at big-M']} pairs at a generic big-M"))
    gap = model.verify_best_responses(r)
    ok.append(_check(gap < 1e-5, f"largest gap between anticipated and best-response cost {gap:.1e} DKK"))
    ev = Evaluator(com, scen).evaluate(r.prices)
    diff = max(a["cost"]["total"] - b["cost"]["total"] for a, b in zip(ev, r.records))
    ok.append(_check(diff < 1e-3, f"re-evaluating the prices in sample never costs more than the MILP anticipated "
                                  f"(largest difference {diff:.1e} DKK)"))

    print(f"[{_now()}] 4. Size of SDP as a function of N and of the members")
    rows = [{"member": mem.consumer_id, "type": mem.archetype, **kkt_size(mem)} for mem in com.members]
    per_member = pd.DataFrame(rows)
    for n in (1, 2):
        size = StochasticPricingModel(com, subset(scen, n), **COMMON, time_limit=1).size()
        rows.append({"member": f"model, N = {n}", **size})
    one, two = rows[-2], rows[-1]
    for k in ("variables", "binaries", "constraints"):
        print(f"     {k}: {two[k] - one[k]} per scenario (sum over the members "
              f"{int(per_member[k].sum())}), {2 * one[k] - two[k]} in the first stage")
    _write(out_dir, size=pd.DataFrame(rows))
    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    return all(ok)


def scenarios(com, out_dir: Path) -> pd.DataFrame:
    """Draw the in-sample (nested, seed SEED_IN, N up to max(N_STUDY)) and out-of-sample (SEED_OUT, N_OUT) scenarios and
    save them: q3_scenarios.json (hyper-parameters, seeds, theta of every member in every scenario), q3_scenarios.csv
    (theta and daily minimum of every member), and the figure q3_scenarios (daily reference energy of the community)."""
    spec = uncertainty_spec(com)
    scen_in, scen_out = draw_sets(com, spec=spec)
    rule = spec["profile"][com.members[0].consumer_id]
    data = {"quantity": "profile", "hyper-parameters": dict(lo=rule.lo, hi=rule.hi, mean=rule.mean, kappa=rule.kappa),
            "seed in-sample": SEED_IN, "seed out-of-sample": SEED_OUT, "nested in-sample sizes": list(N_STUDY),
            "in-sample": [{"id": s.id, "theta": s.theta["profile"]} for s in scen_in],
            "out-of-sample": [{"id": s.id, "theta": s.theta["profile"]} for s in scen_out]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "q3_scenarios.json").write_text(json.dumps(data, indent=1))
    rows = [{"sample": name, "scenario": s.id, "seed": s.seed, "member": m.consumer_id,
             "theta": s.theta["profile"][m.consumer_id], "daily minimum [kWh]": m.min_daily_energy_kWh}
            for name, ss in (("in", scen_in), ("out", scen_out)) for s in ss for m in s.members]
    table = pd.DataFrame(rows)
    _write(out_dir, scenarios=table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = _reference_energy(expected_scenario(com))
    fig, ax = plt.subplots(figsize=(6.5, 2.6), layout="constrained")
    ax.hist([_reference_energy(s) for s in scen_out], bins=20, color=LIGHT, edgecolor="white",
            label=f"out of sample ({len(scen_out)})")
    for s in scen_in:
        ax.axvline(_reference_energy(s), color=BLUE, lw=1, alpha=0.8)
    ax.plot([], [], color=BLUE, label=f"in sample ({len(scen_in)})")
    ax.axvline(base, color=INK, lw=2, ls="--", label=r"expected scenario ($\theta=1$)")
    ax.set_xlabel("Daily reference energy of the community [kWh]"); ax.set_ylabel("Scenarios")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out_dir / "q3_scenarios")
    return table


def exposure(com, out_dir: Path, time_limit: float = TIME_LIMIT, threads=None) -> pd.DataFrame:
    """The deterministic prices under uncertainty (suggested first step): the baseline DP and the dual prices lambda^C,
    both computed at theta = 1, evaluated on the out-of-sample scenarios. Saves q3_exposure.csv (one row per price
    vector), q3_exposure_scenarios.csv and the figure q3_exposure (budget, IR violation and exceedance against the
    community's reference energy)."""
    dp = baseline(com, out_dir, time_limit, threads)
    lam = {"prices": {"all": CommunityModel(com, "C").solve().price}, "groups": {m.consumer_id: "all" for m in com.members}}
    _, scen_out = draw_sets(com)
    ev_out, ev_det = _evaluator(com, scen_out), _evaluator(com, [expected_scenario(com)])
    rows, frames = [], []
    for name, run in (("DP", dp), ("lambda^C", lam)):
        print(f"[{_now()}] Evaluating {name} ...", flush=True)
        det, out = ev_det.evaluate(run["prices"], run["groups"]), ev_out.evaluate(run["prices"], run["groups"])
        frames.append(_frame(out, scen_out, name, "out"))
        rows.append({"prices": name, **_prefixed(summarize(det), "theta=1"), **_prefixed(summarize(out), "out")})
    table, per_scenario = pd.DataFrame(rows), pd.concat(frames)
    _write(out_dir, exposure=table, exposure_scenarios=per_scenario)
    print(table.set_index("prices").T.round(3).to_string())

    _plot_exposure(per_scenario, _reference_energy(expected_scenario(com)), out_dir / "q3_exposure")
    return table


def compare(com, out_dir: Path, n: int = N_IN, models=COMPARE, time_limit: float = TIME_LIMIT, threads=None,
            penalty=None, spec: dict | None = None, tag: str = "") -> pd.DataFrame:
    """The deterministic baseline and the stochastic models on the same N in-sample and N_OUT out-of-sample scenarios.
    For every model: status, size, solution time; the metrics targeted in its own MILP ('target'), re-evaluated on the
    in-sample set ('in') and on the out-of-sample set ('out'). Saves q3_compare<tag>.csv, q3_compare<tag>_scenarios.csv,
    q3_compare<tag>_prices.csv and the figure q3_compare<tag>."""
    scen_in, scen_out = draw_sets(com, n_in=n, spec=spec)
    dp = baseline(com, out_dir, time_limit, threads, penalty=penalty)
    ev_in, ev_out = _evaluator(com, scen_in, penalty), _evaluator(com, scen_out, penalty)
    det_target = summarize(_evaluator(com, [expected_scenario(com)], penalty).evaluate(dp["prices"], dp["groups"]))
    frames, prices = [], {f"DP [{g}]": x for g, x in dp["prices"].items()}
    rows = [_evaluate({**dp, "target": det_target}, ev_in, ev_out, scen_in, scen_out, frames)]
    start, fallback = _start(dp), None
    for name in models:
        run = _solve(com, out_dir, scen_in, name, VARIANTS[name], time_limit, threads, start=start, penalty=penalty,
                     fallback=fallback)
        rows.append(_evaluate(run, ev_in, ev_out, scen_in, scen_out, frames))
        if run["prices"] is not None:
            prices.update({f"{name} [{g}]": x for g, x in run["prices"].items()})
            if name == "SDP^E":     # the protective models start from SDP^E: its prices are often feasible for them,
                start, fallback = _start(run), run   # whereas the deterministic prices may exceed the cap
    table = pd.DataFrame(rows)
    _write(out_dir, **{f"compare{tag}": table, f"compare{tag}_scenarios": pd.concat(frames),
                       f"compare{tag}_prices": pd.DataFrame(prices).rename_axis("hour").reset_index()})
    cols = ["model", "status", "runtime [s]", "in E[cost]", "out E[cost]", "out q95 cost", "out CVaR0.9 cost",
            "out P(deficit)", "out P(IR violated)", "out P(cap exceeded)", "out E[penalty]"]
    print(table[[c for c in cols if c in table]].round(3).to_string(index=False))
    _plot_compare(pd.concat(frames), table, out_dir / f"q3_compare{tag}")
    return table


def nstudy(com, out_dir: Path, values=N_STUDY, model: str = "SDP^E", seeds=(SEED_IN,), time_limit: float = TIME_LIMIT,
           threads=None) -> pd.DataFrame:
    """One stochastic model (default SDP^E) for every N in `values`, on nested in-sample scenarios (the first N of one
    draw per seed; a second seed is a cross-validation) and the same out-of-sample set. Saves q3_nstudy.csv and the
    figure q3_nstudy (cost and violations in and out of sample against N; solution time and size against N)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dp = baseline(com, out_dir, time_limit, threads)
    _, scen_out = draw_sets(com)
    ev_out = _evaluator(com, scen_out)
    frames = []
    rows = [_evaluate(dp, _evaluator(com, [expected_scenario(com)]), ev_out, [expected_scenario(com)], scen_out, frames,
                      extra={"N": 0, "seed": None})]
    for seed in seeds:
        scen_all = draw_scenarios(com, max(values), seed)
        for n in values:
            scen_in = subset(scen_all, n)
            run = _solve(com, out_dir, scen_in, model, VARIANTS[model], time_limit, threads, start=_start(dp))
            rows.append(_evaluate(run, _evaluator(com, scen_in), ev_out, scen_in, scen_out, frames,
                                  label=f"{model}, N={n}", extra={"seed": seed}))
            pd.DataFrame(rows).to_csv(out_dir / "q3_nstudy.csv", index=False, float_format="%.6g")   # keep partial runs
    table = pd.DataFrame(rows)
    _write(out_dir, nstudy=table)
    _plot_nstudy(table, out_dir / "q3_nstudy")
    return table


def sweep(com, out_dir: Path, parameter: str = "margin", values=None, n: int = N_IN, time_limit: float = TIME_LIMIT,
          threads=None) -> pd.DataFrame:
    """The parameter that sets how much a model protects (SWEEPS): the safety margin B^min of the budget in SDP^margin
    (the default, see _margin_frontier), epsilon of the chance-constrained budget SDP^CCBB, epsilon of the
    chance-constrained cap, or the CVaR weight. DP, SDP^E and, for the budget, SDP^noDeficit are the references, on the
    same in-sample and out-of-sample scenarios. The values are solved in the order of SWEEPS, each starting from the
    previous solution (feasible for the next value). Saves q3_sweep_<name>.csv and the figure q3_sweep_<name>
    (expected cost, or expected surplus for the margin, against the protected risk)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model, kwname, default = SWEEPS[parameter]
    values = values or default
    protect = VARIANTS[model].get("protect", ())
    scen_in, scen_out = draw_sets(com, n_in=n)
    dp = baseline(com, out_dir, time_limit, threads)
    ev_in, ev_out = _evaluator(com, scen_in), _evaluator(com, scen_out)
    frames = []
    rows = [_evaluate(dp, ev_in, ev_out, scen_in, scen_out, frames, extra={kwname: None})]
    refs = ["SDP^E"] + (["SDP^noDeficit"] if "bb" in protect else [])
    start, previous = _start(dp), None
    if kwname == "bb_margin":
        for r in refs:                   # the references, cached from compare / earlier sweeps
            run = _solve(com, out_dir, scen_in, r, VARIANTS[r], time_limit, threads, start=start)
            if run["prices"] is not None:
                start = _start(run)
            rows.append(_evaluate(run, ev_in, ev_out, scen_in, scen_out, frames, extra={kwname: None}))
        return _margin_frontier(com, out_dir, parameter, values, scen_in, scen_out, ev_in, ev_out, frames, rows, dp,
                                time_limit, threads)
    swept = [(f"{model}, {kwname}={v:g}", {**VARIANTS[model], kwname: v}) for v in values]
    for name, kw in [(r, VARIANTS[r]) for r in refs] + swept:
        run =_solve(com, out_dir, scen_in, name, kw, time_limit, threads, start=start, fallback=previous)
        if run["prices"] is not None:
            start, previous = _start(run), run   # the next model starts from this solution
        rows.append(_evaluate(run, ev_in, ev_out, scen_in, scen_out, frames, extra={kwname: kw.get(kwname)}))
        pd.DataFrame(rows).to_csv(out_dir / f"q3_sweep_{parameter}.csv", index=False, float_format="%.6g")
    table = pd.DataFrame(rows)
    _write(out_dir, **{f"sweep_{parameter}": table})
    _plot_sweep(table, kwname, protect, out_dir / f"q3_sweep_{parameter}",
                y="E[surplus]" if kwname == "bb_margin" else "E[cost]")
    return table


def _margin_frontier(com, out_dir, parameter, values, scen_in, scen_out, ev_in, ev_out, frames, rows, dp, time_limit,
                     threads) -> pd.DataFrame:
    """Sweep of the safety margin B^min of the budget (B_s >= B^min in every in-sample scenario, the variant
    SDP^noDef_{B^min} of the report): SDP^margin is solved once as a MILP at the largest margin (starting from
    lambda^C, which keeps a large surplus in every scenario), then its response pattern is fixed and every margin is a
    linear program that minimizes the expected surplus (StochasticPricingModel.resolve_margin). Every point has the
    same dispatch and only the prices, hence the surplus, change with B^min. The frontier is cached like every other
    model (one file in q3_runs/ for all the margins): the MILP stops at its time limit, and another stopping point can
    have another response pattern, hence another surplus."""
    values = sorted(values, reverse=True)
    path = _run_file(out_dir, "SDP^margin frontier", {**VARIANTS["SDP^margin"], "margins": list(values)}, scen_in,
                     None, time_limit, threads)
    if path.exists():
        runs = json.loads(path.read_text())["runs"]
        for run in runs:
            run["prices"] = {g: np.array(x) for g, x in run["prices"].items()} if run["prices"] else None
        print(f"[{_now()}] SDP^margin frontier on {len(scen_in)} scenario(s): read from {path.name}", flush=True)
    else:
        runs = _solve_frontier(com, scen_in, values, time_limit, threads)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"runs": [{**run, "prices": {g: x.tolist() for g, x in run["prices"].items()}
                                              if run["prices"] else None} for run in runs]}, indent=1, default=float))
    for v, run in zip(values, runs):
        rows.append(_evaluate(run, ev_in, ev_out, scen_in, scen_out, frames, extra={"bb_margin": v}))
    table = pd.DataFrame(rows)
    _write(out_dir, **{f"sweep_{parameter}": table})
    _plot_sweep(table, "bb_margin", ("bb",), out_dir / f"q3_sweep_{parameter}", y="E[surplus]")
    return table


def _solve_frontier(com, scen_in, values, time_limit, threads) -> list[dict]:
    """Solve SDP^margin as a MILP at the largest margin values[0], then one LP per margin with its response pattern
    fixed (StochasticPricingModel.resolve_margin). One run dict per margin, as returned by _solve."""
    kw = {**COMMON, **VARIANTS["SDP^margin"], "bb_margin": values[0]}
    print(f"[{_now()}] Solving SDP^margin, bb_margin={values[0]:g} on {len(scen_in)} scenario(s) "
          f"(limit {time_limit:g} s), then one LP per margin ...", flush=True)
    model = StochasticPricingModel(com, scen_in, time_limit=time_limit, gurobi_params=_params(threads),
                                   start_prices=CommunityModel(com, "C").solve().price, **kw)
    size = model.size()
    first = model.solve(complete_start=COMPLETE_START)
    print(f"[{_now()}]     {first.status}, {first.runtime:.0f} s, gap {first.gap}; {first.checks.get('surplus stage')}",
          flush=True)
    runs = []
    for v in values:
        r = first if v == values[0] else model.resolve_margin(first, v, size)
        runs.append({"name": f"SDP^margin, bb_margin={v:g}", "groups": model.group,
                     "prices": r.prices if r.feasible else None, "target": summarize(r.records) if r.feasible else None,
                     "row": {"model": f"SDP^margin, bb_margin={v:g}", "variant": model.variant, "N": len(scen_in),
                             "status": r.status, "gap": first.gap, "runtime [s]": r.runtime,
                             "objective": first.objective,
                             "surplus stage": r.checks.get("surplus stage") if r.feasible else None,
                             **{f"size {k}": val for k, val in size.items()}}})
    return runs


def conditions(com, out_dir: Path, model: str = "SDP^CC", n: int = 5, penalties=PENALTIES, uncertainty=UNCERTAINTY,
               time_limit: float = TIME_LIMIT, threads=None) -> pd.DataFrame:
    """Baseline DP, SDP^E and one protective model for every penalty level and level of uncertainty (same seeds in
    every cell). Reports the value of the stochastic solution out of sample, VSS = E[cost of DP] - E[cost of model],
    and the violations. Saves q3_conditions.csv and the figure q3_conditions."""
    rows = []
    for alpha in penalties:
        for level, kw in uncertainty.items():
            print(f"\n[{_now()}] === penalty {alpha:g} DKK/kWh, uncertainty {level} ===")
            spec = uncertainty_spec(com, profile=kw)
            tag = f"_alpha{alpha:g}_{level.split()[0]}"
            table = compare(com, out_dir, n=n, models=("SDP^E", model), time_limit=time_limit, threads=threads,
                            penalty=alpha, spec=spec, tag=tag)
            dp_cost = table.loc[table["model"] == "DP", "out E[cost]"].iloc[0]
            for _, r in table.iterrows():
                cost = r.get("out E[cost]", np.nan)
                rows.append({"penalty": alpha, "uncertainty": level, "model": r["model"], "status": r.get("status"),
                             "out E[cost]": cost, "VSS": dp_cost - cost,
                             **{k: r.get(f"out {k}", np.nan) for k in ("CVaR0.9 cost", "E[penalty]", "P(deficit)",
                                                                        "P(IR violated)", "P(cap exceeded)",
                                                                        "P(any violation)")}})
    table = pd.DataFrame(rows)
    _write(out_dir, conditions=table)
    print(table.round(3).to_string(index=False))
    _plot_conditions(table, out_dir / "q3_conditions")
    return table


# ======================================================================================================================
# Figures
# ======================================================================================================================
#: Names and colours of the Q3 models in the figures, in the notation of the report (src/plotstyle.py: one colour per
#: model in the whole report; DP of Q3 is DP^BB of Q2, so it keeps its orange).
LABEL = {"DP": r"$\mathcal{DP}$", "SDP^E": r"$\mathcal{SDP}^{E}$", "SDP^CVaR": r"$\mathcal{SDP}^{\mathrm{CVaR}}$",
         "SDP^CC": r"$\mathcal{SDP}^{\mathrm{CC}}$", "SDP^noDeficit": r"$\mathcal{SDP}^{\mathrm{noDef}}$",
         "lambda^C": r"$\lambda_t$ of $\mathcal{C}$"}
MODEL_COLOR = {"DP": COLOR["DP^BB"], "SDP^E": "#56b4e9", "SDP^CVaR": INK, "SDP^CC": "#56b4e9",
               "SDP^noDeficit": "#b89b00", "lambda^C": COLOR["C"]}


def _plot_exposure(per_scenario: pd.DataFrame, base: float, path: Path) -> None:
    """q3_exposure: budget, IR violation and energy above the cap of the deterministic prices on every out-of-sample
    scenario, against the community's daily reference energy (expected scenario shaded). Drawn at its size in the
    report (0.75 of the text width)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = per_scenario[per_scenario["model"] == "DP"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(0.75 * TEXT_WIDTH_IN, 4.2), layout="constrained")
        for ax, col, label in zip(axes, ("surplus [DKK]", "IR violation [DKK]", "exceedance [kWh]"),
                                  ("Budget $B_s$\n[DKK/day]", "IR violation\n[DKK/day]", "Above cap $X_s$\n[kWh]")):
            ax.axvline(base, color=LIGHT, lw=5, zorder=0)
            ax.axhline(0, color=INK, lw=0.8)
            ax.scatter(d["reference energy [kWh]"], d[col], s=10, color=MODEL_COLOR["DP"])
            ax.set_ylabel(label); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        axes[-1].set_xlabel("Daily reference energy of the community [kWh]")
        save(fig, path)


def _plot_compare(frames: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    """q3_compare: out-of-sample cost distribution of every model (box: quartiles, whiskers 5-95 %) with its in- and
    out-of-sample means (left); share of out-of-sample scenarios with a budget deficit (filled) and a cap exceedance
    (hatched), with the in-sample shares as marks (right). SDP^CC is left out when it returned the prices of SDP^E.
    IR is not shown: it is violated in every scenario under every uniform price (Question 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    t = table.set_index("model")
    same_as_E = ("SDP^CC" in t.index and "SDP^E" in t.index
                 and abs(t.loc["SDP^CC", "out E[cost]"] - t.loc["SDP^E", "out E[cost]"]) < 1e-6)
    names = [m for m in table["model"] if m in set(frames["model"]) and not (m == "SDP^CC" and same_as_E)]
    labels = [LABEL.get(m, m) + ("\n(= CC)" if m == "SDP^E" and same_as_E else "") for m in names]
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(0.95 * TEXT_WIDTH_IN, 2.9), layout="constrained",
                                          width_ratios=(1.15, 1))
        out = [frames[(frames["model"] == m) & (frames["sample"] == "out")]["total [DKK]"] for m in names]
        bp = left.boxplot(out, whis=(5, 95), showfliers=True, patch_artist=True, widths=0.55,
                          medianprops=dict(color=INK), flierprops=dict(ms=2.5, mec=GREY))
        for box, m in zip(bp["boxes"], names):
            box.set_facecolor(MODEL_COLOR.get(m, GREY)); box.set_alpha(0.35)
        x = np.arange(1, len(names) + 1)
        left.scatter(x, [t.loc[m, "in E[cost]"] for m in names], marker="D", s=22, facecolors="white", edgecolors=INK,
                     zorder=3, label="mean, in sample")
        left.scatter(x, [o.mean() for o in out], marker="o", s=22, color=INK, zorder=3, label="mean, out of sample")
        left.set_xticks(x, labels)
        left.set_ylabel("Community cost [DKK/day]"); left.legend(frameon=False, loc="upper right")
        left.grid(axis="y", color=GRID, lw=0.6); left.set_axisbelow(True)
        w = 0.36
        for k, (col, hatch) in enumerate((("P(deficit)", None), ("P(cap exceeded)", "////"))):
            pos = np.arange(len(names)) + (k - 0.5) * w
            right.bar(pos, [t.loc[m, f"out {col}"] for m in names], w, color=[MODEL_COLOR.get(m, GREY) for m in names],
                      alpha=0.85 if hatch is None else 0.35, hatch=hatch, edgecolor=INK, lw=0.5)
            right.scatter(pos, [t.loc[m, f"in {col}"] for m in names], marker="_", s=110, color=INK, zorder=3)
        right.set_xticks(range(len(names)), labels); right.set_ylim(0, 1.0)
        right.set_ylabel("Share of out-of-sample days"); right.grid(axis="y", color=GRID, lw=0.6); right.set_axisbelow(True)
        right.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, lw=0.5, label="budget deficit"),
                              Patch(facecolor="white", edgecolor=INK, lw=0.5, hatch="////", label="cap exceeded"),
                              Line2D([], [], color=INK, marker="_", ls="none", ms=10, label="in sample")],
                     frameon=False, loc="upper right")
        save(fig, path)


def _plot_nstudy(table: pd.DataFrame, path: Path) -> None:
    """q3_nstudy, against N: expected cost (left); share of days with a budget deficit and with a cap exceedance
    (middle); solution time, hollow when the MILP stopped at its time limit, labelled with its gap (right). Out of
    sample solid, in sample dashed (Week 12 convention); the deterministic baseline in grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = table[(table["N"] > 0) & table["out E[cost]"].notna()] if "out E[cost]" in table else table.iloc[0:0]
    dp = table[table["model"] == "DP"].iloc[0]
    col = MODEL_COLOR["SDP^E"]
    with plt.rc_context(STYLE):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.5), layout="constrained")
        for seed, s in t.groupby("seed"):
            first = seed == t["seed"].min()
            a.plot(s["N"], s["out E[cost]"], marker="o", ms=4, color=col, label="out of sample" if first else None)
            a.plot(s["N"], s["in E[cost]"], marker="D", ms=4, color=col, ls="--", mfc="white", label="in sample" if first else None)
            b.plot(s["N"], s["out P(deficit)"], marker="o", ms=4, color=col, label="deficit" if first else None)
            b.plot(s["N"], s["in P(deficit)"], marker="D", ms=4, color=col, ls="--", mfc="white")
            b.plot(s["N"], s["out P(cap exceeded)"], marker="s", ms=4, color=INK, label="cap exceeded" if first else None)
            c.plot(s["N"], s["runtime [s]"], color=INK, lw=1)
            for _, r in s.iterrows():
                limited = str(r["status"]).startswith("time")
                c.scatter(r["N"], r["runtime [s]"], marker="s", s=28, color=INK, facecolors="white" if limited else INK, zorder=3)
                if limited and pd.notna(r.get("gap")):
                    below = r["N"] in (2, 5)
                    c.annotate(f"{100 * float(r['gap']):.2g} %", (r["N"], r["runtime [s]"]), fontsize=8,
                               ha="right" if r["N"] == 2 else "center", xytext=(4 if r["N"] == 2 else 0, -13 if below else 6),
                               textcoords="offset points")
        a.axhline(dp["out E[cost]"], color=GREY, ls=":", lw=1.2, label=r"$\mathcal{DP}$, out of sample")
        b.axhline(dp["out P(deficit)"], color=GREY, ls=":", lw=1.2)
        a.set_ylabel("Expected cost [DKK/day]"); b.set_ylabel("Share of days"); b.set_ylim(-0.03, 1.03)
        c.set_ylabel("Solution time [s]"); c.set_yscale("log"); c.set_ylim(5, 3000)
        for ax in (a, b, c):
            ax.set_xticks(sorted(t["N"].unique()))
            ax.set_xlabel("In-sample scenarios $N$"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=col, marker="o", ms=4, label=r"$\mathcal{SDP}^{E}$: cost, deficit"),
                   Line2D([], [], color=INK, marker="s", ms=4, label="cap exceeded"),
                   Line2D([], [], color=GREY, label="out of sample"),
                   Line2D([], [], color=GREY, ls="--", label="in sample"),
                   Line2D([], [], color=GREY, ls=":", lw=1.2, label=r"$\mathcal{DP}$, out of sample")]
        fig.legend(handles=handles, frameon=False, loc="outside lower center", ncol=3)
        save(fig, path)


def _plot_sweep(table: pd.DataFrame, parameter: str, protect, path: Path, y: str = "E[cost]") -> None:
    """Trade-off: expected cost against the protected risk (share of scenarios violating the protected property, or
    CVaR of the cost), in sample (diamonds) and out of sample (circles), labelled with the parameter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    risk = {"cap": "P(cap exceeded)", "bb": "P(deficit)", "ir": "P(IR violated)"}
    x = "CVaR0.9 cost" if parameter == "cvar_weight" else (risk[protect[0]] if len(protect) == 1 else "P(any violation)")
    t = table[table["out E[cost]"].notna()] if "out E[cost]" in table else table.iloc[0:0]
    fig, ax = plt.subplots(figsize=(6.0, 3.6), layout="constrained")
    s = t[t[parameter].notna()]
    ax.plot(s[f"in {x}"], s[f"in {y}"], marker="D", color=RED, label="in sample")
    ax.plot(s[f"out {x}"], s[f"out {y}"], marker="o", color=BLUE, label="out of sample")
    for _, r in s.iterrows():
        ax.annotate(f"{r[parameter]:g}", (r[f"out {x}"], r[f"out {y}"]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    for name, marker in (("DP", "X"), ("SDP^E", "P"), ("SDP^noDeficit", "s")):
        if name in set(t["model"]):
            r = t[t["model"] == name].iloc[0]
            ax.scatter(r[f"out {x}"], r[f"out {y}"], marker=marker, s=60, color=INK, zorder=3, label=f"{name}, out of sample")
    ax.set_xlabel(f"{x} [DKK]" if "cost" in x else f"{x} (share of scenarios)"); ax.set_ylabel({"E[cost]": "Expected community cost [DKK]", "E[surplus]": "Expected surplus kept by the manager [DKK]"}.get(y, y))
    ax.grid(color="#e1e0dc", lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
    save(fig, path)


def _plot_conditions(table: pd.DataFrame, path: Path) -> None:
    """Value of the stochastic solution (top) and the share of scenarios with a cap exceedance (bars) and with a budget
    deficit (markers) (bottom), for every model, penalty level and level of uncertainty, out of sample. IR is left out
    of the bottom panel: with one price per hour it is violated in (almost) every scenario (Question 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = table[["penalty", "uncertainty"]].drop_duplicates().values.tolist()
    models = [m for m in table["model"].unique() if m != "DP"]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 4.6), layout="constrained")
    width = 0.8 / (len(models) + 1)
    for k, m in enumerate(["DP"] + models):
        color = (GREY, BLUE, RED, GREEN)[k % 4]
        vals = [table[(table["penalty"] == a) & (table["uncertainty"] == u) & (table["model"] == m)] for a, u in cells]
        pos = np.arange(len(cells)) + (k - len(models) / 2) * width
        if m != "DP":
            top.bar(pos, [v["VSS"].iloc[0] if len(v) else np.nan for v in vals], width, color=color, label=m)
        bottom.bar(pos, [v["P(cap exceeded)"].iloc[0] if len(v) else np.nan for v in vals], width, color=color, label=m)
        bottom.scatter(pos, [v["P(deficit)"].iloc[0] if len(v) else np.nan for v in vals], marker="_", s=150, color=INK,
                       zorder=3, label="budget deficit" if k == 0 else None)
    top.axhline(0, color=INK, lw=0.8)
    top.set_ylabel("VSS out of sample [DKK]"); bottom.set_ylabel("Share of scenarios\nwith cap exceeded"); bottom.set_ylim(0, 1.05)
    bottom.set_xticks(range(len(cells)), [f"alpha = {a:g}\n{u}" for a, u in cells], fontsize=8)
    top.legend(frameon=False, fontsize=8)
    bottom.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    for ax in (top, bottom):
        ax.grid(axis="y", color="#e1e0dc", lw=0.8); ax.set_axisbelow(True)
    save(fig, path)
