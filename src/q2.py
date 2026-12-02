"""Question 2: validation, base case and sensitivity of the pricing problem DP.

    python main.py --q2 validate      DP^cap against the central dispatch C (equivalence with the duals of C)
    python main.py --q2 steps         the three steps cap -> + budget balance -> + individual rationality, with the
                                      ways out of infeasibility (soft IR, price groups); CSV and figures in results/
    python main.py --q2 indifference  the member-hours where the best response at lambda^C is not unique, and the
                                      import if every member broke its ties against the manager (hour by hour, and
                                      jointly over the day)
    python main.py --q2 sensitivity   the three steps along the tightness of the cap, three runs combined (CSV and
                                      figure in results/)
    python main.py --q2 discount      the three steps along the tariff discount beta, three runs combined (CSV, figure
                                      and the table of the report in results/)
    python main.py --q2 infeasibility try to prove that one price per hour cannot meet BB and IR (long run)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import CommunityModel
from src.pricing import PricingModel, best_response, pessimistic_import, tie_readings


def _check(ok: bool, text: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    return bool(ok)


def validate(com, time_limit: float = 300) -> bool:
    """Validation checks of DP^cap. Returns True if all pass."""
    C = CommunityModel(com, "C").solve()
    ok = []
    print("1. DP^cap (no warm start, no welfare bound) reaches the welfare of C")
    dp = PricingModel(com, "cap", warm_start=False, welfare_bound=False, time_limit=time_limit)
    r = dp.solve()
    print(f"     size: {dp.size()}, solved in {r.runtime:.1f} s, status {r.status}")
    ok.append(_check(r.feasible and abs(r.objective - C.cost["total"]) < 1e-4,
                     f"J^DP = {r.objective:.4f} DKK, J^C = {C.cost['total']:.4f} DKK"))
    print("2. The reformulation is exact at the solution")
    ok.append(_check(r.checks["strong duality residual [DKK]"] < 1e-6,
                     f"strong duality residual {r.checks['strong duality residual [DKK]']:.1e} DKK"))
    ok.append(_check(r.checks["complementarity residual"] < 1e-6 and r.checks["pairs at big-M"] == 0,
                     f"complementarity residual {r.checks['complementarity residual']:.1e}, "
                     f"{r.checks['pairs at big-M']} pairs at a generic big-M"))
    gaps = dp.verify_best_responses(r)
    ok.append(_check(max(abs(v) for v in gaps.values()) < 1e-5,
                     f"every anticipated schedule is optimal in the member's own LP (largest gap "
                     f"{max(abs(v) for v in gaps.values()):.1e} DKK)"))
    print("3. The dual prices of C are optimal prices of DP^cap")
    gaps_C = {m.consumer_id: C.member_cost[m.consumer_id] - best_response(m, C.price)["cost"] for m in com.members}
    ok.append(_check(max(abs(v) for v in gaps_C.values()) < 1e-5,
                     "at x = lambda^C the schedule of C is a best response of every member (largest gap "
                     f"{max(abs(v) for v in gaps_C.values()):.1e} DKK)"))
    print(f"     prices are not unique: budget {r.surplus:.2f} DKK at the MILP's prices, "
          f"{C.surplus:.2f} DKK at lambda^C, same welfare")
    print("4. The same model with SOS1 constraints instead of big-M (informative)")
    sos = PricingModel(com, "cap", warm_start=False, welfare_bound=False, time_limit=time_limit,
                       complementarity="sos1").solve()
    gap = "none (no feasible point)" if sos.gap is None or not sos.feasible else f"{100 * sos.gap:.0f} %"
    print(f"     SOS1: status {sos.status} after {sos.runtime:.0f} s, gap {gap}; big-M: status {r.status} "
          f"in {r.runtime:.1f} s")
    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    return all(ok)


# ----------------------------------------------------------------------------------------------------- metrics
# The metrics of Question 2, with their reference and point of view (report, Table tab:DP_metrics):
#   loss vs C [DKK]        J^DP - J^C                      community, reference C, + = efficiency lost to a requirement
#   share of V^C [%]       (J^R - J^DP) / (J^R - J^C)      community, references R and C, 100 % = all the value of C
#   above cap X [kWh]      sum_t max(0, P_imp_t - cap_t)   DSO, reference 0
#   budget B [DKK]         sum_i Pi_i - D                  manager, reference 0 (balanced), + = surplus kept
#   worse off than R / I   members with J_i^DP > J_i^R / J_i^I                              members
#   IR violation [DKK]     sum_i s_i (soft variants)       members, reference 0: what would have to be given up
#   blocking members       members with s_i > 0
def _metrics(r, dp, R, I, C) -> dict:
    """One row of results for a solved variant r of DP (only the status if no solution was found)."""
    row = {"status": r.status, "time [s]": round(r.runtime, 1), "gap": r.gap}
    if not r.feasible:
        return row
    worse_R = [c for c in r.member_cost if r.member_cost[c] > R.member_cost[c] + 1e-4]
    worse_I = [c for c in r.member_cost if r.member_cost[c] > I.member_cost[c] + 1e-4]
    V_C = R.cost["total"] - C.cost["total"]
    row.update({
        "J [DKK]": r.cost["total"],
        "loss vs C [DKK]": r.cost["total"] - C.cost["total"],
        "share of V^C [%]": 100 * (R.cost["total"] - r.cost["total"]) / V_C if V_C > 1e-9 else None,  # only if C gains
        "above cap X [kWh]": float(np.maximum(0.0, r.P_imp - dp.cap).sum()),
        "budget B [DKK]": r.surplus,
        "worse off than R": len(worse_R), "worse off than I": len(worse_I),
        "IR violation [DKK]": sum(r.ir_slack.values()) if r.ir_slack else (0.0 if dp.requirements == "bb_ir" else None),
        "blocking members": " ".join(c for c, v in r.ir_slack.items() if v > 1e-2) if r.ir_slack else "",  # 0.01 DKK: above the refinement tolerance
    })
    return row


def _member_table(com, results: dict, R, I, C) -> pd.DataFrame:
    """Gain of every member against R (DKK) under I, under the dual settlement of C and in each solved variant."""
    table = pd.DataFrame({"type": {m.consumer_id: m.archetype for m in com.members},
                          "I": {c: R.member_cost[c] - I.member_cost[c] for c in R.member_cost},
                          "C (dual price)": {c: R.member_cost[c] - C.member_cost[c] for c in R.member_cost}})
    for name, r in results.items():
        if r is not None and r.feasible:
            table[name] = {c: R.member_cost[c] - r.member_cost[c] for c in r.member_cost}
    return table


#: The variants of the three-step study: (name, PricingModel options, refine options or None).
#: A refined variant keeps the welfare (and IR violation) of the first solve and then chooses, among the equally good
#: solutions, the fairest split (max-min gain) and the prices closest to lambda^C (see PricingModel.refine).
STEP_VARIANTS = [
    ("DP^cap", dict(requirements="cap"), None),
    ("DP^BB", dict(requirements="bb"), dict(fairness=False, regularize=True)),
    ("DP^BB,IR", dict(requirements="bb_ir"), None),
    ("DP^BB,IR,soft", dict(requirements="bb_ir", ir_soft=True), None),
    ("DP^BB,IR,asset", dict(requirements="bb_ir", price_groups="asset", ir_soft=True), dict(fairness=True, regularize=True)),
    ("DP^BB,IR,member", dict(requirements="bb_ir", price_groups="member", ir_soft=True), dict(fairness=True, regularize=True)),
    # stricter benchmark: the better of R and I for every member
    ("DP^BB,IR(RI),soft", dict(requirements="bb_ir", ir_soft=True, ir_benchmark="RI"), None),
    ("DP^BB,IR(RI),asset", dict(requirements="bb_ir", price_groups="asset", ir_soft=True, ir_benchmark="RI"),
     dict(fairness=True, regularize=True)),
    ("DP^BB,IR(RI),member", dict(requirements="bb_ir", price_groups="member", ir_soft=True, ir_benchmark="RI"),
     dict(fairness=True, regularize=True)),
]
SENSITIVITY_VARIANTS = ("DP^BB", "DP^BB,IR,soft", "DP^BB,IR,asset")
#: The price schemes whose exposure to the members' ties is measured in steps() (q2_exposure.csv).
EXPOSURE_VARIANTS = ("DP^cap", "DP^BB,reg", "DP^BB,IR,soft", "DP^BB,IR,asset,fair,reg", "DP^BB,IR,member,fair,reg")


def _meter_price(P_imp, P_exp, p_imp, p_exp) -> np.ndarray:
    """Marginal price of the meter in each hour: the discounted import price when the community imports (or does not
    exchange), the discounted export price when it exports (DKK/kWh)."""
    return np.where(np.asarray(P_imp) >= np.asarray(P_exp) - 1e-9, p_imp, p_exp)


def congestion_split(q: dict, prices: dict, P_imp, P_exp, p_imp, p_exp) -> dict[str, float]:
    """Congestion part of every member's payment (DKK): sum_t (x_it - m_t) q_it, with m_t the meter price.

    The payment Pi_i = sum_t x_it q_it splits into an energy part at the meter price, sum_t m_t q_it, and this
    congestion part. Positive: the member pays for congestion; negative: it is paid (for flexibility, or as a refund).
    Summed over the members it equals the manager's surplus B (plus the penalty paid above the cap)."""
    m = _meter_price(P_imp, P_exp, p_imp, p_exp)
    return {cid: float((np.asarray(prices[cid]) - m) @ np.asarray(q[cid])) for cid in q}


def contract_facts(com, C, meter) -> dict[str, float]:
    """What the dual settlement of C leaves to share, and where a uniform price can hand it back (LP of C only).

    C is a solved model C and meter the (unsolved) CommunityModel of C with the same contract terms. Returns the
    highest internal price lambda^C of the day (DKK/kWh); the load the stiffest class (slope class 4) gives up in C,
    sum_t d^-_it over the day (kWh); the export margin sum_t (xbar - lambda_t) P^exp_t, the most a uniform price can
    hand back in the export hours, where no member reacts, with xbar = max_t p_imp_t + alpha the price bound of
    PricingModel (DKK); and the rent B of C (DKK)."""
    P_exp = np.maximum(0.0, C.feeder_import - sum(s["q"] for s in C.schedule.values()))
    x_hi = meter.p_imp.max() + meter.alpha
    stiff = [m.consumer_id for m in com.members if m.slope_class == 4]
    return {"max lambda^C [DKK/kWh]": float(np.max(C.price)),
            "L4 load reduced in C [kWh]": float(sum(C.schedule[c]["d_minus"].sum() for c in stiff)),
            "export margin [DKK]": float((x_hi - C.price) @ P_exp),
            "rent of C [DKK]": float(C.surplus)}


#: Price schemes tested for the dispatch of C (fix_dispatch: an LP in the prices and the duals).
FIXED_DISPATCH_CHECKS = (("BB, one price", dict(requirements="bb")),
                         ("BB and IR, one price", dict(requirements="bb_ir")),
                         ("BB and IR, per asset class", dict(requirements="bb_ir", price_groups="asset")),
                         ("BB and IR, per member", dict(requirements="bb_ir", price_groups="member")))


def facts(com, R, I, C, meter, results: dict, params=None) -> dict:
    """The numbers of the base-case text that combine several models (saved by steps() to q2_facts.json).

    room for IR      sum_i J^bench_i - J^{DP^BB}: what the members could gain together under budget balance, against R
                     and against min(R, I); if it is negative no prices can satisfy IR (DKK)
    equal refund     the rent of C returned in equal shares on top of the dual price: the share (DKK), how many members
                     are still worse off than in R, and the worst of them with its loss (DKK)
    sustainable      whether some prices of the scheme make the dispatch of C a best response of every member and meet
                     the requirements (PricingModel with fix_dispatch=C, an LP); if not, the scheme costs welfare
    and contract_facts() of the base case."""
    out = dict(contract_facts(com, C, meter))
    bb = results.get("DP^BB")
    if bb is not None and bb.feasible:
        out["room for IR against R [DKK]"] = R.cost["total"] - bb.cost["total"]
        out["room for IR against min(R, I) [DKK]"] = (sum(min(R.member_cost[c], I.member_cost[c]) for c in R.member_cost)
                                                      - bb.cost["total"])
    share = C.surplus / len(com.members)
    loss = {c: C.member_cost[c] - share - R.member_cost[c] for c in R.member_cost}       # > 0: worse off than in R
    worst = max(loss, key=loss.get)
    out.update({"equal refund [DKK per member]": share,
                "worse off than R after the equal refund": sum(v > 1e-4 for v in loss.values()),
                "largest loss after the equal refund": f"{worst} {loss[worst]:.2f} DKK"})
    for label, kw in FIXED_DISPATCH_CHECKS:
        r = PricingModel(com, fix_dispatch=C, time_limit=120, gurobi_params=params, **kw).solve()
        out[f"dispatch of C sustainable: {label}"] = bool(r.feasible)
    return out


def steps(com, out_dir: Path, time_limit: float = 300, refine_time_limit: float = 150, variants: list | None = None,
          threads: int | None = None) -> pd.DataFrame:
    """The three steps of the pricing study on the base case (cap -> + BB -> + IR), the ways out of infeasibility, and
    the stricter IR benchmark RI. Saves q2_steps.csv (one row per variant), q2_members.csv (gain of every member),
    q2_prices.csv (posted prices), q2_congestion.csv (congestion part of every payment), q2_exposure.csv (exposure to
    the members' ties), q2_facts.json (see facts()) and the figures q2_prices and q2_members (PNG and PDF) in out_dir."""
    R, I, C = (CommunityModel(com, m).solve() for m in ("R", "I", "C"))
    meter = CommunityModel(com, "C")                       # discounted meter prices of the contract
    params = {"Threads": threads} if threads else None
    results, rows, start = {}, [], None
    for name, kw, refine in (variants or STEP_VARIANTS):
        print(f"Solving {name} ...", flush=True)
        dp = PricingModel(com, time_limit=time_limit, start_prices=start, gurobi_params=params, **kw)
        r = results[name] = dp.solve()
        if name == "DP^BB" and r.feasible:
            start = r.prices["all"]                      # warm start of the uniform IR variants
        rows.append({"variant": name, **_metrics(r, dp, R, I, C)})
        print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        if refine and r.feasible:
            refined = dp.refine(r, time_limit=refine_time_limit, **refine)
            rname = name + (",fair" if refine.get("fairness") else "") + (",reg" if refine.get("regularize") else "")
            results[rname] = refined
            rows.append({"variant": rname, **_metrics(refined, dp, R, I, C)})
            print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    table = pd.DataFrame(rows).set_index("variant")
    members = _member_table(com, results, R, I, C)

    # who pays for congestion: the dual price of C and every solved variant
    C_q = {cid: s["q"] for cid, s in C.schedule.items()}
    C_P_exp = C.feeder_import - sum(C_q.values())
    congestion = {"C (dual price)": congestion_split(C_q, {cid: C.price for cid in C_q}, C.feeder_import, C_P_exp,
                                                     meter.p_imp, meter.p_exp)}
    for n, r in results.items():
        if r.feasible:
            congestion[n] = congestion_split(r.q, r.member_price, r.P_imp, r.P_exp, meter.p_imp, meter.p_exp)
    congestion = pd.DataFrame(congestion)
    congestion.insert(0, "type", {m.consumer_id: m.archetype for m in com.members})

    prices = pd.DataFrame({"lambda^C": C.price, "p_imp discounted": meter.p_imp, "p_exp discounted": meter.p_exp,
                           **{f"{n} [{g}]": x for n, r in results.items() if r.feasible for g, x in r.prices.items()
                              if g == "all" or "asset" in n}})
    prices.index.name = "hour"

    # exposure to the members' ties: the anticipated dispatch against the joint optimistic and adverse readings
    capped = np.where(C.feeder_import >= C.cap - 1e-6)[0]
    schemes = {"C (dual price)": {cid: C.price for cid in C_q},
               **{n: r.member_price for n, r in results.items() if r.feasible and n in EXPOSURE_VARIANTS}}
    exposure = {}
    for n, member_price in schemes.items():
        readings = tie_readings(com, member_price, meter.p_imp, meter.p_exp, meter.alpha, C.cap, hours=capped)
        opt, adv = readings["optimistic"], readings["adverse"]
        exposure[n] = {"X optimistic [kWh]": opt["above cap X [kWh]"], "X adverse [kWh]": adv["above cap X [kWh]"],
                       "hours above cap, adverse": adv["hours above cap"], "penalty adverse [DKK]": adv["penalty [DKK]"],
                       "extra community cost, adverse [DKK]": adv["community cost J [DKK]"] - opt["community cost J [DKK]"]}
    exposure = pd.DataFrame(exposure).T
    exposure.index.name = "prices"
    base_facts = facts(com, R, I, C, meter, results, params)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "q2_facts.json").write_text(json.dumps(base_facts, indent=1, default=float), encoding="utf-8")
    table.round(4).to_csv(out_dir / "q2_steps.csv")
    members.round(3).to_csv(out_dir / "q2_members.csv")
    prices.round(4).to_csv(out_dir / "q2_prices.csv")
    congestion.round(3).to_csv(out_dir / "q2_congestion.csv")
    exposure.round(3).to_csv(out_dir / "q2_exposure.csv")
    _plot_prices(prices, C, out_dir)
    _plot_members(com, members, out_dir)
    print("\nThree steps\n", table.round(3).to_string(), "\n\nGain of each member against R [DKK]\n",
          members.round(2).to_string(), "\n\nCongestion part of each payment [DKK]\n", congestion.round(2).to_string(),
          "\n\nExposure to the members' ties (joint readings over the day)\n", exposure.round(2).to_string(),
          "\n\nFacts of the base case (q2_facts.json)\n", json.dumps(base_facts, indent=1, default=float), sep="")
    print(f"\nSaved to {out_dir}")
    return table


CAP_FACTORS = (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0)   # f in cap = f E^R / 24 (base 1.3)
DISCOUNTS = (0.4, 0.5, 0.6, 0.7, 0.75, 0.85, 0.95)                      # beta^DSO (base 0.75)


def sensitivity(com, out_dir: Path, values=CAP_FACTORS, dimension: str = "cap", time_limit: float = 240,
                tag: str = "", threads: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Sensitivity of the three steps to one contract term: the cap factor f (dimension='cap', the cap is scaled as
    f / 1.3 times the contract cap) or the tariff discount beta (dimension='discount'). For every value: the value and
    the congestion rent of C, then DP^BB, DP^BB,IR,soft and DP^BB,IR,asset (feasibility, efficiency cost, IR violation,
    blocking members). Saves q2_sensitivity<tag>.csv (cap) or q2_sensitivity_discount<tag>.csv.
    seed: Gurobi's random seed, to make a run reproducible and to combine several runs (best_of_runs)."""
    if dimension not in ("cap", "discount"):
        raise ValueError("dimension must be 'cap' or 'discount'")
    c = com.contract
    R = CommunityModel(com, "R").solve()
    variants = {name: kw for name, kw, _ in STEP_VARIANTS}
    params = {k: v for k, v in (("Threads", threads), ("Seed", seed)) if v is not None} or None
    rows = []
    for v in values:
        if dimension == "cap":
            cap = np.asarray(c.capacity_limit_kW, dtype=float) * v / c.capacity_limit_daily_energy_factor
            terms, key = dict(cap=cap), "f"
        else:
            cap = np.asarray(c.capacity_limit_kW, dtype=float)
            terms, key = dict(discount=v), "beta"
        I = CommunityModel(com, "I", **terms).solve()
        C = CommunityModel(com, "C", **terms).solve()
        base = {key: v, "cap [kW]": float(cap[0]), "V^C [DKK]": R.cost["total"] - C.cost["total"],
                "rent of C [DKK]": C.surplus, "capped hours in C": int((C.feeder_import >= cap - 1e-6).sum()),
                "worse off than R in C": sum(C.member_cost[i] > R.member_cost[i] + 1e-4 for i in C.member_cost),
                **contract_facts(com, C, CommunityModel(com, "C", **terms))}
        start = None
        for name in SENSITIVITY_VARIANTS:
            print(f"{key} = {v}: solving {name} ...", flush=True)
            dp = PricingModel(com, time_limit=time_limit, start_prices=start, gurobi_params=params, **terms,
                              **variants[name])
            r = dp.solve()
            if name == "DP^BB" and r.feasible:
                start = r.prices["all"]
            rows.append({**base, "variant": name, **_metrics(r, dp, R, I, C)})
            print("   ", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in rows[-1].items()}, flush=True)
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"q2_sensitivity{tag}.csv" if dimension == "cap" else f"q2_sensitivity_discount{tag}.csv"
    table.round(4).to_csv(out_dir / fname, index=False)
    print(f"\nSaved to {out_dir / fname}")
    return table


def best_of_runs(tables: list[pd.DataFrame], key: str = "f", penalty: float = 1e3) -> pd.DataFrame:
    """Combine several runs of a sensitivity study: for every value and variant, keep the best point found.

    A MILP stopped at its time limit returns a different point on each run (threads, seed), and every one of them is
    feasible, so the best is a valid (tighter) upper bound. 'Best' is the variant's own objective: the community cost
    J, plus penalty x IR violation for the soft variants. A column 'run' records where each row comes from."""
    rows = pd.concat([t.assign(run=t["run"] if "run" in t else i) for i, t in enumerate(tables)], ignore_index=True)
    rows = rows.replace({"variant": {"DP^BB,IR,asset,soft": "DP^BB,IR,asset"}})          # name used by older runs
    score = rows["J [DKK]"] + penalty * rows["IR violation [DKK]"].fillna(0.0)
    best = rows.assign(_score=score).sort_values("_score").drop_duplicates([key, "variant"])
    return best.drop(columns="_score").sort_values([key, "variant"]).reset_index(drop=True)


def sensitivity_runs(com, out_dir: Path, dimension: str = "cap", runs: int = 3, time_limit: float | None = None,
                     threads: int | None = None) -> pd.DataFrame:
    """A sensitivity study as in the report: `runs` runs of sensitivity() with Gurobi seeds 0, 1, ..., combined with
    best_of_runs (every point found is feasible, so the best one is a valid upper bound). dimension='cap' sweeps the
    cap factor (240 s per MILP), 'discount' the tariff discount (300 s). Saves every run
    (q2_sensitivity[_discount]_run<k>.csv), the combined table (q2_sensitivity[_discount].csv, column 'run') and the
    figure."""
    values, key, limit, name = ((CAP_FACTORS, "f", 240, "q2_sensitivity") if dimension == "cap"
                                else (DISCOUNTS, "beta", 300, "q2_sensitivity_discount"))
    tables = [sensitivity(com, out_dir, values=values, dimension=dimension, time_limit=time_limit or limit,
                          tag=f"_run{k}", threads=threads, seed=k) for k in range(runs)]
    best = best_of_runs(tables, key=key)
    best.round(4).to_csv(out_dir / f"{name}.csv", index=False)
    plot_sensitivity(best, out_dir, key=key)
    return best


def discount_runs(com, out_dir: Path, runs: int = 3, time_limit: float = 300, threads: int | None = None) -> pd.DataFrame:
    """The discount study of the report: sensitivity_runs(dimension='discount'), plus the table of the report
    (q2_discount_table.csv: V^C, rent of C, loss of DP^BB and the IR violation with one price and per asset class;
    a '*' marks a value proven optimal, the others are the best points found)."""
    best = sensitivity_runs(com, out_dir, "discount", runs=runs, time_limit=time_limit, threads=threads)

    def cell(variant: str, column: str) -> dict:
        sub = best[best["variant"] == variant].set_index("beta")
        return {b: f"{sub.loc[b, column]:.2f}{'*' if sub.loc[b, 'status'] == 'optimal' else ''}" for b in sub.index}
    base = best.drop_duplicates("beta").set_index("beta")
    table = pd.DataFrame({"V^C [DKK]": base["V^C [DKK]"].round(1), "rent of C [DKK]": base["rent of C [DKK]"].round(1),
                          "loss of DP^BB [DKK]": cell("DP^BB", "loss vs C [DKK]"),
                          "IR violation, one price [DKK]": cell("DP^BB,IR,soft", "IR violation [DKK]"),
                          "IR violation, per asset class [DKK]": cell("DP^BB,IR,asset", "IR violation [DKK]")})
    table.to_csv(out_dir / "q2_discount_table.csv")
    print("\nSensitivity to the discount (best of the runs; * = proven optimal)\n", table.to_string(), sep="")
    return best


def infeasibility(com, out_dir: Path, time_limit: float = 7200, threads: int | None = None) -> dict:
    """Try to prove that one price per hour cannot meet budget balance and IR on the base case.

    Solves the phase-1 problem 'minimize the total IR violation sum_i s_i' under budget balance. Its best bound is a
    valid lower bound on the violation of ANY uniform prices: a positive bound proves infeasibility, and the best
    point found is the smallest violation known. Saves q2_infeasibility.json."""
    params = {"MIPFocus": 3}
    if threads:
        params["Threads"] = threads
    dp = PricingModel(com, "bb_ir", ir_soft=True, objective="violation", time_limit=time_limit, gurobi_params=params)
    r = dp.solve()
    out = {"status": r.status, "best violation found [DKK]": r.objective, "lower bound [DKK]": r.bound,
           "gap": r.gap, "time [s]": r.runtime,
           "proven infeasible": bool(r.bound is not None and r.bound > 1e-4),
           "blocking members (best point)": [c for c, s in r.ir_slack.items() if s > 1e-4] if r.feasible else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "q2_infeasibility.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    return out


# ----------------------------------------------------------------------------------------------------- figures
from src.plotstyle import BLUE, COLOR, GREY, INK, LIGHT, RED, STYLE, TEXT_WIDTH_IN  # noqa: F401 (q3 imports some)
from src.plotstyle import save as _save  # noqa: E402


def _first(columns, *names):
    """The first of `names` that is a column (the refined variant when it exists, else the plain one)."""
    return next((n for n in names if n in columns), None)


def _plot_prices(prices: pd.DataFrame, C, out_dir: Path) -> None:
    """q2_prices: posted prices of the three steps against lambda^C and the discounted meter prices; capped hours shaded.
    Uses the regularized budget-balance prices (closest to lambda^C among the optimal ones) when available.
    Drawn at its size in the report (0.8 of the text width)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    hours = prices.index.values
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(0.8 * TEXT_WIDTH_IN, 2.6), layout="constrained")
        for t in hours[C.feeder_import >= C.cap - 1e-6]:
            ax.axvspan(t - 0.5, t + 0.5, color="#efeee9", lw=0)
        ax.step(hours, prices["p_imp discounted"], where="mid", color=GREY, ls="--", lw=0.9, label=r"$\tilde p^{\mathrm{imp}}_t$")
        ax.step(hours, prices["p_exp discounted"], where="mid", color=GREY, ls=":", lw=0.9, label=r"$\tilde p^{\mathrm{exp}}_t$")
        ax.step(hours, prices["lambda^C"], where="mid", color=COLOR["C"], lw=2,
                label=r"$\lambda_t$ of $\mathcal{C}$ (optimal for $\mathcal{DP}^{\mathrm{cap}}$)")
        bb = _first(prices.columns, "DP^BB,reg [all]", "DP^BB [all]")
        for col, color, ls, label in ((bb, COLOR["DP^BB"], (0, (4, 2)), r"$\mathcal{DP}^{\mathrm{BB}}$, closest to $\lambda_t$"),
                                      ("DP^BB,IR,soft [all]", COLOR["soft"], "-", r"$\mathcal{DP}^{\mathrm{BB,IR,soft}}$, one price")):
            if col in prices:
                ax.step(hours, prices[col], where="mid", color=color, ls=ls, lw=1.4, label=label)
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Patch(facecolor="#efeee9", edgecolor=LIGHT, label="hours at the cap in $\\mathcal{C}$"))
        ax.set_xlabel("Hour"); ax.set_ylabel("Price [DKK/kWh]"); ax.set_xlim(-0.5, 23.5); ax.set_ylim(0, None)
        ax.legend(handles=handles, frameon=False, ncol=2, loc="upper left")
        _save(fig, out_dir / "q2_prices")


#: Order of the members in every figure, as in Question 1: asset class (none, PV, battery, PV and battery), then slope.
ASSET_ORDER = {"none": 0, "PV": 1, "B": 2, "PVB": 3}


def _asset(member) -> str:
    return ("PV" if member.has_pv else "") + ("B" if member.has_battery else "") or "none"


def _plot_members(com, members: pd.DataFrame, out_dir: Path) -> None:
    """q2_members: gain of every member against R under the dual price of C and under the requirements of DP
    (fair and regularized variants when available). Drawn at its size in the report (0.7 of the text width)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assets = {m.consumer_id: ASSET_ORDER[_asset(m)] for m in com.members}
    slope = {m.consumer_id: m.slope_class for m in com.members}
    order = sorted(members.index, key=lambda c: (assets[c], slope[c]))
    y = np.array([assets[c] * 5 + slope[c] - 1 for c in order])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(0.7 * TEXT_WIDTH_IN, 4.6), layout="constrained")
        ax.axvline(0, color=INK, lw=0.8)
        series = [("C (dual price)", dict(marker="o", ls="none", color=COLOR["C"]), r"$\mathcal{C}$, dual price $\lambda_t$"),
                  (_first(members.columns, "DP^BB,reg", "DP^BB"), dict(marker="s", ls="none", mfc="none", mec=COLOR["DP^BB"], mew=1.3, markersize=7),
                   r"$\mathcal{DP}^{\mathrm{BB}}$, one price"),
                  ("DP^BB,IR,soft", dict(marker="D", ls="none", color=COLOR["soft"]), r"$\mathcal{DP}^{\mathrm{BB,IR,soft}}$, one price"),
                  (_first(members.columns, "DP^BB,IR,asset,fair,reg", "DP^BB,IR,asset", "DP^BB,IR,asset,soft"),
                   dict(marker="^", ls="none", color=COLOR["asset"]), r"$\mathcal{DP}^{\mathrm{BB,IR}}$, per asset class, fair")]
        for col, style, label in series:
            if col in members:
                ax.plot(members.loc[order, col], y, label=label, **{"markersize": 5, **style})
        if "DP^BB,IR,member,fair,reg" in members:          # the fair split with one price per member is the same for all
            ax.axvline(members["DP^BB,IR,member,fair,reg"].mean(), color=COLOR["member"], lw=1.2, ls=(0, (2, 2)),
                       label=r"$\mathcal{DP}^{\mathrm{BB,IR}}$, per member, fair")
        ax.set_yticks(y, [members.loc[c, "type"] for c in order])
        ax.invert_yaxis(); ax.grid(axis="x", color="#e1e0dc", lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel(r"Gain against $\mathcal{R}$, $J^{\mathcal{R}}_i-J_i$ [DKK/day]")
        fig.legend(frameon=False, loc="outside lower center", ncol=2)
        _save(fig, out_dir / "q2_members")


def plot_sensitivity(table: pd.DataFrame, out_dir: Path, key: str = "f") -> None:
    """q2_sensitivity (key='f') or q2_sensitivity_discount (key='beta'): along the contract term, the efficiency cost of
    the requirements (top) and the IR violation with one price per hour and with one price per asset class, next to the
    congestion rent of C and the lower bound max(0, -V^C) that holds for any prices (bottom). Where V^C < 0, no prices
    can meet IR: that region is shaded. Drawn at its size in the report (0.7 of the text width)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = table.replace({"variant": {"DP^BB,IR,asset,soft": "DP^BB,IR,asset"}})   # name used by older runs
    rent = table.drop_duplicates(key).sort_values(key)
    with plt.rc_context(STYLE):
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(0.7 * TEXT_WIDTH_IN, 3.9), layout="constrained")
        for name, color, marker, label in (("DP^BB", COLOR["DP^BB"], "s", r"$\mathcal{DP}^{\mathrm{BB}}$"),
                                           ("DP^BB,IR,soft", COLOR["soft"], "D", r"$\mathcal{DP}^{\mathrm{BB,IR,soft}}$, one price"),
                                           ("DP^BB,IR,asset", COLOR["asset"], "^", r"$\mathcal{DP}^{\mathrm{BB,IR,soft}}$, per asset class")):
            sub = table[table["variant"] == name].sort_values(key)
            top.plot(sub[key], sub["loss vs C [DKK]"], marker=marker, ms=4, lw=1.2, color=color, label=label)
            if name != "DP^BB":
                bottom.plot(sub[key], sub["IR violation [DKK]"], marker=marker, ms=4, lw=1.2, color=color)
        bottom.plot(rent[key], rent["rent of C [DKK]"] / 10, color=COLOR["C"], ls=":", lw=1.2,
                    label=r"congestion rent of $\mathcal{C}$ / 10")
        # summing IR over the members under budget balance: sum_i s_i >= J^DP - J^R >= -V^C, for any price scheme
        bottom.plot(rent[key], np.maximum(0.0, -rent["V^C [DKK]"]), color=INK, ls="--", lw=0.9,
                    label=r"lower bound $\max(0,-V^{\mathcal{C}})$, any prices")
        v, k = rent["V^C [DKK]"].to_numpy(), rent[key].to_numpy()
        cross = next((i for i in range(len(v) - 1) if v[i] < 0 <= v[i + 1]), None)
        if cross is not None:                                 # V^C < 0 below the crossing: IR impossible for any prices
            x0 = k[cross] + (k[cross + 1] - k[cross]) * (-v[cross]) / (v[cross + 1] - v[cross])
            for ax in (top, bottom):
                ax.axvspan(k[0] - 1, x0, color="#f3dcdb", lw=0, zorder=0)
        base = 1.3 if key == "f" else 0.75
        for ax in (top, bottom):
            ax.axvline(base, color=LIGHT, lw=5, zorder=0)
            ax.grid(color="#e1e0dc", lw=0.6); ax.set_axisbelow(True)
            if key == "f":
                ax.set_xlim(1.05, 2.55)                # beyond f = 2.5 every curve stays at zero (see the CSV)
            else:
                ax.set_xlim(k[0] - 0.03, k[-1] + 0.03)
        top.set_ylabel("Loss against $\\mathcal{C}$\n[DKK/day]")
        bottom.set_ylabel("IR violation\n[DKK/day]")
        bottom.set_xlabel(r"Cap factor $f$ (base case 1.3, grey band)" if key == "f"
                          else r"Tariff discount $\beta^{\mathrm{DSO}}$ (base case 0.75, grey band)")
        handles = top.get_legend_handles_labels()[0] + bottom.get_legend_handles_labels()[0]
        if cross is not None:
            from matplotlib.patches import Patch
            handles.append(Patch(facecolor="#f3dcdb", label=r"$V^{\mathcal{C}}<0$: no prices can meet IR"))
        fig.legend(handles=handles, frameon=False, loc="outside lower center", ncol=2)
        _save(fig, out_dir / ("q2_sensitivity" if key == "f" else "q2_sensitivity_discount"))


def indifference(com, out_dir: Path) -> pd.DataFrame:
    """Where the best response at lambda^C is a set: per member and hour, the range of its net consumption over its
    optimal responses, and the community import if every member broke its ties against the manager (hour by hour).
    Saves q2_indifference.csv (one row per hour) and q2_indifferent_member_hours.csv."""
    C = CommunityModel(com, "C").solve()
    lo, hi, ranges = pessimistic_import(com, C.price)
    cap = np.asarray(com.contract.capacity_limit_kW, dtype=float)
    net = sum(s["q"] for s in C.schedule.values())
    hours = pd.DataFrame({"lambda^C [DKK/kWh]": C.price, "net import C [kWh]": net,
                          "lowest import [kWh]": lo, "highest import [kWh]": hi, "cap [kW]": cap,
                          "indifferent members": [sum(ranges[c][1][t] - ranges[c][0][t] > 1e-5 for c in ranges)
                                                  for t in range(len(cap))]})
    hours.index.name = "hour"
    member_hours = pd.DataFrame({c: r[1] - r[0] for c, r in ranges.items()}).T
    member_hours.columns.name = "hour"
    n_ind = int((member_hours.values > 1e-5).sum())
    worst = float(np.maximum(0.0, hi - cap).sum())
    out_dir.mkdir(parents=True, exist_ok=True)
    hours.round(3).to_csv(out_dir / "q2_indifference.csv")
    member_hours.round(3).to_csv(out_dir / "q2_indifferent_member_hours.csv")
    print(hours.round(2).to_string())
    print(f"\nIndifferent member-hours at lambda^C: {n_ind} of {member_hours.size}; "
          f"distinct prices {sorted(set(np.round(C.price, 3)))}")
    print(f"Import above the cap if every member broke its ties against the manager, hour by hour: {worst:.1f} kWh "
          f"in {(hi > cap + 1e-6).sum()} hours (against 0 kWh in the optimistic solution)")
    # the same, jointly over the day: the daily minimum and the batteries link the hours (tie_readings)
    meter = CommunityModel(com, "C")
    capped = np.where(C.feeder_import >= C.cap - 1e-6)[0]
    readings = tie_readings(com, {m.consumer_id: C.price for m in com.members}, meter.p_imp, meter.p_exp,
                            meter.alpha, C.cap, hours=capped)
    opt, adv = readings["optimistic"], readings["adverse"]
    print(f"Jointly over the day (all members break their ties against the manager at once): {adv['above cap X [kWh]']:.1f}"
          f" kWh above the cap in {adv['hours above cap']} hours, penalty {adv['penalty [DKK]']:.1f} DKK, community cost "
          f"{adv['community cost J [DKK]'] - opt['community cost J [DKK]']:.1f} DKK above the optimistic reading "
          f"(which gives {opt['community cost J [DKK]']:.2f} DKK = J^C)")
    with open(out_dir / "q2_indifference_summary.json", "w") as f:
        json.dump({"indifferent member-hours": n_ind, "member-hours": int(member_hours.size),
                   "worst-case exceedance, hour by hour [kWh]": worst,
                   "joint adverse reading": {k: v for k, v in adv.items() if k != "net import [kWh]"},
                   "joint optimistic reading": {k: v for k, v in opt.items() if k != "net import [kWh]"}},
                  f, indent=1, default=float)
    return hours
