"""Question 3: the stochastic pricing problem SDP as one parametrized model, and the evaluation of posted prices.

The manager posts one price vector before the members' reference profiles are known (first stage); every member then
schedules against these prices in the scenario that realizes (second stage). The members' preferences are uncertain
through one scaling parameter theta per member (preference_uncertainty_params.json): the reference profile becomes
rho_t ^ theta, the daily minimum follows it, and so do the hourly bounds (+- Delta around the scenario's reference).
The disutility slope c^L * theta is available as a variation.

Scenario-based reformulation (report, Section 3): DP of Question 2 with one price vector x and, for every scenario
s = 1..N, one KKT system per member (the same reformulation as in Question 2: KKT conditions, big-M, strong duality),
one connection point (P^imp_s, P^exp_s, P^exc_s) and one set of payments. N copies of the lower level, one upper level.

Variants (superscripts of the report), one switch at a time:
  objective      "expected"   SDP^E      min  E[J_s]                              (risk-neutral, the base model)
                 "cvar"       SDP^CVaR   min  (1 - w) E[J_s] + w CVaR_a[J_s]      (w = cvar_weight, a = cvar_alpha)
  constraints    "expectation"           BB and IR hold in expectation over the N scenarios (the base model); the cap is
                                         soft (penalty alpha^DSO), as in Question 2
                 "scenario"              the properties in `protect` hold in every scenario (robust over the sample)
                 "chance"                the properties in `protect` hold jointly, in every hour and for every member, in
                                         scenarios of total probability >= 1 - epsilon (one binary per scenario)
  protect        subset of ("bb", "ir", "cap") that `constraints` applies to; the requirements not protected stay in
                 expectation. In a protected scenario: BB is "no deficit" (payments >= DSO bill, unless bb="eq"), IR is
                 J_is <= J_is^bench for every member, and the cap is P^imp_st <= cap_t in every hour (no exceedance).
  requirements, bb, ir_benchmark, ir_soft, price_groups, price_bounds, contract terms: as in PricingModel (Question 2).
  The IR benchmark J_is^bench is computed in every scenario (model R, I or the better of the two, on that scenario).

Evaluation (in-sample and out-of-sample): Evaluator.evaluate() fixes the posted prices and, in every scenario, lets every
member respond with its own LP. A member's best response is a set (linear costs), so the response that is reported is the
one that is best for the community among all the members' optimal responses (optimistic, as in the single-level model):
one LP per scenario, min community cost s.t. every member at its own optimal cost.

Units: energies in kWh per hour, prices in DKK/kWh, costs in DKK.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from src import scenario_generation as sg
from src.models import CommunityModel, _env, add_member
from src.pricing import REQUIREMENTS, PricingModel, _Complementarity, add_member_kkt, best_response

OBJECTIVES = ("expected", "cvar")
CONSTRAINTS = ("expectation", "scenario", "chance")
PROTECTABLE = ("bb", "ir", "cap")


# ======================================================================================================================
# Scenarios: the members' parameters as one joint scenario sees them
# ======================================================================================================================
@dataclass
class Scenario:
    """One joint scenario of the community: the members as InputData objects with the scenario's preferences."""

    id: int
    probability: float
    theta: dict[str, dict[str, float]]            # quantity -> consumer_id -> theta ("profile", "cL")
    members: list                                  # InputData objects of this scenario, in the order of com.members
    seed: int | None = None                        # seed of the draw (None: the expected scenario)

    def community(self, com):
        """A copy of the CommunityData `com` with the members of this scenario (contract and prices unchanged)."""
        c = copy.copy(com)
        c.members = self.members
        return c


def apply_theta(member, theta: dict[str, float]):
    """Member i as scenario theta = {quantity: value} sees it, with the rule of scenario_generation.apply_scaling:
    reference profile rho_t ^ theta_profile (rho = reference_load / load_max), daily minimum = the scenario's daily
    reference energy, hourly bounds max(L^min, ref - Delta) <= l <= min(L^max, ref + Delta), slope c^L * theta_cL."""
    m = copy.deepcopy(member)
    rho = member.reference_load / member.load_max_kWh
    m.reference_load = member.load_max_kWh * rho ** theta.get("profile", 1.0)
    if member.min_daily_energy_kWh is not None:
        m.min_daily_energy_kWh = float(m.reference_load.sum())
    if member.max_hourly_deviation_kWh is not None:
        m.load_upper_kWh = np.minimum(member.load_max_kWh, m.reference_load + member.max_hourly_deviation_kWh)
        m.load_lower_kWh = np.maximum(member.load_min_kWh, m.reference_load - member.max_hourly_deviation_kWh)
    if member.linear_disutility is not None:
        m.linear_disutility = member.linear_disutility * theta.get("cL", 1.0)
    return m


def uncertainty_spec(com, rules: dict | None = None, **overrides) -> dict:
    """{quantity: {consumer_id: BetaRule}} from preference_uncertainty_params.json, with overrides per quantity, e.g.
    uncertainty_spec(com, profile=dict(lo=0.9, hi=1.1, kappa=4.0), cL=dict(n_scenarios=10))."""
    rules = rules or sg.load_json("preference_uncertainty_params.json")
    spec = sg.rules_to_spec(rules, [m.consumer_id for m in com.members])
    for quantity, kw in overrides.items():
        sg.set_rule(spec, quantity, None, **kw)
    return spec


def draw_scenarios(com, n: int, seed: int, quantities=("profile",), spec: dict | None = None) -> list[Scenario]:
    """n equiprobable joint scenarios, drawn with the module of the assignment (independent stream per member and
    quantity, aligned merging: joint scenario s takes draw s of every member). The quantities not listed keep theta = 1.
    The draws are nested: with the same seed, the first k of n scenarios are the k scenarios of a draw of size k."""
    spec = copy.deepcopy(spec) if spec is not None else uncertainty_spec(com)
    for q in sg.QUANTITIES:
        sg.set_rule(spec, q, None, n_scenarios=(n if q in quantities else 1))
    scaling = sg.draw_scaling_scenarios(spec, seed)
    out = []
    for s in range(n):
        theta = {q: {cid: float(v[s] if len(v) > 1 else v[0]) for cid, v in scaling[q].items()} for q in sg.QUANTITIES}
        members = [apply_theta(m, {q: theta[q][m.consumer_id] for q in sg.QUANTITIES}) for m in com.members]
        out.append(Scenario(s, 1.0 / n, theta, members, seed))
    return out


def expected_scenario(com) -> Scenario:
    """The deterministic baseline: theta = 1 for every member (the mean of every distribution in the base study)."""
    theta = {q: {m.consumer_id: 1.0 for m in com.members} for q in sg.QUANTITIES}
    return Scenario(0, 1.0, theta, [apply_theta(m, {}) for m in com.members], None)


# ======================================================================================================================
# The stochastic pricing problem
# ======================================================================================================================
@dataclass
class StochasticResult:
    """Solution of one variant of SDP. Per-scenario quantities are lists indexed like the scenarios."""

    variant: str
    status: str
    objective: float | None = None                # objective of the MILP (DKK)
    gap: float | None = None
    bound: float | None = None
    runtime: float | None = None
    size: dict[str, int] = field(default_factory=dict)
    prices: dict[str, np.ndarray] = field(default_factory=dict)       # group -> x_t (DKK/kWh)
    member_price: dict[str, np.ndarray] = field(default_factory=dict) # consumer_id -> the price it faces
    probability: np.ndarray | None = None
    records: list[dict] = field(default_factory=list)                 # per scenario: costs, budget, IR, cap (see _record)
    violated: np.ndarray | None = None                                # chance constraint: z_s (1 = scenario given up)
    var: float | None = None                                          # CVaR model: eta, the value-at-risk of J_s
    checks: dict[str, float] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        """True if the solver returned at least one feasible point."""
        return self.objective is not None


class StochasticPricingModel:
    """Build and solve one variant of the stochastic pricing problem SDP for one community on one day.

    com            CommunityData from load_community() (the contract, the prices and the base members)
    scenarios      list of Scenario (draw_scenarios() or [expected_scenario(com)] for the deterministic DP)
    objective      "expected" or "cvar" (cvar_alpha: confidence level a, cvar_weight: w in [0, 1])
    constraints    "expectation", "scenario" or "chance" (epsilon: the probability of the scenarios given up)
    protect        properties that "scenario" or "chance" applies to: any of "bb", "ir", "cap"
    requirements   "cap", "bb" or "bb_ir"; bb "eq" or "geq" (default: "eq" in expectation, "geq" (no deficit) when
                   budget balance is protected per scenario: one price vector cannot balance every scenario exactly)
    ir_benchmark   "R", "I" or "RI", computed in every scenario; ir_soft: IR violations sigma_i >= 0 (in expectation)
                   or sigma_is >= 0 (per scenario, when IR is protected in "scenario" mode) at ir_penalty DKK per DKK
    price_groups, price_bounds, discount, penalty, cap, complementarity, big_m_dual, no_waste, time_limit, mip_gap,
    warm_start, start_prices, welfare_bound, gurobi_params: as in PricingModel.
    bb_margin      B^min (DKK): a protected budget must show at least this surplus in every protected scenario (default 0)
    min_surplus    second stage after the MILP: fix every binary (the members' response pattern and the meter), keep
                   the expected cost within 1e-3 DKK of the MILP's, and minimize the expected surplus; with the binaries
                   fixed this is a linear program, solved exactly (the manager collects no more than it needs)
    surplus_weight DKK per DKK of expected surplus added to the objective (default 0). With budget balance as an
                   inequality the welfare objective ignores the surplus, which is then arbitrary; a small weight picks,
                   among the (nearly) cheapest prices, those that collect no more than needed.

    The welfare bound is written per scenario, J_s >= J_s^C (C solved on scenario s), and the MIP start uses lambda^C of
    the expected scenario.
    """

    def __init__(self, com, scenarios: list[Scenario], objective: str = "expected", cvar_alpha: float = 0.9,
                 cvar_weight: float = 1.0, constraints: str = "expectation", protect=("bb", "ir"), epsilon: float = 0.1,
                 requirements: str = "bb_ir", bb: str | None = None, ir_benchmark: str = "R", ir_soft: bool = False,
                 ir_penalty: float = 1e3, price_groups="uniform", price_bounds="wide", discount=None, penalty=None,
                 cap=None, complementarity: str = "bigm", big_m_dual: float = 50.0, no_waste: bool | None = None,
                 time_limit: float = 600, mip_gap: float = 1e-4, warm_start: bool = True, start_prices=None,
                 welfare_bound: bool = True, gurobi_params: dict | None = None, verbose: bool = False,
                 surplus_weight: float = 0.0, bb_margin: float = 0.0, min_surplus: bool = False):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if constraints not in CONSTRAINTS:
            raise ValueError(f"constraints must be one of {CONSTRAINTS}")
        if requirements not in REQUIREMENTS:
            raise ValueError(f"requirements must be one of {REQUIREMENTS}")
        protect = tuple(protect) if constraints != "expectation" else ()
        if any(p not in PROTECTABLE for p in protect):
            raise ValueError(f"protect must be a subset of {PROTECTABLE}")
        protect = tuple(p for p in protect if p == "cap" or (p == "bb" and requirements != "cap")
                        or (p == "ir" and requirements == "bb_ir"))
        if constraints == "chance" and ir_soft and "ir" in protect:
            raise ValueError("a chance-constrained IR is already a relaxation: use ir_soft=False")
        self.com, self.scenarios = com, scenarios
        self.objective_kind, self.cvar_alpha, self.cvar_weight = objective, cvar_alpha, cvar_weight
        self.constraints, self.protect, self.epsilon = constraints, protect, epsilon
        self.requirements, self.ir_benchmark, self.ir_soft, self.ir_penalty = requirements, ir_benchmark, ir_soft, ir_penalty
        self.bb = bb or ("geq" if "bb" in protect else "eq")
        self.bb_margin, self.min_surplus = bb_margin, min_surplus
        self.T = T = len(com.energy_price)
        self.N = N = len(scenarios)
        self.pi = np.array([s.probability for s in scenarios], dtype=float)
        if abs(self.pi.sum() - 1) > 1e-9:
            raise ValueError("the scenario probabilities must sum to 1")
        self.members = {m.consumer_id: m for m in com.members}
        self.terms = dict(discount=discount, penalty=penalty, cap=cap)

        # contract terms, discounted prices at the meter, price groups and bounds: as in Question 2
        base = CommunityModel(com, "C", discount=discount, penalty=penalty, cap=cap)
        self.p_imp, self.p_exp, self.alpha, self.cap = base.p_imp, base.p_exp, base.alpha, base.cap
        self.group = PricingModel._groups(self, price_groups)
        self.price_lo, self.price_hi = PricingModel._bounds(self, price_bounds)
        self.variant = self._name(price_groups)

        # per scenario: central dispatch C (welfare bound) and the IR benchmark of every member
        self.C = [CommunityModel(s.community(com), "C", **self.terms).solve() for s in scenarios]
        self.J_C = np.array([c.cost["total"] for c in self.C])
        self.lambda_C = CommunityModel(com, "C", **self.terms).solve().price
        # the IR benchmark of every scenario: a constraint only with requirements="bb_ir", always a metric
        self.benchmark = ([PricingModel.benchmarks(s.community(com), ir_benchmark, **self.terms) for s in scenarios]
                          if ir_benchmark else [{} for _ in scenarios])

        m = self.gurobi = gp.Model(f"SDP_{self.variant}", env=_env())
        m.Params.TimeLimit, m.Params.MIPGap = time_limit, mip_gap
        m.Params.OutputFlag = int(verbose)
        m.Params.IntegralityFocus = 1
        for key, value in (gurobi_params or {}).items():
            m.setParam(key, value)
        self.comp = _Complementarity(m, complementarity, big_m_dual)

        # first stage: the posted prices, one vector per group, common to all scenarios
        self.x = {g: m.addMVar(T, lb=self.price_lo, ub=self.price_hi, name=f"x_{g}") for g in sorted(set(self.group.values()))}
        price_max = float(self.price_hi.max()) if self.price_lo.min() >= 0 else None

        # second stage: one KKT system per member and scenario, one connection point per scenario
        self.follower, self.P_imp, self.P_exp, self.P_exc = [], [], [], []
        self.dso_bill, self.own, self.cost, self.payments, self.J = [], [], [], [], []
        big = sum(mem.load_max_kWh + (mem.battery_max_charge_kW or 0) + mem.pv_max_kW for mem in com.members)
        self.no_waste = (requirements != "cap" and self.bb == "eq") if no_waste is None else no_waste
        for s, sc in enumerate(scenarios):
            fol = {mem.consumer_id: add_member_kkt(m, mem, self.x[self.group[mem.consumer_id]], self.comp, T, price_max)
                   for mem in sc.members}
            P_imp, P_exp, P_exc = m.addMVar(T), m.addMVar(T), m.addMVar(T)
            m.addConstr(P_imp - P_exp == sum(f["q"] for f in fol.values()), name=f"balance_{s}")
            m.addConstr(P_imp - P_exc <= self.cap, name=f"cap_{s}")                             # soft cap
            if self.no_waste:
                u, z = m.addMVar(T, vtype=GRB.BINARY), m.addMVar(T, vtype=GRB.BINARY)
                m.addConstr(P_imp <= big * u)
                m.addConstr(P_exp <= big * (1 - u))
                m.addConstr(P_exc <= big * z)
                m.addConstr(P_exc <= P_imp - self.cap + big * (1 - z))
            # scalar auxiliary variables (DKK) so that every requirement is one linear constraint, also in indicators
            D, K, pay, cost = (m.addVar(lb=-GRB.INFINITY, name=f"{n}_{s}") for n in ("D", "K", "pay", "J"))
            m.addConstr(D == self.p_imp @ P_imp - self.p_exp @ P_exp + self.alpha * P_exc.sum())
            m.addConstr(K == sum(f["own_cost"] for f in fol.values()))
            m.addConstr(pay == sum(f["dual_obj"] - f["own_cost"] for f in fol.values()))          # sum_i Pi_is (SD)
            m.addConstr(cost == D + K)
            J = {}
            for cid, f in fol.items():
                J[cid] = m.addVar(lb=-GRB.INFINITY, name=f"J_{cid}_{s}")
                m.addConstr(J[cid] == f["dual_obj"])                                               # J_is = Pi_is + K_is
            if welfare_bound:
                m.addConstr(cost >= self.J_C[s] - 1e-6, name=f"welfare_bound_{s}")                 # valid: SDP_s >= C_s
            self.follower.append(fol); self.P_imp.append(P_imp); self.P_exp.append(P_exp); self.P_exc.append(P_exc)
            self.dso_bill.append(D); self.own.append(K); self.payments.append(pay); self.cost.append(cost); self.J.append(J)

        # requirements: in expectation, in every scenario, or in scenarios of probability >= 1 - epsilon
        self.z = m.addMVar(N, vtype=GRB.BINARY, name="z") if constraints == "chance" and protect else None
        if self.z is not None:
            m.addConstr(self.pi @ self.z <= epsilon + 1e-9, name="chance")
        self.slack = {}
        self._budget_balance()
        self._individual_rationality()
        self._cap()

        # objective: expected community cost, or a mix with its CVaR
        expected = gp.quicksum(self.pi[s] * self.cost[s] for s in range(N))
        objective = expected
        self.eta = None
        if self.objective_kind == "cvar":
            self.eta = m.addVar(lb=-GRB.INFINITY, name="eta")
            u = m.addMVar(N, name="u")
            m.addConstrs((u[s] >= self.cost[s] - self.eta for s in range(N)), name="cvar")
            cvar = self.eta + (self.pi @ u) / (1 - cvar_alpha)
            objective = (1 - cvar_weight) * expected + cvar_weight * cvar
        self.expected_cost = expected
        if surplus_weight:                   # tie-break: a non-profit manager collects no more than it needs
            objective = objective + surplus_weight * gp.quicksum(
                self.pi[s] * (self.payments[s] - self.dso_bill[s]) for s in range(N))
        if self.slack:                       # soft IR: sigma_i in expectation, or E[sigma_is] per scenario
            objective = objective + ir_penalty * gp.quicksum(
                (self.pi[key[1]] if isinstance(key, tuple) else 1.0) * v for key, v in self.slack.items())
        m.setObjective(objective, GRB.MINIMIZE)

        self.start_prices = start_prices
        if warm_start:
            PricingModel._warm_start(self)

    # ------------------------------------------------------------------ requirements
    def _guarded(self, s: int, temp, name: str):
        """Add constraint `temp` (a TempConstr on scalar expressions) in scenario s: always, or only if z_s = 0."""
        m = self.gurobi
        if self.z is None:
            m.addConstr(temp, name=name)
        else:
            m.addConstr((self.z[s].item() == 0) >> temp, name=name)

    def _budget_balance(self):
        """Budget balance in expectation, or per protected scenario (= D_s, or >= D_s + B^min with bb="geq")."""
        if self.requirements == "cap":
            return
        m, N = self.gurobi, self.N
        if "bb" in self.protect:
            for s in range(N):
                if self.bb == "eq":
                    self._guarded(s, self.payments[s] == self.dso_bill[s], f"BB_{s}")
                else:
                    self._guarded(s, self.payments[s] >= self.dso_bill[s] + self.bb_margin, f"BB_{s}")
        else:
            e_pay = gp.quicksum(self.pi[s] * self.payments[s] for s in range(N))
            e_bill = gp.quicksum(self.pi[s] * self.dso_bill[s] for s in range(N))
            m.addConstr(e_pay == e_bill if self.bb == "eq" else e_pay >= e_bill, name="BB")

    def _individual_rationality(self):
        """IR of every member in expectation, or per protected scenario; soft (slack sigma) if ir_soft."""
        if self.requirements != "bb_ir":
            return
        m, N = self.gurobi, self.N
        for cid in self.members:
            if "ir" in self.protect:
                for s in range(N):
                    if self.ir_soft:
                        self.slack[(cid, s)] = m.addVar(name=f"sigma_{cid}_{s}")
                        m.addConstr(self.J[s][cid] <= self.benchmark[s][cid] + self.slack[(cid, s)], name=f"IR_{cid}_{s}")
                    else:
                        self._guarded(s, self.J[s][cid] <= self.benchmark[s][cid], f"IR_{cid}_{s}")
            else:
                e_J = gp.quicksum(self.pi[s] * self.J[s][cid] for s in range(N))
                e_bench = float(sum(self.pi[s] * self.benchmark[s][cid] for s in range(N)))
                if self.ir_soft:
                    self.slack[cid] = m.addVar(name=f"sigma_{cid}")
                    m.addConstr(e_J <= e_bench + self.slack[cid], name=f"IR_{cid}")
                else:
                    m.addConstr(e_J <= e_bench, name=f"IR_{cid}")

    def _cap(self):
        """Protected cap: no exceedance in any hour of scenario s (the soft cap and its penalty stay otherwise)."""
        if "cap" not in self.protect:
            return
        for s in range(self.N):
            exc = self.gurobi.addVar(name=f"X_{s}")
            self.gurobi.addConstr(exc == self.P_exc[s].sum())
            self._guarded(s, exc <= 0, f"capCC_{s}")

    # ------------------------------------------------------------------ helpers
    def _name(self, price_groups) -> str:
        """SDP^{E|CVaR}_{expectation|scenario|CC}: e.g. "E", "CVaR0.9(w=1)", "E,CC(eps=0.1;bb,ir)"."""
        name = "E" if self.objective_kind == "expected" else f"CVaR{self.cvar_alpha:g}(w={self.cvar_weight:g})"
        if self.constraints == "scenario":
            name += f",all({';'.join(self.protect)})"
        elif self.constraints == "chance":
            name += f",CC(eps={self.epsilon:g};{';'.join(self.protect)})"
        name += {"cap": ",cap", "bb": ",BB", "bb_ir": f",BB,IR({self.ir_benchmark}{',soft' if self.ir_soft else ''})"}[
            self.requirements]
        if price_groups != "uniform":
            name += f",{price_groups if isinstance(price_groups, str) else 'groups'}"
        return name

    def size(self) -> dict[str, int]:
        """Number of scenarios, members, variables, binaries, complementarity pairs and constraints of the MILP."""
        m = self.gurobi
        m.update()
        return {"scenarios": self.N, "members": len(self.members), "variables": m.NumVars, "binaries": m.NumBinVars,
                "complementarities": len(self.comp.pairs), "constraints": m.NumConstrs,
                "indicator constraints": m.NumGenConstrs}

    # ------------------------------------------------------------------ solve
    def _complete_start(self, time_limit: float) -> bool:
        """Phase 1 of the warm start: fix the prices at start_prices and solve what is left (the members' responses and
        ties, the meter, the chance binaries) for at most time_limit seconds. A feasible point of this restricted MILP
        is a complete feasible solution of SDP, which is then passed as MIP start for phase 2 with free prices.
        Gurobi's own completion of a start that only gives the prices often fails when budget balance is an equality
        and the cap is protected. Returns True if a complete start was found."""
        if self.start_prices is None or time_limit <= 0:
            return False
        m = self.gurobi
        limit = m.Params.TimeLimit
        for g, x in self.x.items():
            p = self.start_prices[g] if isinstance(self.start_prices, dict) else self.start_prices
            p = np.clip(np.asarray(p, dtype=float), self.price_lo, self.price_hi)
            x.LB, x.UB = p, p
        m.Params.TimeLimit = time_limit
        m.optimize()
        found = m.SolCount > 0
        values = [v.X for v in m.getVars()] if found else None
        for x in self.x.values():
            x.LB, x.UB = self.price_lo, self.price_hi
        m.Params.TimeLimit = limit
        m.reset()
        if found:
            for v, val in zip(m.getVars(), values):
                v.Start = val
        else:
            PricingModel._warm_start(self)
        return found

    def solve(self, complete_start: float = 0.0) -> StochasticResult:
        """Solve the MILP and collect the prices and, per scenario, the anticipated responses and their metrics.
        complete_start: seconds for phase 1 of the warm start (_complete_start), taken from the time limit."""
        m = self.gurobi
        size = self.size()
        start = time.time()
        if complete_start > 0 and self.start_prices is not None:
            self.start_completed = self._complete_start(min(complete_start, m.Params.TimeLimit / 2))
            m.Params.TimeLimit = max(1.0, m.Params.TimeLimit - (time.time() - start))
        m.optimize()
        runtime = time.time() - start
        res = self._collect(size, runtime)
        if self.min_surplus and res.feasible:
            res = self._min_surplus_stage(res, size)
        return res

    def _min_surplus_stage(self, first: StochasticResult, size: dict, tol: float = 1e-3, time_limit: float = 120):
        """Second stage (min_surplus): with every binary fixed at the MILP's solution the model is a linear program in
        the prices, duals and continuous responses; minimize the expected surplus keeping the expected cost within tol.
        Returns the first-stage result unchanged if the stage fails."""
        m = self.gurobi
        start = time.time()
        cost = float(self.expected_cost.getValue())
        for v in m.getVars():
            if v.VType == GRB.BINARY:
                v.LB = v.UB = round(v.X)
        m.addConstr(self.expected_cost <= cost + tol, name="keep_cost")
        m.setObjective(gp.quicksum(self.pi[s] * (self.payments[s] - self.dso_bill[s]) for s in range(self.N)),
                       GRB.MINIMIZE)
        m.Params.TimeLimit = time_limit
        m.optimize()
        if m.SolCount == 0:
            first.checks["surplus stage"] = f"failed (status {m.Status})"
            return first
        res = self._collect(size, first.runtime + time.time() - start, status=first.status)
        res.objective, res.gap, res.bound = first.objective, first.gap, first.bound   # of the welfare MILP
        res.checks["surplus stage"] = (f"E[surplus] {sum(r['probability'] * r['surplus'] for r in first.records):.3f}"
                                       f" -> {m.ObjVal:.3f} DKK")
        return res

    def resolve_margin(self, first: StochasticResult, margin: float, size: dict) -> StochasticResult:
        """After solve() with min_surplus (binaries fixed, linear program): change the safety margin of every protected
        budget constraint to `margin` and minimize the expected surplus again. Same response pattern, other prices."""
        m = self.gurobi
        m.update()
        for s in range(self.N):
            m.getConstrByName(f"BB_{s}").RHS = margin
        start = time.time()
        m.optimize()
        if m.SolCount == 0:
            return StochasticResult(self.variant, f"margin {margin:g}: status {m.Status}", size=size, probability=self.pi)
        res = self._collect(size, time.time() - start, status=first.status)
        res.objective, res.gap, res.bound = first.objective, first.gap, first.bound
        res.checks["surplus stage"] = f"margin {margin:g}: E[surplus] {m.ObjVal:.3f} DKK (LP, pattern of {self.bb_margin:g})"
        return res

    def _collect(self, size: dict, runtime: float, status: str | None = None) -> StochasticResult:
        """Read the current solution of the Gurobi model into a StochasticResult."""
        m = self.gurobi
        status = status or {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time limit", GRB.INFEASIBLE: "infeasible",
                            GRB.INF_OR_UNBD: "infeasible"}.get(m.Status, f"gurobi status {m.Status}")
        bound = m.ObjBound if m.IsMIP and m.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT) else None
        res = StochasticResult(self.variant, status, runtime=runtime, size=size, bound=bound, probability=self.pi)
        if m.SolCount == 0:
            return res
        res.objective, res.gap = m.ObjVal, (m.MIPGap if m.IsMIP else 0.0)
        res.prices = {g: x.X for g, x in self.x.items()}
        res.member_price = {cid: res.prices[self.group[cid]] for cid in self.members}
        res.violated = None if self.z is None else np.round(self.z.X).astype(int)
        res.var = None if self.eta is None else self.eta.X
        sd = 0.0
        for s, sc in enumerate(self.scenarios):
            fol = self.follower[s]
            schedule = {cid: {k: v.X for k, v in f["primal"].items()} for cid, f in fol.items()}
            own = {cid: float(np.asarray(f["own_cost"].getValue()).sum()) if not isinstance(f["own_cost"], float)
                   else f["own_cost"] for cid, f in fol.items()}
            rec = _record(self, sc, s, res.member_price, schedule, own, self.P_imp[s].X, self.P_exp[s].X,
                          self.P_exc[s].X)
            rec["violated"] = None if res.violated is None else int(res.violated[s])
            rec["ir_slack"] = sum(v.X for k, v in self.slack.items() if isinstance(k, tuple) and k[1] == s)
            res.records.append(rec)
            sd = max(sd, max(abs(self.J[s][cid].X - rec["member_cost"][cid]) for cid in fol))
        res.checks = {
            "strong duality residual [DKK]": sd,
            "complementarity residual": self.comp.worst_residual(),
            "pairs at big-M": len(self.comp.at_big_m()),
        }
        return res

    def verify_best_responses(self, res: StochasticResult) -> float:
        """Largest gap (DKK), over members and scenarios, between the cost the manager anticipated and the optimum of
        the member's own LP at the posted prices (0 when every anticipated schedule is a best response)."""
        gap = 0.0
        for s, sc in enumerate(self.scenarios):
            for mem in sc.members:
                cid = mem.consumer_id
                gap = max(gap, abs(res.records[s]["member_cost"][cid] - best_response(mem, res.member_price[cid], self.T)["cost"]))
        return gap


# ======================================================================================================================
# Metrics of one scenario, and the evaluation of posted prices on any set of scenarios
# ======================================================================================================================
def _record(model, sc: Scenario, s: int, member_price: dict, schedule: dict, own: dict, P_imp, P_exp, P_exc) -> dict:
    """Metrics of scenario s for the given responses. `model` provides p_imp, p_exp, alpha, cap, benchmark, com."""
    p = model.com.energy_price
    members = {mem.consumer_id: mem for mem in sc.members}
    payment = {cid: float(member_price[cid] @ schedule[cid]["q"]) for cid in schedule}
    member_cost = {cid: payment[cid] + own[cid] for cid in schedule}
    P_exc = np.maximum(0.0, P_imp - model.cap)                     # exact exceedance (the MILP may only bound it)
    cost = {
        "energy": float(p @ (P_imp - P_exp)),
        "tariffs": float((model.p_imp - p) @ P_imp + (p - model.p_exp) @ P_exp),
        "penalty": float(model.alpha * P_exc.sum()),
        "disutility": sum(members[c].linear_disutility * (h["d_plus"] + h["d_minus"]).sum() for c, h in schedule.items()),
        "pv": sum(members[c].pv_marginal_cost * h.get("q_pv_hours", h.get("q_pv", np.zeros(1))).sum()
                  for c, h in schedule.items()),
    }
    cost["total"] = sum(cost.values())
    dso_bill = cost["energy"] + cost["tariffs"] + cost["penalty"]
    bench = model.benchmark[s] if model.benchmark and model.benchmark[s] else {}
    ir_violation = {cid: max(0.0, member_cost[cid] - bench[cid]) for cid in bench}
    return {
        "scenario": sc.id, "probability": sc.probability, "cost": cost, "dso_bill": dso_bill,
        "payments": sum(payment.values()), "surplus": sum(payment.values()) - dso_bill,
        "member_cost": member_cost, "payment": payment, "benchmark": bench, "ir_violation": ir_violation,
        "exceedance": float(P_exc.sum()), "hours_above_cap": int((P_exc > 1e-6).sum()), "peak": float(P_imp.max()),
        "P_imp": P_imp, "P_exp": P_exp, "q": {cid: h["q"] for cid, h in schedule.items()},
        "C_cost": float(model.J_C[s]) if getattr(model, "J_C", None) is not None else None,
    }


class Evaluator:
    """Evaluates posted prices on one fixed set of scenarios (in-sample or out-of-sample). The IR benchmark and the
    central dispatch C of every scenario do not depend on the prices: they are computed once here and reused for every
    model that is evaluated on the same set (common random numbers)."""

    def __init__(self, com, scenarios: list[Scenario], ir_benchmark: str | None = "R", discount=None, penalty=None,
                 cap=None):
        terms = dict(discount=discount, penalty=penalty, cap=cap)
        base = CommunityModel(com, "C", **terms)
        self.com, self.scenarios = com, scenarios
        self.p_imp, self.p_exp, self.alpha, self.cap = base.p_imp, base.p_exp, base.alpha, base.cap
        self.benchmark = ([PricingModel.benchmarks(s.community(com), ir_benchmark, **terms) for s in scenarios]
                          if ir_benchmark else None)
        self.J_C = np.array([CommunityModel(s.community(com), "C", **terms).solve().cost["total"] for s in scenarios])

    def evaluate(self, prices, groups: dict[str, str] | str = "uniform") -> list[dict]:
        """The members respond to the prices in every scenario (respond(), optimistic ties); one record per scenario.

        prices   {group: x_t} as in StochasticResult.prices / PricingResult.prices, or one array (uniform price)
        groups   "uniform" or {consumer_id: group} (the price groups of the model the prices come from)"""
        if isinstance(prices, np.ndarray):
            prices = {"all": prices}
        group = {m.consumer_id: "all" for m in self.com.members} if groups == "uniform" else groups
        member_price = {cid: np.asarray(prices[g], dtype=float) for cid, g in group.items()}
        out = []
        for s, sc in enumerate(self.scenarios):
            schedule, own, P_imp, P_exp, P_exc, tie = respond(self.com, sc, member_price, self)
            out.append(_record(self, sc, s, member_price, schedule, own, P_imp, P_exp, P_exc))
            out[-1]["tie_break"] = tie
        return out


def respond(com, scenario: Scenario, member_price: dict, model, tol: float = 1e-6):
    """Every member's best response to the posted prices in one scenario, ties broken for the community (optimistic):
    min D + sum_i K_i over the members' feasible sets, with every member's own cost within a tolerance of its LP optimum
    (tol + 1e-7 |J_i|, loosened twice by a factor 100 if the LP is numerically infeasible). If it still fails, every
    member keeps the response of its own LP (ties broken by the solver) and the record is flagged ("tie_break").
    Returns schedule, own cost, P^imp, P^exp, P^exc and the tie-break used."""
    T = len(com.energy_price)
    best = {mem.consumer_id: best_response(mem, member_price[mem.consumer_id], T) for mem in scenario.members}
    for factor in (1.0, 1e2, 1e4):
        m = gp.Model("respond", env=_env())
        variables, own = {}, {}
        for mem in scenario.members:
            cid = mem.consumer_id
            variables[cid], _, own[cid] = add_member(m, mem, T)
            J = best[cid]["cost"]
            m.addConstr(member_price[cid] @ variables[cid]["q"] + own[cid] <= J + factor * (tol + 1e-7 * abs(J)))
        P_imp, P_exp, P_exc = m.addMVar(T), m.addMVar(T), m.addMVar(T)
        m.addConstr(P_imp - P_exp == sum(v["q"] for v in variables.values()))
        m.addConstr(P_imp - P_exc <= model.cap)
        D = model.p_imp @ P_imp - model.p_exp @ P_exp + model.alpha * P_exc.sum()
        m.setObjective(D + sum(own.values()), GRB.MINIMIZE)
        m.optimize()
        if m.Status == GRB.OPTIMAL:
            schedule = {cid: {k: v.X for k, v in var.items()} for cid, var in variables.items()}
            own_value = {cid: float(c.getValue()) for cid, c in own.items()}
            return schedule, own_value, P_imp.X, P_exp.X, P_exc.X, ("optimistic" if factor == 1.0 else f"optimistic x{factor:g}")
    # fallback: every member's own LP solution, the meter computed from it
    schedule = {cid: b["schedule"] for cid, b in best.items()}
    own_value = {cid: b["own_cost"] for cid, b in best.items()}
    net = sum(sch["q"] for sch in schedule.values())
    P_imp, P_exp = np.maximum(net, 0.0), np.maximum(-net, 0.0)
    return schedule, own_value, P_imp, P_exp, np.maximum(P_imp - model.cap, 0.0), "own LP"


def kkt_size(member, price_max: float = 12.625) -> dict[str, int]:
    """Variables, binaries and constraints that one member adds to SDP in one scenario (its KKT system, big-M)."""
    m = gp.Model("size", env=_env())
    x = m.addMVar(len(member.energy_price), ub=price_max)
    comp = _Complementarity(m, "bigm", 50.0)
    add_member_kkt(m, member, x, comp, len(member.energy_price), price_max)
    m.update()
    return {"variables": m.NumVars - len(member.energy_price), "binaries": m.NumBinVars, "constraints": m.NumConstrs}


def _cvar(values: np.ndarray, pi: np.ndarray, alpha: float = 0.9) -> float:
    """CVaR_alpha of a discrete distribution: the probability-weighted mean of the worst 1 - alpha of the outcomes."""
    tail, mass, total = 1 - alpha, 0.0, 0.0
    for k in np.argsort(values)[::-1]:
        w = min(pi[k], tail - mass)
        if w <= 1e-15:
            break
        total += w * values[k]; mass += w
    return total / tail


def summarize(records: list[dict], tol: float = 1e-3, alpha: float = 0.9) -> dict:
    """Distribution of the community cost and of its parts, and frequency and magnitude of the violations, over a set
    of scenario records (probability-weighted; DKK, kWh): mean, 5/50/95 % quantiles and CVaR_alpha of the cost; mean and
    95 % quantile of every part; share of scenarios with a budget deficit, an IR violation (and mean number of members
    violated), a cap exceedance, or any of them; mean and largest deficit, IR violation and exceedance."""
    pi = np.array([r["probability"] for r in records]); pi = pi / pi.sum()
    cost = np.array([r["cost"]["total"] for r in records])
    deficit = np.array([max(0.0, -r["surplus"]) for r in records])
    ir = np.array([sum(r["ir_violation"].values()) for r in records])
    n_ir = np.array([sum(v > tol for v in r["ir_violation"].values()) for r in records])
    exc = np.array([r["exceedance"] for r in records])
    out = {"scenarios": len(records), "E[cost]": float(pi @ cost), "q05 cost": float(np.quantile(cost, 0.05)),
           "q50 cost": float(np.quantile(cost, 0.5)), "q95 cost": float(np.quantile(cost, 0.95)),
           f"CVaR{alpha:g} cost": _cvar(cost, pi, alpha), "max cost": float(cost.max())}
    for part in ("energy", "tariffs", "penalty", "disutility", "pv"):
        v = np.array([r["cost"][part] for r in records])
        out[f"E[{part}]"], out[f"q95 {part}"] = float(pi @ v), float(np.quantile(v, 0.95))
    out.update({
        "E[surplus]": float(pi @ np.array([r["surplus"] for r in records])),
        "P(deficit)": float(pi @ (deficit > tol)), "E[deficit]": float(pi @ deficit), "max deficit": float(deficit.max()),
        "P(IR violated)": float(pi @ (ir > tol)), "E[members violated]": float(pi @ n_ir), "E[IR violation]": float(pi @ ir),
        "max IR violation": float(ir.max()),
        "P(cap exceeded)": float(pi @ (exc > tol)), "E[exceedance]": float(pi @ exc), "max exceedance": float(exc.max()),
        "P(any violation)": float(pi @ ((deficit > tol) | (ir > tol) | (exc > tol))),
        "E[loss vs C]": float(pi @ (cost - np.array([r["C_cost"] for r in records]))) if records[0]["C_cost"] is not None else None,
    })
    return out
