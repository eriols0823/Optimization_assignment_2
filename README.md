# An energy community as a flexibility provider

Code and data of **Group 14** (Alejandro López Bermejo, Erik Olsson, Ignacio Martí Plaza) for Assignment 2 of
*46750 Optimization in Modern Power Systems* (DTU, autumn 2026). The report is handed in on DTU Learn; this repository
reproduces every number, table and figure in it, with one command per experiment.

| Question | Model in the report | Implementation | Experiments |
|---|---|---|---|
| 1. Contracts | $\mathcal R$, $\mathcal I$, $\mathcal C$: one linear program | `CommunityModel` in `src/models.py` | `src/q1.py` |
| 2. Dynamic pricing | $\mathcal{DP}$: bilevel problem, reformulated as a MILP (KKT, big-M, strong duality) | `PricingModel` in `src/pricing.py` | `src/q2.py` |
| 3. Uncertain preferences | $\mathcal{SDP}$: scenario-based MILP, one KKT system per member and scenario | `StochasticPricingModel` in `src/stochastic.py` | `src/q3.py` |

Contents: [1. Setup](#1-setup) · [2. Reproducing the report](#2-reproducing-the-report) ·
[3. Code structure](#3-code-structure) · [4. Outputs](#4-outputs-results) · [5. Input data](#5-input-data) ·
[6. Using the models from Python](#6-using-the-models-from-python)

## 1. Setup

**Python environment** (either option installs the same packages):
```bash
python -m venv venv
venv\Scripts\activate               # Windows (macOS / Linux: source venv/bin/activate)
pip install -r requirements.txt
```
or `conda env create -f environment.yaml` and `conda activate 46750-a2`. Tested with Python 3.12, Gurobi 13.0.3,
numpy 2.5, pandas 3.0 and matplotlib 3.11 on Windows 11.

**Gurobi licence.** The restricted licence shipped with `gurobipy` (2000 variables and constraints) is enough for
Question 1 but not for Questions 2 and 3, whose MILPs have about 10 000 variables per scenario. Activate the free
[academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/) with `grbgetkey <key>` on the DTU
network or VPN.

**Check:** `python main.py` loads the base case (16 members, day d1) and prints a summary of the members, the cap and
the individual caps of model $\mathcal I$.

## 2. Reproducing the report

Run every command from the repository root. Each one prints its results and writes its tables (CSV, JSON) and figures
(PNG for viewing, PDF for the report) to `results/base/`. The `validate` commands print PASS or FAIL for every check.
Times are those of the laptop the report was made on (Intel i7-1065G7, 4 cores, Gurobi's default number of threads).

### Question 1: contracts

| Command | What it does | Outputs | Report | Time |
|---|---|---|---|---|
| `python main.py --q1 validate` | $\mathcal R$ reproduces the reference values of the contract file (cost, import, peak; energy above the cap over all optimal schedules); central dispatch without contract equals the members alone; $\mathcal C$ never costs more than $\mathcal I$; $\lambda_t$ lies in the range set by the state of each hour; no simultaneous import and export | printed | 1.4 | < 1 min |
| `python main.py --q1 base` | base case of $\mathcal R$, $\mathcal I$ and $\mathcal C$: costs and their parts, energy above the cap, members worse off | `q1_base_case.csv`, `q1_cost_parts.csv`, `q1_cost_change.csv`, `q1_drivers.csv` | 1.4 (base-case table) | < 1 min |
| `python main.py --q1 sweep` | $\mathcal I$ and $\mathcal C$ for 31 cap factors $f$ x 20 discounts $\beta^{\mathrm{DSO}}$ (620 points) | `q1_sweep.csv`, figures `q1_sweep_earnings`, `q1_sweep_flexibility` | 1.5 | 5 min |
| `python main.py --q1 settlement` | dual settlement of $\mathcal C$: payment, gain against $\mathcal R$ and $\mathcal I$ and flexibility of every member; $\lambda_t$, $\gamma_t$ and their range over all optimal duals; check $B=\sum_t\gamma_t\overline P^{\mathrm{DSO}}_t$ | `q1_settlement.csv`, `q1_internal_prices.csv`, figure `q1_settlement` | 1.6 | < 1 min |

### Question 2: dynamic pricing

| Command | What it does | Outputs | Report | Time |
|---|---|---|---|---|
| `python main.py --q2 validate` | $\mathcal{DP}^{\mathrm{cap}}$ reaches $J^{\mathcal C}$; strong-duality and complementarity residuals; every anticipated schedule is optimal in the member's own LP; $\lambda^{\mathcal C}$ is an optimal price; big-M against SOS1 | printed | 2.2 | 5 min |
| `python main.py --q2 steps` | the three steps (cap, + budget balance, + IR), soft IR, prices per asset class and per member, the stricter benchmark $\mathrm{IR}^{\mathcal{RI}}$, the fair and regularized refinement, who pays for congestion, exposure to the members' ties, and the numbers of the text that combine several models | `q2_steps.csv`, `q2_members.csv`, `q2_prices.csv`, `q2_congestion.csv`, `q2_exposure.csv`, `q2_facts.json`, figures `q2_prices`, `q2_members` | 2.4, 2.5 (exposure) | 50 min |
| `python main.py --q2 indifference` | indifferent member-hours at $\lambda^{\mathcal C}$ and the import if every member broke its ties against the manager (hour by hour and jointly over the day) | `q2_indifference.csv`, `q2_indifferent_member_hours.csv`, `q2_indifference_summary.json` | 2.5 | < 1 min |
| `python main.py --q2 sensitivity` | the three steps along the cap factor $f$: 3 runs x 11 values x 3 variants, 240 s per MILP | `q2_sensitivity_run{0,1,2}.csv`, `q2_sensitivity.csv`, figure `q2_sensitivity` | 2.6 (figure) | 2 h |
| `python main.py --q2 discount` | the same along the tariff discount $\beta^{\mathrm{DSO}}$: 3 runs x 7 values x 3 variants, 300 s per MILP | `q2_sensitivity_discount_run{0,1,2}.csv`, `q2_sensitivity_discount.csv`, `q2_discount_table.csv`, figure `q2_sensitivity_discount` | 2.6 (table) | 4 h |
| `python main.py --q2 infeasibility` | phase-1 MILP: the smallest IR violation of any uniform price; a positive bound would prove infeasibility | `q2_infeasibility.json` | 2.4 (step 3), App. E | 2 h |

### Question 3: uncertain preferences

| Command | What it does | Outputs | Report | Time |
|---|---|---|---|---|
| `python main.py --q3 validate` | $\mathcal{SDP}$ with the expected scenario is $\mathcal{DP}$; limit case (identical scenarios, $\theta\to1$); exactness and best responses with $N=2$; size of the model against $N$ | `q3_size.csv` | 3.2.3 (size table), 3.4 | 12 min |
| `python main.py --q3 scenarios` | draws and saves the in-sample and out-of-sample scenarios | `q3_scenarios.json`, `q3_scenarios.csv`, figure `q3_scenarios` | 3.1 | < 1 min |
| `python main.py --q3 exposure` | the deterministic prices ($\mathcal{DP}$ at $\theta=1$) and $\lambda^{\mathcal C}$ on the 100 out-of-sample scenarios | `q3_baseline_prices.csv`, `q3_exposure.csv`, `q3_exposure_scenarios.csv`, figure `q3_exposure` | 3.5 | 1 min |
| `python main.py --q3 compare --n 3 --time-limit 300` | $\mathcal{DP}$, $\mathcal{SDP}^{E}$, $\mathcal{SDP}^{\mathrm{CVaR}}$, $\mathcal{SDP}^{\mathrm{CC}}$ and $\mathcal{SDP}^{\mathrm{noDef}}$ in and out of sample | `q3_compare.csv`, `q3_compare_scenarios.csv`, `q3_compare_prices.csv`, figure `q3_compare` | 3.6 | 3 min |
| `python main.py --q3 nstudy` | $\mathcal{SDP}^{E}$ for $N=1,2,3,5,10$ (nested scenarios, 900 s per MILP) | `q3_nstudy.csv`, figure `q3_nstudy` | 3.7 | 3 min |
| `python main.py --q3 sweep --n 3 --time-limit 300` | safety margin $B^{\min}$ of the budget from 40 to 0 DKK ($\mathcal{SDP}^{\mathrm{noDef}}_{B^{\min}}$): one MILP at 40 DKK, then one LP per margin with its response pattern fixed | `q3_sweep_margin.csv`, figure `q3_sweep_margin` | 3.8 | 5 min |
| `python main.py --q3 sweep --parameter epsilon_cap --n 3 --time-limit 300` | chance-constrained cap $\mathcal{SDP}^{\mathrm{CC}}$ with $\varepsilon=0,1/3,2/3$ (the prices found with $\varepsilon=1/3$ are discussed in 3.6) | `q3_sweep_epsilon_cap.csv`, figure `q3_sweep_epsilon_cap` | 3.6 | 3 min |
| `python main.py --q3 conditions --n 3 --time-limit 300` | $\mathcal{DP}$, $\mathcal{SDP}^{E}$ and $\mathcal{SDP}^{\mathrm{CC}}$ for $\alpha^{\mathrm{DSO}}\in\{10,2\}$ and $\theta$ in $[0.8,1.2]$ or $[0.9,1.1]$ | `q3_conditions.csv`, figure `q3_conditions`, one `q3_compare_alpha<a>_<wide or narrow>*` set per cell, `q3_baseline_prices_alpha2.csv` | 3.9 | 8 min |

Options of the Question 3 commands: `--n` (in-sample scenarios of compare, sweep and conditions), `--time-limit`
(seconds per MILP, default 900), `--threads` (default: Gurobi's choice), `--parameter` (sweep: `margin`,
`epsilon_cap`, and two studies that are not in the report, `epsilon` for a chance-constrained budget and
`cvar_weight`).

### Notes on reproducibility

* **Linear programs** (Question 1, the members' responses and every evaluation of posted prices) are deterministic.
  Model $\mathcal C$ is solved with the dual simplex, so the dual prices are reproducible too; `--q1 settlement` shows
  that every payment is the same for all optimal duals.
* **Question 2 MILPs** often stop at their time limit, and a stopped run (seed, threads, machine) can return a
  different feasible point. Every such point is feasible, so the best one is a valid upper bound: the sensitivity
  studies run three times with Gurobi seeds 0, 1 and 2, and `q2.best_of_runs` keeps the best point per value and
  variant (column `run`). In `q2_discount_table.csv` a `*` marks the values proven optimal. On another machine the
  long commands can therefore end at slightly different points; the files in `results/base/` are those of the report.
* **Question 3 MILPs are cached.** Every solved model is stored in `results/base/q3_runs/`, one JSON file per model,
  named after a hash of its configuration, scenarios, time limit and threads. The repository ships the cache of the
  report, so the Question 3 commands read the prices, re-evaluate them on the scenarios and rebuild every table and
  figure. Type the commands as above (`--time-limit 300`, no `--threads`), otherwise the key changes and the models
  are solved again. A cached model that found no feasible point within its limit is reused as such; if its MIP start
  meets all its constraints in sample, that start is kept (status `start kept (...)`), exactly as when it was solved.
  The margin sweep caches its whole frontier (the MILP and the LPs of every margin) in one file. Delete `q3_runs/` to
  solve everything from scratch (several hours, and other stopping points of the time-limited MILPs).
* **Seeds.** Question 3: in-sample seed 1 (nested: the first $N$ of one draw of 10), out-of-sample seed 1001 with 100
  scenarios, the same for every model (`SEED_IN`, `SEED_OUT`, `N_OUT` in `src/q3.py`). Question 2: Gurobi seeds 0, 1, 2.
* The parameter values and solver settings of every experiment are listed in Appendix A of the report; in the code
  they are module-level constants of `src/q1.py`, `src/q2.py` and `src/q3.py` and default arguments of the model classes.

## 3. Code structure

```
main.py                   command line: one command per experiment (section 2)
src/
  models.py               Q1: CommunityModel, the models R, I and C as one parametrized LP; add_member builds X_i
  pricing.py              Q2: PricingModel, the pricing problem DP as one parametrized MILP; add_member_kkt (a member's
                          KKT system with derived big-M constants), best_response, tie_readings, response_range
  stochastic.py           Q3: StochasticPricingModel (one price vector, one KKT system per member and scenario),
                          Scenario, draw_scenarios, Evaluator (posted prices on any set of scenarios), summarize
  q1.py, q2.py, q3.py     the experiments of each question: one function per command, tables and figures saved
  plotstyle.py            one figure style for the whole report (colours per model, sizes at print width)
  data_loader.py          provided with the assignment, unchanged: load_community -> CommunityData
  scenario_generation.py  provided with the assignment, unchanged: the scenario rules of Question 3
data/                     input data as provided, unchanged (section 5)
results/base/             every output behind the report, the Q3 scenarios and the Q3 solver cache (section 4)
```

**One parametrized model per question.** Each question builds on the previous one instead of copying it:
`PricingModel` takes the contract terms and meter prices from `CommunityModel` and uses $\mathcal C$ as its welfare
bound and warm start, and `StochasticPricingModel` reuses the KKT builder, price groups and bounds of `PricingModel`
once per scenario. Every variant of the report is a switch (superscripts as in the report):

| Report | Code |
|---|---|
| $\mathcal R$, $\mathcal I$, $\mathcal C$ | `CommunityModel(com, "R" / "I" / "C", discount=, penalty=, cap=)` |
| $\mathcal{DP}^{\mathrm{cap}}$, $\mathcal{DP}^{\mathrm{BB}}$, $\mathcal{DP}^{\mathrm{BB,IR}}$ | `PricingModel(com, requirements="cap" / "bb" / "bb_ir")` |
| soft IR (slack $\sigma_i$, penalty $\rho$) | `ir_soft=True, ir_penalty=1e3` |
| benchmark $\mathrm{IR}^{\mathcal{RI}}$ | `ir_benchmark="RI"` |
| one price per asset class / per member | `price_groups="asset"` / `"member"` |
| fair and regularized refinement | `PricingModel.refine(result)` |
| phase-1 problem | `objective="violation"` |
| dispatch of $\mathcal C$ fixed | `fix_dispatch=C` |
| $\mathcal{SDP}^{E}$, $\mathcal{SDP}^{\mathrm{CVaR}}$ | `StochasticPricingModel(com, scenarios, objective="expected" / "cvar")` |
| $\mathcal{SDP}^{\mathrm{CC}}$, $\mathcal{SDP}^{\mathrm{noDef}}$, $\mathcal{SDP}^{\mathrm{noDef}}_{B^{\min}}$ | `constraints="chance" / "scenario", protect=("cap",) / ("bb",), epsilon=, bb_margin=` |

The configurations of the experiments are declared once: `STEP_VARIANTS` and `SENSITIVITY_VARIANTS` in `src/q2.py`,
`VARIANTS`, `SWEEPS`, `PENALTIES` and `UNCERTAINTY` in `src/q3.py`, the sweep grids at the top of each module.
Variations of the base case are built in code from the loaded objects (the data files are never edited): the cap
is scaled as contract cap x $f/1.3$, the discount and the penalty are arguments of the models, and the uncertainty is
set with `stochastic.uncertainty_spec`.

**Primal and dual values.** `CommunityModel.solve()` returns the schedules, the costs by part, the dual prices
$\lambda_t$ and $\gamma_t$ of $\mathcal C$ (`Result.price`, `Result.cap_price`) and the payments and budget of the
dual settlement. In Questions 2 and 3 the members' duals are variables of the MILP (`follower[...]["dual"]`).

**Built-in checks.** Besides the `validate` commands, every solution carries its own checks: `CommunityModel` asserts
that the cost parts add up to the objective; every `PricingResult` and `StochasticResult` reports the strong-duality
residual, the largest complementarity product and the pairs that reached a generic big-M (`checks`), and
`verify_best_responses` re-solves every member's own LP at the posted prices.

## 4. Outputs (`results/`)

`results/base/` holds every output of the commands in section 2, for the base community; file names start with the
question (`q1_`, `q2_`, `q3_`). Units are in the column names (DKK for one day, kWh, kW, DKK/kWh), and every figure is
saved as PNG and PDF. Files with more structure:

* `q2_facts.json`: the numbers of the Question 2 text that combine several models (room for IR under budget balance,
  an equal refund of the rent, which price schemes can sustain the dispatch of $\mathcal C$, highest dual price, export
  margin).
* `q2_sensitivity*.csv`: one row per value and variant; `run` is the run (Gurobi seed) the best point comes from.
* `q3_scenarios.json`: the scenarios of Question 3: `hyper-parameters` of the scaled Beta distribution (`lo`, `hi`,
  `mean`, `kappa`), `seed in-sample`, `seed out-of-sample`, `nested in-sample sizes`, and the lists `in-sample` (10)
  and `out-of-sample` (100), each scenario with its `id` and `theta` for every member. `q3_scenarios.csv` has the same
  scenarios with every member's daily minimum (kWh).
* `q3_compare*.csv` (and `q3_nstudy.csv`, `q3_sweep_*.csv`): one row per model; the prefixes `target`, `in` and `out`
  are the metrics of the MILP's own solution, re-evaluated on the in-sample set and on the out-of-sample set.
  `*_scenarios.csv` has one row per model and scenario, `*_prices.csv` the posted prices.
* `q3_runs/N<N>_<hash>.json`: the cache of the Q3 MILPs, one file per model run by the commands of section 2:
  `row` (status, gap, runtime, objective, bound, size), `groups`, `prices` (24 values per price group), `target`
  (in-sample metrics) and `violated` (scenarios given up by a chance constraint). The file of the margin sweep holds
  the list `runs`, one such entry per margin.

## 5. Input data

All input data is in `data/`, exactly as provided with the assignment (Assignment 1 conventions): every field name
carries its unit (`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`), ratios are fractions of the corresponding maximum,
every time series has 24 hourly values (hour 0 to 23), `null` means "not applicable", and a community file composes its
members from the shared catalogue by appliance ID. We use day `d1` and the base community throughout. No data was
added; the only generated data are the scenarios of Question 3 (section 4).

| File | Content |
|---|---|
| `appliance_params.json` | shared catalogue: the loads `FL_L1`-`FL_L4`, the PV system `PV_01_S` and the battery `BAT_01_S` |
| `bus_params.json` | the connection point: day-ahead prices of `d1` and `d2`, import tariff 0.5 and export tariff 0.4 DKK/kWh |
| `weekly_profiles.json` | days `d1`-`d7`: prices, PV availability and reference load factors |
| `params_community_base.json` | the base community: 16 members, one per slope class and asset class |
| `dso_contract_params.json` | the contract: discount $\beta^{\mathrm{DSO}}=0.75$, penalty $\alpha^{\mathrm{DSO}}=10$ DKK/kWh, cap 9.4 kW in every hour ($f=1.3$), the reference values of $\mathcal R$ and the shares of the individual contracts of $\mathcal I$ |
| `preference_uncertainty_params.json` | Question 3: the rules and default hyper-parameters of the uncertain preferences |
| `*.png`, `*.svg` | Figures 1-4 of the assignment text (schematics) |

### 5.1 The members and the base case

Every member is one Assignment 1 consumer with one load and an asset mix.

* **Load**: preferred hourly profile `reference_load[t]` = 3 kWh/h x `reference_load_capacity_factor[t]` (16.2 kWh/day
  on `d1`); at most 1 kWh of deviation per hour, so `load_lower_kWh[t]` = max(0, reference - 1) and `load_upper_kWh[t]`
  = min(3, reference + 1); a linear disutility $c^L$ on the absolute hourly deviation; and a daily minimum equal to the
  daily reference energy (16.2 kWh on `d1`). The slope sets how readily a member shifts:

  | Load | $c^L$ (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

* **Assets**: with or without PV (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh) and with
  or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge and discharge, efficiencies 0.95, initial state of charge
  50 %). We require the battery to end the day at least at its initial state of charge in every model.

**Base case** (`params_community_base.json`, day `d1`): 16 members, one per slope and asset class, 48 kW of connected
load, 24 kW of PV and 8 batteries. The ID carries the slope and the assets; `load_community("base")` returns the
members in the order of the table, row by row.

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

### 5.2 File structures

#### `appliance_params.json` (Assignment 1 format)

| Key | Content |
|---|---|
| `DERs[]` | `DER_id` (`PV_01_S`), `DER_type`, `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `min_total_energy_per_day_kWh` (16.17 on `d1`) and `min_total_energy_rule`, `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule`, `reference_load_capacity_factor[24]` (`d1`), `reference_hourly_profile_ratio_next_day[24]` (`d2`); utility and quadratic disutility `null` |
| `storages[]` | `storage_id` (`BAT_01_S`), `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The loader replaces the profiles of the catalogue by those of the day asked for.

#### `bus_params.json`

One bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4), `max_import_kW` /
`max_export_kW` (`null`: the cap of the contract bounds the import, not a physical limit),
`energy_price_DKK_per_kWh[24]` (`d1`), `energy_price_next_day_DKK_per_kWh[24]` (`d2`).

#### `weekly_profiles.json`

`base_day` (`"d1"`) and `days.<d>` for `d1`-`d7`: `name`, `energy_price_DKK_per_kWh[24]`,
`pv_hourly_profile_ratio[24]` (common to every PV system) and `reference_load_capacity_factor[24]` (common to the four
loads). `d1` and `d2` are the days of Assignment 1.

#### `params_community_base.json` (Assignment 1 case-file format)

`community_id`, `description`, and `consumers[]` (16 entries): `consumer_id`, `connection_bus` (`"Bus1"` for every
member: they share the meter) and `list_appliances` (optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally
`BAT_01_S`).

#### `dso_contract_params.json`

| Key | Content |
|---|---|
| `tariff_discount_ratio` | $\beta^{\mathrm{DSO}}=0.75$: the contract holder pays $(1-\beta^{\mathrm{DSO}})$ times the tariffs on its metered import and export |
| `penalty_DKK_per_kWh` | $\alpha^{\mathrm{DSO}}=10$ DKK per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]`, `capacity_limit_rule`, `capacity_limit_daily_energy_factor` | the cap $f E^{\mathcal R}/24$ in every hour, with $f=1.3$ and $E^{\mathcal R}$ the daily import of $\mathcal R$ (9.4 kW on `d1`) |
| `capacity_limits_by_day_kW.<d>` | the cap of every day `d1`-`d7` |
| `reference_model_R_by_day.<d>` | daily import, peak, cost and energy above the cap of $\mathcal R$, used by `--q1 validate` |
| `individual_contracts` | model $\mathcal I$: `rule`, `net_import_in_R_kWh_d1`, `share` and `share_by_day` (cap share $\kappa_i$ proportional to the member's net import in $\mathcal R$), `individual_capacity_limit_kW_d1`, `alternative_split_rules` (not used) |
| `export_capacity_limit_kW` | `null`: no export cap |

#### `preference_uncertainty_params.json` (Question 3)

The reference profile of every member is uncertain through one scaling parameter $\theta$ per member, drawn from a
scaled Beta distribution, $\theta = lo + (hi - lo)\,\mathrm{Beta}(a, b)$ with $a = \kappa\,(mean - lo)/(hi - lo)$ and
$b = \kappa - a$. The profile becomes $\rho_t^{\theta}$ and the daily minimum follows it. The file sets 5 scenarios on
$[0.8, 1.2]$ with mean 1 and $\kappa = 2$ (uniform), per-member overrides (none), the merging rule (`aligned`: joint
scenario $s$ takes draw $s$ of every member) and the sample sizes. The disutility slope can be made uncertain too
(`quantities.cL`), which we do not use. `src/scenario_generation.py` implements these rules; `stochastic.draw_scenarios`
calls it with the number of scenarios and the seed of each experiment.

## 6. Using the models from Python

From the repository root:
```python
from src.data_loader import load_community
from src.models import CommunityModel
from src.pricing import PricingModel
from src.stochastic import StochasticPricingModel, Evaluator, draw_scenarios, summarize

com = load_community("base")                              # day d1
C = CommunityModel(com, "C").solve()                      # central dispatch under the community contract
print(C.cost["total"], C.price, C.surplus)                # J^C, lambda_t, budget B

dp = PricingModel(com, requirements="bb_ir", ir_soft=True, price_groups="asset", time_limit=300)
r = dp.refine(dp.solve())                                 # DP^{BB,IR,asset}, fair and regularized
print(r.prices, r.ir_slack, r.checks)

scenarios = draw_scenarios(com, n=3, seed=1)
sdp = StochasticPricingModel(com, scenarios, requirements="bb", objective="expected", time_limit=300)
s = sdp.solve()
out_of_sample = draw_scenarios(com, n=100, seed=1001)
print(summarize(Evaluator(com, out_of_sample).evaluate(s.prices)))
```
