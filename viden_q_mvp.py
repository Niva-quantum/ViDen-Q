"""
ViDen-Q MVP — Dengue Resource Allocation for One Province
============================================================

CORE FEATURE (the MVP slice):
  Input:  district-level dengue case data for ONE province
  Model:  simplified risk scoring (SEIR-inspired) -> QUBO optimizer
  Output: which districts get which resource bundle, given a budget

This is deliberately small in scope:
  - ONE province only (not all 63)
  - Risk score computed once (not a live SEIR simulation)
  - Classical QUBO solver (dimod's exact solver / simulated annealing)
    -- this matches your "quantum-inspired, classical-validated" framing
    -- swap in LeapHybridSampler later once this pipeline works

Run this file directly to see the full pipeline end-to-end:
    python viden_q_mvp.py
"""

import dimod
import numpy as np
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# STEP 1: SYNTHETIC PROVINCE DATA
# ---------------------------------------------------------------------------
# Standing in for real case data until your team gets access to real
# province-level surveillance numbers. Replace this dict with real data
# later -- nothing downstream needs to change.

PROVINCE_NAME = "Dong Nai (synthetic example)"

DISTRICTS = {
    # district_name: (recent_case_count, population_thousands)
    "Bien Hoa":        (420, 1100),
    "Long Khanh":      (95,  170),
    "Trang Bom":       (140, 320),
    "Vinh Cuu":        (60,  180),
    "Xuan Loc":        (75,  220),
    "Dinh Quan":       (50,  210),
    "Cam My":          (40,  170),
    "Long Thanh":      (180, 290),
}

# Resource bundles available to assign (mirrors your 4-bundle-type setup,
# simplified to one bundle type per district for the MVP).
# Each bundle costs a fixed amount and has an "effectiveness" multiplier.
RESOURCE_BUNDLE = {
    "name": "Vector control + clinical support team",
    "cost": 10,          # arbitrary budget units per district deployed
    "effectiveness": 1.0,
}

TOTAL_BUDGET = 40  # can afford 4 out of 8 districts -- forces real tradeoffs


# ---------------------------------------------------------------------------
# STEP 2: SIMPLIFIED RISK SCORE (stand-in for full SEIR model)
# ---------------------------------------------------------------------------
# Full ViDen-Q uses a proper SEIR simulation per province. For the MVP,
# we compress that into a single risk score per district:
#
#   risk = cases_per_capita  (normalized 0-1 across districts)
#
# This is intentionally simple -- the real SEIR output would plug in here
# as a drop-in replacement, feeding the same "risk score per district"
# interface into the QUBO step below.

@dataclass
class DistrictRisk:
    name: str
    cases: int
    population_thousands: int
    risk_score: float  # normalized 0-1


def compute_risk_scores(districts: dict) -> list[DistrictRisk]:
    cases_per_capita = {
        name: cases / pop for name, (cases, pop) in districts.items()
    }
    max_rate = max(cases_per_capita.values())
    min_rate = min(cases_per_capita.values())
    spread = max_rate - min_rate if max_rate != min_rate else 1.0

    results = []
    for name, (cases, pop) in districts.items():
        rate = cases_per_capita[name]
        normalized = (rate - min_rate) / spread
        results.append(DistrictRisk(name, cases, pop, round(normalized, 3)))
    return results


# ---------------------------------------------------------------------------
# STEP 3: QUBO FORMULATION
# ---------------------------------------------------------------------------
# Decision variable: x_i = 1 if district i receives the resource bundle, 0 otherwise
#
# Objective: MAXIMIZE total risk-weighted coverage
#            = minimize  -sum( risk_i * x_i )
#
# Constraint: total cost <= TOTAL_BUDGET
#            encoded as a penalty term (quadratic penalty method,
#            same approach from your QWorld Day 8 material)
#
#   penalty = P * ( sum(cost_i * x_i) - TOTAL_BUDGET )^2   [only when over budget]
#
# For a binary knapsack-style constraint, we use the standard "soft" penalty:
# this approximates the constraint and is fine for an MVP. For higher
# fidelity later, switch to slack-variable encoding (proper inequality
# handling) -- this is one good "next iteration" task for the team.

def build_qubo(districts_risk: list[DistrictRisk], budget: int, bundle_cost: int,
               penalty_strength: float = 2.0) -> dimod.BinaryQuadraticModel:

    bqm = dimod.BinaryQuadraticModel(vartype=dimod.BINARY)

    # --- Objective: reward covering high-risk districts ---
    for d in districts_risk:
        # Negative because dimod minimizes; we want to MAXIMIZE risk coverage
        bqm.add_variable(d.name, -d.risk_score)

    # --- Budget constraint as penalty: (sum(cost_i * x_i) - budget)^2 ---
    # Expand the square: sum(cost_i^2 * x_i) + 2*sum_{i<j}(cost_i*cost_j*x_i*x_j)
    #                     - 2*budget*sum(cost_i*x_i) + budget^2 (constant, dropped)
    names = [d.name for d in districts_risk]

    for name in names:
        # linear terms from cost_i^2 and -2*budget*cost_i
        linear_contrib = penalty_strength * (bundle_cost**2 - 2 * budget * bundle_cost)
        bqm.add_linear(name, linear_contrib)

    for i, name_i in enumerate(names):
        for name_j in names[i + 1:]:
            quad_contrib = penalty_strength * (2 * bundle_cost * bundle_cost)
            bqm.add_quadratic(name_i, name_j, quad_contrib)

    return bqm


# ---------------------------------------------------------------------------
# STEP 4: SOLVE
# ---------------------------------------------------------------------------

def solve_qubo(bqm: dimod.BinaryQuadraticModel):
    # MVP solver: exact for small problems (<=8 districts is well within range)
    # Swap this line for dwave.system.LeapHybridSampler() once you have
    # D-Wave Leap access set up -- the rest of the pipeline doesn't change.
    sampler = dimod.ExactSolver()
    sampleset = sampler.sample(bqm)
    return sampleset.first


# ---------------------------------------------------------------------------
# STEP 5: RUN THE FULL PIPELINE
# ---------------------------------------------------------------------------

def main():
    print(f"=== ViDen-Q MVP: Resource Allocation for {PROVINCE_NAME} ===\n")

    # 1. Risk scoring
    risk_results = compute_risk_scores(DISTRICTS)
    print("Step 1: District risk scores (synthetic, SEIR-stand-in)")
    print("-" * 60)
    for d in sorted(risk_results, key=lambda x: -x.risk_score):
        print(f"  {d.name:<14} cases={d.cases:<5} pop(k)={d.population_thousands:<6} risk={d.risk_score}")

    # 2. Build QUBO
    bqm = build_qubo(risk_results, TOTAL_BUDGET, RESOURCE_BUNDLE["cost"])
    print(f"\nStep 2: QUBO built -- {len(bqm.variables)} binary variables, "
          f"budget={TOTAL_BUDGET}, bundle cost={RESOURCE_BUNDLE['cost']} each")

    # 3. Solve
    print("\nStep 3: Solving (classical exact solver -- swap for LeapHybridSampler later)")
    result = solve_qubo(bqm)
    assignment = result.sample
    energy = result.energy

    # 4. Report
    selected = [name for name, val in assignment.items() if val == 1]
    total_cost = len(selected) * RESOURCE_BUNDLE["cost"]
    risk_lookup = {d.name: d.risk_score for d in risk_results}
    covered_risk = sum(risk_lookup[name] for name in selected)

    print("\n" + "=" * 60)
    print("RESULT: Recommended resource allocation")
    print("=" * 60)
    if selected:
        for name in sorted(selected, key=lambda n: -risk_lookup[n]):
            print(f"  -> {RESOURCE_BUNDLE['name']} deployed to: {name} (risk={risk_lookup[name]})")
    else:
        print("  No districts selected -- check budget/cost parameters.")

    print(f"\nTotal cost used:   {total_cost} / {TOTAL_BUDGET} budget units")
    print(f"Total risk covered: {round(covered_risk, 3)}")
    print(f"QUBO energy:        {energy}")

    not_selected = [d.name for d in risk_results if d.name not in selected]
    if not_selected:
        print(f"\nDistricts NOT covered this cycle: {', '.join(not_selected)}")
        print("(these remain top priority for next allocation round)")


if __name__ == "__main__":
    main()
