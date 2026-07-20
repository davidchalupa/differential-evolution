import numpy as np

# ==========================================
# 1. ECONOMIC LOAD DISPATCH (ELD) SIMULATOR
# ==========================================

# We define 3 thermal generators.
# Coefficients format: [a, b, c, e, f, P_min, P_max]
# a, b, c: Quadratic cost coefficients (base fuel cost)
# e, f: Valve-point effect coefficients (creates the non-differentiable ripples)
# P_min, P_max: Physical limits of power output in Megawatts (MW)

GENERATORS = np.array([
    [0.00156, 7.92, 561, 300, 0.0315, 100, 600],  # Generator 1
    [0.00194, 7.85, 310, 200, 0.0420, 50, 400],  # Generator 2
    [0.00482, 7.97, 78, 150, 0.0630, 50, 200]  # Generator 3
])


def calculate_grid_cost(power_outputs, target_demand):
    """
    Calculates the total fuel cost of the current power output configuration.
    Includes a heavy penalty if the generators fail to meet the exact city demand.
    """
    total_cost = 0.0
    total_generated = 0.0

    for i in range(len(GENERATORS)):
        a, b, c, e, f, p_min, p_max = GENERATORS[i]
        P = power_outputs[i]

        # 1. Standard Quadratic Cost (Smooth curve)
        smooth_cost = a * (P ** 2) + b * P + c

        # 2. Valve-Point Loading Effect (Non-smooth ripple)
        # Modeled mathematically as an absolute sine wave overlay.
        valve_ripple_cost = abs(e * np.sin(f * (p_min - P)))

        total_cost += (smooth_cost + valve_ripple_cost)
        total_generated += P

    # 3. Penalty for Missing the Grid Demand (Power Balance Constraint)
    # The grid MUST exactly meet demand. If generation != demand, we add a massive
    # cost penalty so the algorithm rapidly learns to satisfy this physical law.
    penalty_weight = 10000.0
    demand_miss = abs(total_generated - target_demand)

    return total_cost + (penalty_weight * demand_miss)


# ==========================================
# 2. DIFFERENTIAL EVOLUTION OPTIMIZER
# ==========================================
def run_economic_dispatch_de(target_demand, pop_size=50, max_gen=200, F=0.8, CR=0.9):
    """
    Finds the optimal megawatt output for each generator to minimize total cost.
    """
    bounds = [(gen[5], gen[6]) for gen in GENERATORS]  # Extract P_min, P_max
    dimensions = len(bounds)

    # 1. Initialize Population randomly within the generators' physical limits
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    population = lower + np.random.rand(pop_size, dimensions) * (upper - lower)

    # Evaluate Initial Population
    fitness = np.array([calculate_grid_cost(ind, target_demand) for ind in population])

    # 2. Evolution Loop
    for generation in range(max_gen):
        for i in range(pop_size):

            # Step A: MUTATION
            candidates = [idx for idx in range(pop_size) if idx != i]
            a_idx, b_idx, c_idx = np.random.choice(candidates, 3, replace=False)

            mutant = population[a_idx] + F * (population[b_idx] - population[c_idx])
            mutant = np.clip(mutant, lower, upper)

            # Step B: CROSSOVER
            crossover_mask = np.random.rand(dimensions) < CR
            crossover_mask[np.random.randint(dimensions)] = True  # Ensure at least 1 mutation
            trial = np.where(crossover_mask, mutant, population[i])

            # Step C: SELECTION
            trial_fitness = calculate_grid_cost(trial, target_demand)
            if trial_fitness < fitness[i]:
                population[i] = trial
                fitness[i] = trial_fitness

        if generation % 50 == 0:
            best_idx = np.argmin(fitness)
            print(
                f"Gen {generation:3d} | Cost: ${fitness[best_idx]:.2f} / hr | Outputs: {np.round(population[best_idx], 1)} MW")

    best_idx = np.argmin(fitness)
    return population[best_idx], fitness[best_idx]


# ==========================================
# 3. EXECUTION
# ==========================================
if __name__ == "__main__":
    CITY_DEMAND = 850.0  # The city requires exactly 850 MW of power

    print(f"Optimizing Grid for a Demand of {CITY_DEMAND} MW...\n")
    best_outputs, min_cost = run_economic_dispatch_de(
        target_demand=CITY_DEMAND,
        pop_size=60,
        max_gen=300
    )

    print("\n--- OPTIMAL DISPATCH FOUND ---")
    for i, output in enumerate(best_outputs):
        print(f"Generator {i + 1}: {output:>6.2f} MW")

    print(f"Total Output: {sum(best_outputs):>6.2f} MW")
    print(f"Total Hourly Fuel Cost: ${min_cost:.2f}")
