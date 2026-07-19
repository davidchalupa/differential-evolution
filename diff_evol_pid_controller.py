import numpy as np


# ==========================================
# 1. THE REAL-WORLD SIMULATION (CRUISE CONTROL)
# ==========================================
def simulate_cruise_control(pid_gains):
    """
    Simulates a car's cruise control trying to reach 25 m/s (approx 90 km/h).
    Returns a "cost" score based on speed error and fuel efficiency.
    Lower cost is better.
    """
    Kp, Ki, Kd = pid_gains

    # Vehicle physical parameters
    mass = 1200.0  # Car mass in kg
    aero_drag = 40.0  # Aerodynamic drag coefficient
    max_force = 5000.0  # Engine maximum force in Newtons (Saturation)

    # Simulation parameters
    dt = 0.1  # Time step in seconds
    t_end = 30.0  # Total simulation time in seconds
    steps = int(t_end / dt)

    target_velocity = 25.0
    current_velocity = 0.0

    # PID state variables
    integral_error = 0.0
    prev_error = target_velocity - current_velocity

    # Cost tracking
    itae = 0.0  # Integral Time Absolute Error (penalizes late errors heavily)
    control_effort = 0.0  # Penalizes excessive engine force (fuel usage)

    for i in range(steps):
        t = i * dt
        error = target_velocity - current_velocity

        # Update PID terms
        integral_error += error * dt
        derivative_error = (error - prev_error) / dt

        # Calculate control signal (Engine Force)
        engine_force = (Kp * error) + (Ki * integral_error) + (Kd * derivative_error)

        # REAL WORLD CONSTRAINT: The engine can't output infinite force,
        # and it doesn't have reverse thrust (brakes aren't used here).
        engine_force = np.clip(engine_force, 0, max_force)

        # Vehicle dynamics: F_net = m * a
        # Net force = Engine force - Aerodynamic drag (drag increases with velocity)
        net_force = engine_force - (aero_drag * current_velocity)
        acceleration = net_force / mass

        # Update velocity
        current_velocity += acceleration * dt

        # Accumulate costs
        # 1. ITAE: Multiply absolute error by time (t) so late overshooting is penalized heavily
        itae += t * abs(error) * dt
        # 2. Control Effort: Penalize high force usage to encourage smooth acceleration
        control_effort += (engine_force ** 2) * dt

        prev_error = error

    # The final objective function combines both metrics.
    # We weigh control_effort lower so the primary goal remains reaching the speed.
    total_cost = itae + (0.0001 * control_effort)
    return total_cost


# ==========================================
# 2. DIFFERENTIAL EVOLUTION ALGORITHM
# ==========================================
def differential_evolution(objective_func, bounds, pop_size=20, max_gen=50, F=0.8, CR=0.9):
    """
    A from-scratch implementation of the DE/rand/1/bin algorithm.

    :param objective_func: The function to minimize.
    :param bounds: List of tuples defining (min, max) for each parameter.
    :param pop_size: Number of candidate solutions in the population.
    :param max_gen: Number of generations to run.
    :param F: Mutation factor (typically 0.5 to 1.0). Controls exploration.
    :param CR: Crossover probability (0.0 to 1.0). Controls inheritance.
    """
    dimensions = len(bounds)

    # 1. Initialize Population randomly within bounds
    lower_bounds = np.array([b[0] for b in bounds])
    upper_bounds = np.array([b[1] for b in bounds])

    # Create random population matrix of shape (pop_size, dimensions)
    population = lower_bounds + np.random.rand(pop_size, dimensions) * (upper_bounds - lower_bounds)

    # Evaluate initial population fitness
    fitness = np.array([objective_func(ind) for ind in population])

    # 2. Evolution Loop
    for generation in range(max_gen):
        for i in range(pop_size):

            # Step A: MUTATION
            # Pick 3 distinct random individuals that are NOT the current individual 'i'
            candidates = [idx for idx in range(pop_size) if idx != i]
            a, b, c = population[np.random.choice(candidates, 3, replace=False)]

            # Create the mutant vector: V = A + F * (B - C)
            mutant = a + F * (b - c)

            # Clip the mutant to ensure it stays within our defined physical bounds
            mutant = np.clip(mutant, lower_bounds, upper_bounds)

            # Step B: CROSSOVER (Recombination)
            # Decide which parameters to take from the mutant vs. the original individual
            crossover_mask = np.random.rand(dimensions) < CR

            # Ensure at least ONE parameter is mutated to prevent stagnation
            crossover_mask[np.random.randint(dimensions)] = True

            # Create the trial vector
            trial = np.where(crossover_mask, mutant, population[i])

            # Step C: SELECTION
            # Evaluate the trial vector
            trial_fitness = objective_func(trial)

            # If the trial vector is better (lower cost), it replaces the old individual
            if trial_fitness < fitness[i]:
                population[i] = trial
                fitness[i] = trial_fitness

        # Optional: Print progress every 10 generations
        if generation % 10 == 0:
            best_idx = np.argmin(fitness)
            print(
                f"Gen {generation} | Best Cost: {fitness[best_idx]:.2f} | Best PID: {np.round(population[best_idx], 2)}")

    # Return the absolute best solution found
    best_idx = np.argmin(fitness)
    return population[best_idx], fitness[best_idx]


# ==========================================
# 3. EXECUTION
# ==========================================
if __name__ == "__main__":
    # Define the search space bounds for Kp, Ki, Kd
    # E.g., Proportional gain between 0 and 1000
    parameter_bounds = [(0, 1000),  # Kp bounds
                        (0, 100),  # Ki bounds
                        (0, 100)]  # Kd bounds

    print("Starting Differential Evolution for Cruise Control PID Tuning...")
    best_gains, best_cost = differential_evolution(
        objective_func=simulate_cruise_control,
        bounds=parameter_bounds,
        pop_size=30,  # 30 concurrent candidate controllers
        max_gen=50,  # Run for 50 generations
        F=0.7,  # Standard mutation weight
        CR=0.9  # High crossover ensures aggressive optimization
    )

    print("\n--- OPTIMIZATION COMPLETE ---")
    print(f"Optimal Proportional Gain (Kp): {best_gains[0]:.2f}")
    print(f"Optimal Integral Gain (Ki):     {best_gains[1]:.2f}")
    print(f"Optimal Derivative Gain (Kd):   {best_gains[2]:.2f}")
    print(f"Final Minimum Cost Score:       {best_cost:.2f}")
