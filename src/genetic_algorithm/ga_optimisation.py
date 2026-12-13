import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from skopt import BayesSearchCV
from skopt.space import Real, Integer

plt.rcParams.update({
    'font.size': 18
})
# ============================================================
# 1. LOAD AND PREPARE DATA
# ============================================================

file_path = r'C:\Users\hp\Desktop\oil_data.xlsx'

df = pd.read_excel(file_path, sheet_name='Sheet1')

df.columns = [
    'Time (days)',
    'Gas Volume (scf/d)',
    'Oil Volume (stb/d)',
    'Water Volume (stb/d)',
    'GOR (scf/stb)',
    'WC (%)',
    'Gas Lift Inj Volume (MMscf/d)',
    'Casing Pressure (psia)',
    'Tubing Pressure (psia)',
    'Active Pressure (psia)',
    'Line Pressure (psia)',
    'Sandface Pressure (psia)'
]

df = df.dropna().sort_values('Time (days)').reset_index(drop=True)

# GOR is deliberately excluded because it may be derived
# from the oil and gas production targets. Include it only
# if it is independently available at prediction time and
# does not leak information from the targets.

feature_cols = [
    'Time (days)',
    'Water Volume (stb/d)',
    'WC (%)',
    'Gas Lift Inj Volume (MMscf/d)',
    'Casing Pressure (psia)',
    'Tubing Pressure (psia)',
    'Active Pressure (psia)',
    'Line Pressure (psia)',
    'Sandface Pressure (psia)'
]

target_cols = [
    'Oil Volume (stb/d)',
    'Gas Volume (scf/d)'
]

# Split chronologically BEFORE fitting the scalers.
split_idx = int(0.70 * len(df))

train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

X_train_raw = train_df[feature_cols]
X_test_raw = test_df[feature_cols]

y_oil_train_raw = train_df[['Oil Volume (stb/d)']]
y_gas_train_raw = train_df[['Gas Volume (scf/d)']]

y_oil_test_raw = test_df['Oil Volume (stb/d)'].to_numpy()
y_gas_test_raw = test_df['Gas Volume (scf/d)'].to_numpy()

# Fit scalers using training data only.
feature_scaler = MinMaxScaler()
target_scaler_oil = MinMaxScaler()
target_scaler_gas = MinMaxScaler()

X_train = feature_scaler.fit_transform(X_train_raw)
X_test = feature_scaler.transform(X_test_raw)

y_oil_train = target_scaler_oil.fit_transform(
    y_oil_train_raw
).ravel()

y_gas_train = target_scaler_gas.fit_transform(
    y_gas_train_raw
).ravel()

time_test = test_df['Time (days)'].to_numpy(dtype=float)

if len(time_test) < 2 or np.any(np.diff(time_test) <= 0):
    raise ValueError(
        "Test times must contain at least two strictly increasing values."
    )

# Index of the gas injection feature in the scaled matrix.
gas_inj_idx = feature_cols.index(
    'Gas Lift Inj Volume (MMscf/d)'
)

# Physical injection limits represented by the training data.
injection_min = feature_scaler.data_min_[gas_inj_idx]
injection_max = feature_scaler.data_max_[gas_inj_idx]

if injection_max <= injection_min:
    raise ValueError(
        "Gas injection has no variation in the training data."
    )


# ============================================================
# 2. TRAIN THE XGBOOST SURROGATE MODELS
# ============================================================

print("Training XGBoost models...")

search_space = {
    'n_estimators': Integer(50, 500),
    'max_depth': Integer(3, 10),
    'learning_rate': Real(0.01, 0.3),
    'subsample': Real(0.7, 1.0),
    'colsample_bytree': Real(0.7, 1.0)
}

tscv = TimeSeriesSplit(n_splits=3)


def train_xgboost_model(X, y, label):
    base_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=1
    )

    search = BayesSearchCV(
        estimator=base_model,
        search_spaces=search_space,
        n_iter=50,
        cv=tscv,
        scoring='neg_mean_absolute_error',
        n_jobs=1,
        random_state=42,
        refit=True
    )

    search.fit(X, y)

    print(f"\nBest parameters for {label}:")
    print(search.best_params_)
    print(f"Best CV MAE: {-search.best_score_:.6f}")

    return search.best_estimator_


model_oil = train_xgboost_model(
    X_train, y_oil_train, 'oil production'
)

model_gas = train_xgboost_model(
    X_train, y_gas_train, 'gas production'
)

print("\nXGBoost models trained successfully.")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def integrate_rate(rate, times):
    """
    Integrate a production-rate series over time.
    Assumes rate units are per day and time is in days.
    """
    return np.trapezoid(rate, x=times)


def calculate_gor(oil_rate, gas_rate, times):
    """
    Calculate overall GOR from integrated gas and oil production.
    Returns infinity if cumulative oil production is zero.
    """
    cumulative_oil = integrate_rate(oil_rate, times)
    cumulative_gas = integrate_rate(gas_rate, times)

    if cumulative_oil <= 0:
        return np.inf

    return cumulative_gas / cumulative_oil


def pointwise_gor(oil_rate, gas_rate):
    """Calculate GOR for plotting, leaving invalid points as NaN."""
    return np.divide(
        gas_rate,
        oil_rate,
        out=np.full_like(oil_rate, np.nan, dtype=float),
        where=oil_rate > 0
    )


# ============================================================
# 4. GENETIC ALGORITHM OPTIMISER
# ============================================================

class GeneticAlgorithmOptimizer:

    def __init__(
        self,
        model_oil,
        model_gas,
        feature_scaler,
        target_scaler_oil,
        target_scaler_gas,
        X_test,
        times,
        n_segments=8
    ):
        self.model_oil = model_oil
        self.model_gas = model_gas
        self.feature_scaler = feature_scaler
        self.target_scaler_oil = target_scaler_oil
        self.target_scaler_gas = target_scaler_gas

        self.X_test = X_test.copy()
        self.times = np.asarray(times, dtype=float)
        self.n_test = len(X_test)
        self.n_segments = n_segments

        self.gas_inj_idx = gas_inj_idx

    def create_injection_pattern(self, control_points):
        """Interpolate control points into a full injection pattern."""
        control_points = np.asarray(control_points, dtype=float)

        control_x = np.linspace(
            0, self.n_test - 1, self.n_segments
        )
        prediction_x = np.arange(self.n_test)

        return np.interp(
            prediction_x, control_x, control_points
        )

    def pattern_to_physical_units(self, pattern):
        """Convert normalised injection to MMscf/d."""
        return (
            injection_min
            + np.asarray(pattern) * (injection_max - injection_min)
        )

    def predict_production_with_pattern(self, pattern):
        """Predict oil and gas rates for a candidate pattern."""
        X_modified = self.X_test.copy()

        X_modified[:, self.gas_inj_idx] = pattern

        oil_scaled = self.model_oil.predict(X_modified)
        gas_scaled = self.model_gas.predict(X_modified)

        oil_pred = self.target_scaler_oil.inverse_transform(
            oil_scaled.reshape(-1, 1)
        ).ravel()

        gas_pred = self.target_scaler_gas.inverse_transform(
            gas_scaled.reshape(-1, 1)
        ).ravel()

        # Enforce non-negative rates for physical evaluation.
        # This clipping assumption should be disclosed in the thesis.
        oil_pred = np.maximum(oil_pred, 0.0)
        gas_pred = np.maximum(gas_pred, 0.0)

        return oil_pred, gas_pred

    def evaluate_solution(self, control_points):
        """Return production metrics for one candidate."""
        pattern = self.create_injection_pattern(control_points)

        oil_pred, gas_pred = (
            self.predict_production_with_pattern(pattern)
        )

        cumulative_oil = integrate_rate(
            oil_pred, self.times
        )

        cumulative_gas = integrate_rate(
            gas_pred, self.times
        )

        if cumulative_oil > 0:
            overall_gor = cumulative_gas / cumulative_oil
        else:
            overall_gor = np.inf

        return {
            'pattern': pattern,
            'oil_rate': oil_pred,
            'gas_rate': gas_pred,
            'cumulative_oil': cumulative_oil,
            'cumulative_gas': cumulative_gas,
            'overall_gor': overall_gor
        }

    def single_objective_fitness(self, control_points, mode):
        """Fitness for either maximum oil or minimum GOR."""
        result = self.evaluate_solution(control_points)

        if mode == 'max_oil':
            return -result['cumulative_oil']

        if mode == 'min_gor':
            return result['overall_gor']

        raise ValueError("Unknown single-objective mode.")

    @staticmethod
    def tournament_single(population, fitness, size=3):
        """Tournament selection for a scalar objective."""
        candidates = np.random.choice(
            len(population),
            size=min(size, len(population)),
            replace=False
        )

        winner = candidates[np.argmin(fitness[candidates])]
        return population[winner].copy()

    @staticmethod
    def sbx_crossover(parent1, parent2, eta=15):
        """Simulated binary crossover with bounded genes."""
        child1 = parent1.copy()
        child2 = parent2.copy()

        for j in range(len(parent1)):
            if np.random.random() > 0.5:
                continue

            if abs(parent1[j] - parent2[j]) < 1e-14:
                continue

            u = np.random.random()

            if u <= 0.5:
                beta = (2 * u) ** (1 / (eta + 1))
            else:
                beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))

            child1[j] = (
                0.5 * (
                    (1 + beta) * parent1[j]
                    + (1 - beta) * parent2[j]
                )
            )

            child2[j] = (
                0.5 * (
                    (1 - beta) * parent1[j]
                    + (1 + beta) * parent2[j]
                )
            )

        return (
            np.clip(child1, 0, 1),
            np.clip(child2, 0, 1)
        )

    @staticmethod
    def polynomial_mutation(
        individual, mutation_rate=0.1, eta=20
    ):
        """Polynomial mutation for genes bounded between zero and one."""
        child = individual.copy()

        for j in range(len(child)):
            if np.random.random() >= mutation_rate:
                continue

            u = np.random.random()

            if u < 0.5:
                delta = (
                    (2 * u) ** (1 / (eta + 1)) - 1
                )
            else:
                delta = (
                    1 - (2 * (1 - u)) ** (1 / (eta + 1))
                )

            child[j] = np.clip(child[j] + delta, 0, 1)

        return child

    def run_single_objective(
        self,
        mode,
        population_size=50,
        generations=100,
        mutation_rate=0.1,
        elitism_ratio=0.1
    ):
        """Run GA for maximum oil or minimum overall GOR."""
        np.random.seed(42)

        population = np.random.uniform(
            0, 1, (population_size, self.n_segments)
        )

        num_elite = max(
            1, int(population_size * elitism_ratio)
        )

        best_solution = None
        best_fitness = np.inf

        for generation in range(generations):
            fitness = np.array([
                self.single_objective_fitness(ind, mode)
                for ind in population
            ])

            best_idx = np.argmin(fitness)

            if fitness[best_idx] < best_fitness:
                best_fitness = fitness[best_idx]
                best_solution = population[best_idx].copy()

            if generation % 20 == 0:
                print(
                    f"{mode}: generation {generation}, "
                    f"best fitness = {best_fitness:.6f}"
                )

            elite_indices = np.argsort(fitness)[:num_elite]
            new_population = [
                population[i].copy() for i in elite_indices
            ]

            while len(new_population) < population_size:
                parent1 = self.tournament_single(
                    population, fitness
                )
                parent2 = self.tournament_single(
                    population, fitness
                )

                child1, child2 = self.sbx_crossover(
                    parent1, parent2
                )

                child1 = self.polynomial_mutation(
                    child1, mutation_rate
                )
                child2 = self.polynomial_mutation(
                    child2, mutation_rate
                )

                new_population.append(child1)

                if len(new_population) < population_size:
                    new_population.append(child2)

            population = np.asarray(new_population)

        best_pattern = self.create_injection_pattern(
            best_solution
        )

        return best_pattern, best_solution, best_fitness


# ============================================================
# 5. NSGA-II: NON-DOMINATED SORTING AND CROWDING DISTANCE
# ============================================================

def dominates(objective_a, objective_b):
    """
    For minimisation objectives, a dominates b if a is
    no worse in every objective and strictly better in at least one.
    """
    return (
        np.all(objective_a <= objective_b)
        and np.any(objective_a < objective_b)
    )


def non_dominated_sort(objectives):
    """Return Pareto fronts as lists of population indices."""
    n = len(objectives)

    dominates_set = [[] for _ in range(n)]
    domination_count = np.zeros(n, dtype=int)
    first_front = []

    for p in range(n):
        for q in range(n):
            if p == q:
                continue

            if dominates(objectives[p], objectives[q]):
                dominates_set[p].append(q)

            elif dominates(objectives[q], objectives[p]):
                domination_count[p] += 1

        if domination_count[p] == 0:
            first_front.append(p)

    fronts = [first_front]
    front_number = 0

    while front_number < len(fronts):
        next_front = []

        for p in fronts[front_number]:
            for q in dominates_set[p]:
                domination_count[q] -= 1

                if domination_count[q] == 0:
                    next_front.append(q)

        if next_front:
            fronts.append(next_front)

        front_number += 1

    return fronts


def crowding_distance(objectives, front):
    """Calculate crowding distance within one Pareto front."""
    distance = {idx: 0.0 for idx in front}

    if len(front) <= 2:
        for idx in front:
            distance[idx] = np.inf
        return distance

    n_objectives = objectives.shape[1]

    for m in range(n_objectives):
        ordered = sorted(
            front, key=lambda idx: objectives[idx, m]
        )

        distance[ordered[0]] = np.inf
        distance[ordered[-1]] = np.inf

        min_value = objectives[ordered[0], m]
        max_value = objectives[ordered[-1], m]

        if max_value == min_value:
            continue

        for i in range(1, len(ordered) - 1):
            previous_value = objectives[ordered[i - 1], m]
            next_value = objectives[ordered[i + 1], m]

            distance[ordered[i]] += (
                next_value - previous_value
            ) / (max_value - min_value)

    return distance


# ============================================================
# 6. NSGA-II OPTIMISATION
# ============================================================

def run_nsga2(
    optimizer,
    population_size=50,
    generations=100,
    mutation_rate=0.1
):
    """
    NSGA-II objectives:
      1. Maximise cumulative oil -> minimise negative oil.
      2. Minimise overall GOR.
    """
    np.random.seed(42)

    population = np.random.uniform(
        0, 1,
        (population_size, optimizer.n_segments)
    )

    def evaluate_population(pop):
        objective_values = []

        for individual in pop:
            result = optimizer.evaluate_solution(individual)

            # Both objectives are formulated as minimisation.
            objective_values.append([
                -result['cumulative_oil'],
                result['overall_gor']
            ])

        values = np.asarray(objective_values, dtype=float)

        # Replace invalid objective values with a large penalty.
        values[~np.isfinite(values)] = 1e100

        return values

    objectives = evaluate_population(population)

    for generation in range(generations):

        fronts = non_dominated_sort(objectives)

        rank = np.zeros(len(population), dtype=int)
        crowding = np.zeros(len(population), dtype=float)

        for front_rank, front in enumerate(fronts):
            distances = crowding_distance(objectives, front)

            for idx in front:
                rank[idx] = front_rank
                crowding[idx] = distances[idx]

        def tournament():
            a, b = np.random.choice(
                len(population), size=2, replace=False
            )

            if rank[a] < rank[b]:
                return population[a].copy()

            if rank[b] < rank[a]:
                return population[b].copy()

            if crowding[a] > crowding[b]:
                return population[a].copy()

            if crowding[b] > crowding[a]:
                return population[b].copy()

            return population[np.random.choice([a, b])].copy()

        offspring = []

        while len(offspring) < population_size:
            parent1 = tournament()
            parent2 = tournament()

            child1, child2 = optimizer.sbx_crossover(
                parent1, parent2
            )

            child1 = optimizer.polynomial_mutation(
                child1, mutation_rate
            )
            child2 = optimizer.polynomial_mutation(
                child2, mutation_rate
            )

            offspring.append(child1)

            if len(offspring) < population_size:
                offspring.append(child2)

        offspring = np.asarray(offspring)
        offspring_objectives = evaluate_population(offspring)

        # Elitist environmental selection:
        # choose the next generation from parents + offspring.
        combined_population = np.vstack([
            population, offspring
        ])

        combined_objectives = np.vstack([
            objectives, offspring_objectives
        ])

        fronts = non_dominated_sort(combined_objectives)

        next_indices = []

        for front in fronts:
            if len(next_indices) + len(front) <= population_size:
                next_indices.extend(front)

            else:
                distances = crowding_distance(
                    combined_objectives, front
                )

                remaining = population_size - len(next_indices)

                selected = sorted(
                    front,
                    key=lambda idx: distances[idx],
                    reverse=True
                )

                next_indices.extend(selected[:remaining])
                break

        population = combined_population[next_indices]
        objectives = combined_objectives[next_indices]

        if generation % 20 == 0:
            print(
                f"NSGA-II generation {generation}: "
                f"Pareto candidates = "
                f"{len(non_dominated_sort(objectives)[0])}"
            )

    # Extract the final non-dominated front.
    final_front_indices = non_dominated_sort(objectives)[0]

    pareto_solutions = population[final_front_indices]
    pareto_objectives = objectives[final_front_indices]

    # Remove duplicate objective pairs.
    _, unique_indices = np.unique(
        np.round(pareto_objectives, decimals=8),
        axis=0,
        return_index=True
    )

    pareto_solutions = pareto_solutions[unique_indices]
    pareto_objectives = pareto_objectives[unique_indices]

    # Sort from lower to higher cumulative oil.
    order = np.argsort(-pareto_objectives[:, 0])

    pareto_solutions = pareto_solutions[order]
    pareto_objectives = pareto_objectives[order]

    return pareto_solutions, pareto_objectives


# ============================================================
# 7. RUN THE THREE GA SCENARIOS
# ============================================================

n_segments = 8

ga_optimizer = GeneticAlgorithmOptimizer(
    model_oil=model_oil,
    model_gas=model_gas,
    feature_scaler=feature_scaler,
    target_scaler_oil=target_scaler_oil,
    target_scaler_gas=target_scaler_gas,
    X_test=X_test,
    times=time_test,
    n_segments=n_segments
)

print("\n1. Optimising maximum oil production...")

pattern_max_oil, control_max_oil, _ = (
    ga_optimizer.run_single_objective(
        mode='max_oil',
        population_size=50,
        generations=100,
        mutation_rate=0.1
    )
)

print("\n2. Optimising minimum overall GOR...")

pattern_min_gor, control_min_gor, _ = (
    ga_optimizer.run_single_objective(
        mode='min_gor',
        population_size=50,
        generations=100,
        mutation_rate=0.1
    )
)

print("\n3. Running NSGA-II multi-objective optimisation...")

pareto_solutions, pareto_objectives = run_nsga2(
    optimizer=ga_optimizer,
    population_size=50,
    generations=100,
    mutation_rate=0.1
)

print(
    f"\nNSGA-II completed. "
    f"Number of unique Pareto solutions: {len(pareto_solutions)}"
)


# ============================================================
# 8. EVALUATE THE FINAL SOLUTIONS
# ============================================================

result_max_oil = ga_optimizer.evaluate_solution(control_max_oil)
result_min_gor = ga_optimizer.evaluate_solution(control_min_gor)

pareto_results = []

for i, solution in enumerate(pareto_solutions):
    result = ga_optimizer.evaluate_solution(solution)

    pareto_results.append({
        'Solution': i + 1,
        'Cumulative Oil (stb)': result['cumulative_oil'],
        'Cumulative Gas (scf)': result['cumulative_gas'],
        'Overall GOR (scf/stb)': result['overall_gor'],
        'Control Points': np.array(solution, dtype=float, copy=True)
    })

pareto_df = pd.DataFrame(pareto_results)

# Select an illustrative compromise solution:
# closest to the ideal point after normalising both objectives.
# This is a decision aid, not a universally optimal solution.
oil_values = pareto_df['Cumulative Oil (stb)'].to_numpy()
gor_values = pareto_df['Overall GOR (scf/stb)'].to_numpy()

oil_range = np.ptp(oil_values)
gor_range = np.ptp(gor_values)

oil_score = (
    (oil_values - oil_values.min()) / oil_range
    if oil_range > 0 else np.ones(len(oil_values))
)

gor_score = (
    (gor_values.max() - gor_values) / gor_range
    if gor_range > 0 else np.ones(len(gor_values))
)

distance_to_ideal = np.sqrt(
    (1 - oil_score) ** 2 + (1 - gor_score) ** 2
)

compromise_idx = int(np.argmin(distance_to_ideal))

control_compromise = pareto_solutions[compromise_idx]
result_compromise = ga_optimizer.evaluate_solution(
    control_compromise
)

pattern_compromise = result_compromise['pattern']

# Save the Pareto results and control points.
pareto_df.drop(columns=['Control Points']).to_csv(
    'GA_Pareto_Front_Results.csv', index=False
)

control_points_df = pd.DataFrame(
    pareto_solutions,
    columns=[
        f'Control_Point_{i + 1}'
        for i in range(n_segments)
    ]
)

control_points_df.insert(
    0, 'Solution', np.arange(1, len(pareto_solutions) + 1)
)

control_points_df.to_csv(
    'GA_Pareto_Control_Points.csv', index=False
)

print("\n=== SINGLE-OBJECTIVE RESULTS ===")

print(
    f"Maximum-oil solution: "
    f"{result_max_oil['cumulative_oil']:.2f} stb; "
    f"overall GOR = {result_max_oil['overall_gor']:.2f} scf/stb"
)

print(
    f"Minimum-GOR solution: "
    f"{result_min_gor['cumulative_oil']:.2f} stb; "
    f"overall GOR = {result_min_gor['overall_gor']:.2f} scf/stb"
)

print("\n=== SELECTED COMPROMISE SOLUTION ===")

print(
    f"Cumulative oil: "
    f"{result_compromise['cumulative_oil']:.2f} stb"
)

print(
    f"Cumulative gas: "
    f"{result_compromise['cumulative_gas']:.2f} scf"
)

print(
    f"Overall GOR: "
    f"{result_compromise['overall_gor']:.2f} scf/stb"
)

print("\n=== PARETO FRONT RESULTS ===")
print(pareto_df.drop(columns=['Control Points']).to_string(index=False))


# ============================================================
# 9. BASELINE: MEASURED TEST PRODUCTION
# ============================================================

oil_actual = np.maximum(y_oil_test_raw, 0.0)
gas_actual = np.maximum(y_gas_test_raw, 0.0)

gor_actual = pointwise_gor(oil_actual, gas_actual)

baseline_oil = integrate_rate(oil_actual, time_test)
baseline_gas = integrate_rate(gas_actual, time_test)

baseline_gor = (
    baseline_gas / baseline_oil
    if baseline_oil > 0 else np.inf
)

print("\n=== MEASURED TEST-SET BASELINE ===")
print(f"Cumulative oil: {baseline_oil:.2f} stb")
print(f"Cumulative gas: {baseline_gas:.2f} scf")
print(f"Overall GOR: {baseline_gor:.2f} scf/stb")


# ============================================================
# 10. CONVERT INJECTION PATTERNS TO PHYSICAL UNITS
# ============================================================

pattern_max_oil_physical = (
    ga_optimizer.pattern_to_physical_units(pattern_max_oil)
)

pattern_min_gor_physical = (
    ga_optimizer.pattern_to_physical_units(pattern_min_gor)
)

pattern_compromise_physical = (
    ga_optimizer.pattern_to_physical_units(pattern_compromise)
)

actual_injection_physical = test_df[
    'Gas Lift Inj Volume (MMscf/d)'
].to_numpy()


# ============================================================
# 11. PLOT THE PARETO FRONT
# ============================================================

pareto_oil = pareto_df['Cumulative Oil (stb)'].to_numpy()
pareto_gor = pareto_df['Overall GOR (scf/stb)'].to_numpy()

plt.figure(figsize=(9, 6))

plt.scatter(
    pareto_oil,
    pareto_gor,
    s=55,
    label='Non-dominated solutions'
)

plt.scatter(
    result_max_oil['cumulative_oil'],
    result_max_oil['overall_gor'],
    marker='*',
    s=180,
    label='Maximum-oil solution'
)

plt.scatter(
    result_min_gor['cumulative_oil'],
    result_min_gor['overall_gor'],
    marker='s',
    s=90,
    label='Minimum-GOR solution'
)

plt.scatter(
    result_compromise['cumulative_oil'],
    result_compromise['overall_gor'],
    marker='D',
    s=100,
    label='Selected compromise'
)

plt.xlabel('Cumulative Oil Production (stb)')
plt.ylabel('Overall GOR (scf/stb)')
plt.title('Genetic Algorithm Multi-objective Optimisation: Pareto Front')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 12. PRODUCTION AND INJECTION COMPARISON PLOTS
# ============================================================

oil_max = result_max_oil['oil_rate']
gas_max = result_max_oil['gas_rate']

oil_min = result_min_gor['oil_rate']
gas_min = result_min_gor['gas_rate']

oil_comp = result_compromise['oil_rate']
gas_comp = result_compromise['gas_rate']

gor_max = pointwise_gor(oil_max, gas_max)
gor_min = pointwise_gor(oil_min, gas_min)
gor_comp = pointwise_gor(oil_comp, gas_comp)


# Oil-rate comparison
plt.figure(figsize=(12, 6))
plt.plot(time_test, oil_actual, linewidth=1, label='Measured Oil Rate')
plt.plot(time_test, oil_max, linewidth=1, label='Maximum Oil')
plt.plot(time_test, oil_min, linewidth=1, label='Minimum GOR')
plt.plot(time_test, oil_comp, linewidth=1, label='Pareto Compromise')
plt.xlabel('Time (days)')
plt.ylabel('Oil Rate (stb/d)')
plt.title('Oil Production Comparison - Genetic Algorithm')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1040, max(time_test))
plt.ylim(0, max(max(oil_actual), max(oil_max),max(oil_min), max(oil_comp))*1.1)
plt.tight_layout()
plt.show()


# GOR comparison
plt.figure(figsize=(12, 6))
plt.plot(time_test, gor_actual, linewidth=1, label='Measured GOR')
plt.plot(time_test, gor_max, linewidth=1, label='Maximum Oil')
plt.plot(time_test, gor_min, linewidth=1, label='Minimum GOR')
plt.plot(time_test, gor_comp, linewidth=1, label='Pareto Compromise')
plt.xlabel('Time (days)')
plt.ylabel('GOR (scf/stb)')
plt.title('GOR Comparison - Genetic Algorithm')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1040, max(time_test))
plt.ylim(0, max(max(gor_actual), max(gor_max),max(gor_min), max(gor_comp))*1.1)
plt.tight_layout()
plt.show()


# Injection-rate comparison in physical units
plt.figure(figsize=(12, 6))
plt.plot(
    time_test, actual_injection_physical,
    label='Historical Injection'
)
plt.plot(
    time_test, pattern_max_oil_physical,
    label='Maximum Oil'
)
plt.plot(
    time_test, pattern_min_gor_physical,
    label='Minimum GOR'
)
plt.plot(
    time_test, pattern_compromise_physical,
    label='Pareto Compromise'
)
plt.xlabel('Time (days)')
plt.ylabel('Gas Lift Injection Rate (MMscf/d)')
plt.title('Optimised Injection Patterns - GA')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# Cumulative oil comparison
cumulative_actual = np.r_[
    0.0,
    np.cumsum(
        0.5 * (oil_actual[:-1] + oil_actual[1:])
        * np.diff(time_test)
    )
]

cumulative_max = np.r_[
    0.0,
    np.cumsum(
        0.5 * (oil_max[:-1] + oil_max[1:])
        * np.diff(time_test)
    )
]

cumulative_min = np.r_[
    0.0,
    np.cumsum(
        0.5 * (oil_min[:-1] + oil_min[1:])
        * np.diff(time_test)
    )
]

cumulative_comp = np.r_[
    0.0,
    np.cumsum(
        0.5 * (oil_comp[:-1] + oil_comp[1:])
        * np.diff(time_test)
    )
]

plt.figure(figsize=(12, 6))
plt.plot(time_test, cumulative_actual, linewidth=1, label='Measured Baseline')
plt.plot(time_test, cumulative_max, linewidth=1, label='Maximum Oil')
plt.plot(time_test, cumulative_min, linewidth=1, label='Minimum GOR')
plt.plot(time_test, cumulative_comp, linewidth=1, label='Pareto Compromise')
plt.xlabel('Time (days)')
plt.ylabel('Cumulative Oil (stb)')
plt.title('Cumulative Oil Production - Genetic Algorithm')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1040, max(time_test))
plt.ylim(0, max(max(cumulative_actual), max(cumulative_max),max(cumulative_min), max(cumulative_comp))*1.1)
plt.tight_layout()
plt.show()


print("\nGA optimisation completed.")
print("Saved:")
print("- GA_Pareto_Front_Results.csv")
print("- GA_Pareto_Control_Points.csv")
print("- GA_Pareto_Front.png")
print("- GA_Oil_Rate_Comparison.png")
print("- GA_GOR_Comparison.png")
print("- GA_Injection_Patterns.png")
print("- GA_Cumulative_Oil.png")