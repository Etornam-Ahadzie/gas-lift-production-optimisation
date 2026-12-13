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
# 4. PARTICLE SWARM OPTIMISER
# ============================================================

class ParticleSwarmOptimizer:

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

    def run_single_objective(
        self,
        mode,
        swarm_size=50,
        iterations=100,
        inertia=0.7,
        cognitive=1.5,
        social=1.5
    ):
        """
        Run PSO for maximum oil or minimum overall GOR.

        Each particle represents n_segments gas-injection control
        points, bounded between zero and one in scaled coordinates.
        """

        np.random.seed(42)

        dimensions = self.n_segments

        positions = np.random.uniform(
            0.0, 1.0, size=(swarm_size, dimensions)
        )

        velocities = np.random.uniform(
            -0.1, 0.1, size=(swarm_size, dimensions)
        )

        personal_best_positions = positions.copy()
        personal_best_fitness = np.full(swarm_size, np.inf)

        global_best_position = positions[0].copy()
        global_best_fitness = np.inf

        for iteration in range(iterations):

            # Evaluate current particle positions.
            for i in range(swarm_size):
                fitness = self.single_objective_fitness(
                    positions[i], mode
                )

                if not np.isfinite(fitness):
                    fitness = np.inf

                if fitness < personal_best_fitness[i]:
                    personal_best_fitness[i] = fitness
                    personal_best_positions[i] = positions[i].copy()

                if fitness < global_best_fitness:
                    global_best_fitness = fitness
                    global_best_position = positions[i].copy()

            # Update particle velocities and positions.
            r1 = np.random.random((swarm_size, dimensions))
            r2 = np.random.random((swarm_size, dimensions))

            velocities = (
                inertia * velocities
                + cognitive * r1
                * (personal_best_positions - positions)
                + social * r2
                * (global_best_position - positions)
            )

            positions = np.clip(
                positions + velocities, 0.0, 1.0
            )

            if iteration % 20 == 0:
                print(
                    f"{mode}: iteration {iteration}, "
                    f"best fitness = {global_best_fitness:.6f}"
                )

        best_solution = np.array(
            global_best_position, dtype=float, copy=True
        )

        best_pattern = self.create_injection_pattern(best_solution)

        return best_pattern, best_solution, global_best_fitness


# ============================================================
# 5. MULTI-OBJECTIVE PARTICLE SWARM OPTIMISATION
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


def update_pareto_archive(
    archive_positions,
    archive_objectives,
    candidate_positions,
    candidate_objectives,
    archive_size=100
):
    """Update the non-dominated archive used by multi-objective PSO."""

    if len(archive_positions) == 0:
        positions = candidate_positions.copy()
        objectives = candidate_objectives.copy()
    else:
        positions = np.vstack([
            archive_positions, candidate_positions
        ])
        objectives = np.vstack([
            archive_objectives, candidate_objectives
        ])

    valid = np.all(np.isfinite(objectives), axis=1)

    positions = positions[valid]
    objectives = objectives[valid]

    if len(positions) == 0:
        return (
            np.empty((0, candidate_positions.shape[1])),
            np.empty((0, 2))
        )

    # Remove duplicate objective pairs.
    _, unique_indices = np.unique(
        np.round(objectives, decimals=8),
        axis=0,
        return_index=True
    )

    positions = positions[unique_indices]
    objectives = objectives[unique_indices]

    # Keep only non-dominated solutions.
    keep_indices = []

    for i in range(len(objectives)):
        dominated = any(
            dominates(objectives[j], objectives[i])
            for j in range(len(objectives))
            if j != i
        )

        if not dominated:
            keep_indices.append(i)

    positions = positions[keep_indices]
    objectives = objectives[keep_indices]

    # If the archive exceeds its limit, retain diverse solutions.
    if len(positions) > archive_size:
        front = list(range(len(positions)))
        distances = crowding_distance(objectives, front)

        selected = sorted(
            front,
            key=lambda idx: distances[idx],
            reverse=True
        )[:archive_size]

        positions = positions[selected]
        objectives = objectives[selected]

    return positions, objectives


def run_mopso(
    optimizer,
    swarm_size=50,
    iterations=100,
    inertia=0.7,
    cognitive=1.5,
    social=1.5,
    archive_size=100
):
    """
    Multi-objective PSO.

    Objective 1: maximise cumulative oil, represented as negative oil.
    Objective 2: minimise overall GOR.

    A non-dominated archive stores the current Pareto solutions.
    """

    np.random.seed(42)

    dimensions = optimizer.n_segments

    positions = np.random.uniform(
        0.0, 1.0, size=(swarm_size, dimensions)
    )

    velocities = np.random.uniform(
        -0.1, 0.1, size=(swarm_size, dimensions)
    )

    personal_best_positions = positions.copy()
    personal_best_objectives = np.full(
        (swarm_size, 2), np.inf
    )

    archive_positions = np.empty((0, dimensions))
    archive_objectives = np.empty((0, 2))

    def evaluate_objectives(position):
        result = optimizer.evaluate_solution(position)

        objectives = np.array([
            -result['cumulative_oil'],
            result['overall_gor']
        ], dtype=float)

        return objectives

    # Initialise personal bests and Pareto archive.
    initial_objectives = []

    for i in range(swarm_size):
        objectives = evaluate_objectives(positions[i])

        if not np.all(np.isfinite(objectives)):
            objectives = np.array([1e100, 1e100])

        personal_best_objectives[i] = objectives.copy()
        initial_objectives.append(objectives)

    archive_positions, archive_objectives = update_pareto_archive(
        archive_positions,
        archive_objectives,
        positions.copy(),
        np.asarray(initial_objectives),
        archive_size
    )

    for iteration in range(iterations):

        for i in range(swarm_size):

            current_objectives = evaluate_objectives(positions[i])

            if not np.all(np.isfinite(current_objectives)):
                current_objectives = np.array([1e100, 1e100])

            # Update the particle's personal best.
            previous_objectives = personal_best_objectives[i]

            if dominates(current_objectives, previous_objectives):
                personal_best_positions[i] = positions[i].copy()
                personal_best_objectives[i] = current_objectives.copy()

            elif not dominates(previous_objectives, current_objectives):
                # Incomparable solutions: retain either with equal probability.
                if np.random.random() < 0.5:
                    personal_best_positions[i] = positions[i].copy()
                    personal_best_objectives[i] = current_objectives.copy()

            # Add the current candidate to the Pareto archive.
            archive_positions, archive_objectives = update_pareto_archive(
                archive_positions,
                archive_objectives,
                positions[i:i + 1].copy(),
                current_objectives.reshape(1, 2),
                archive_size
            )

        # Select a leader from the archive, favouring less crowded areas.
        if len(archive_positions) == 0:
            leader = positions[np.random.randint(swarm_size)].copy()
        else:
            distances = crowding_distance(
                archive_objectives,
                list(range(len(archive_positions)))
            )

            distance_values = np.array([
                distances[i] for i in range(len(archive_positions))
            ], dtype=float)

            finite_distances = distance_values[
                np.isfinite(distance_values)
            ]

            if len(finite_distances) == 0:
                probabilities = np.ones(len(archive_positions))
            else:
                replacement_value = (
                    np.max(finite_distances) + 1.0
                )

                probabilities = np.where(
                    np.isfinite(distance_values),
                    distance_values,
                    replacement_value
                )

                probabilities = np.maximum(probabilities, 0.0)

                if probabilities.sum() <= 0:
                    probabilities = np.ones(len(archive_positions))

            probabilities = probabilities / probabilities.sum()

            leader_index = np.random.choice(
                len(archive_positions),
                p=probabilities
            )

            leader = archive_positions[leader_index].copy()

        # Update the swarm.
        r1 = np.random.random((swarm_size, dimensions))
        r2 = np.random.random((swarm_size, dimensions))

        velocities = (
            inertia * velocities
            + cognitive * r1
            * (personal_best_positions - positions)
            + social * r2
            * (leader - positions)
        )

        positions = np.clip(
            positions + velocities, 0.0, 1.0
        )

        # Evaluate the updated positions and update the archive.
        candidate_objectives = []

        for i in range(swarm_size):
            objectives = evaluate_objectives(positions[i])

            if not np.all(np.isfinite(objectives)):
                objectives = np.array([1e100, 1e100])

            candidate_objectives.append(objectives)

            previous_objectives = personal_best_objectives[i]

            if dominates(objectives, previous_objectives):
                personal_best_positions[i] = positions[i].copy()
                personal_best_objectives[i] = objectives.copy()

            elif not dominates(previous_objectives, objectives):
                if np.random.random() < 0.5:
                    personal_best_positions[i] = positions[i].copy()
                    personal_best_objectives[i] = objectives.copy()

        archive_positions, archive_objectives = update_pareto_archive(
            archive_positions,
            archive_objectives,
            positions.copy(),
            np.asarray(candidate_objectives),
            archive_size
        )

        if iteration % 20 == 0:
            print(
                f"MOPSO iteration {iteration}: "
                f"Pareto archive size = {len(archive_positions)}"
            )

    # Sort final solutions from lower to higher cumulative oil.
    order = np.argsort(-archive_objectives[:, 0])

    pareto_solutions = archive_positions[order]
    pareto_objectives = archive_objectives[order]

    return pareto_solutions, pareto_objectives


# ============================================================
# 6. RUN THE THREE PSO SCENARIOS
# ============================================================

n_segments = 8

pso_optimizer = ParticleSwarmOptimizer(
    model_oil=model_oil,
    model_gas=model_gas,
    feature_scaler=feature_scaler,
    target_scaler_oil=target_scaler_oil,
    target_scaler_gas=target_scaler_gas,
    X_test=X_test,
    times=time_test,
    n_segments=n_segments
)

print("\n1. Optimising maximum oil production using PSO...")

pattern_max_oil, control_max_oil, _ = (
    pso_optimizer.run_single_objective(
        mode='max_oil',
        swarm_size=50,
        iterations=100,
        inertia=0.7,
        cognitive=1.5,
        social=1.5
    )
)

print("\n2. Optimising minimum overall GOR using PSO...")

pattern_min_gor, control_min_gor, _ = (
    pso_optimizer.run_single_objective(
        mode='min_gor',
        swarm_size=50,
        iterations=100,
        inertia=0.7,
        cognitive=1.5,
        social=1.5
    )
)

print("\n3. Running multi-objective PSO...")

pareto_solutions, pareto_objectives = run_mopso(
    optimizer=pso_optimizer,
    swarm_size=50,
    iterations=100,
    inertia=0.7,
    cognitive=1.5,
    social=1.5,
    archive_size=100
)

print(
    f"\nMOPSO completed. "
    f"Number of unique Pareto solutions: {len(pareto_solutions)}"
)


# ============================================================
# 7. EVALUATE THE FINAL SOLUTIONS
# ============================================================

result_max_oil = pso_optimizer.evaluate_solution(control_max_oil)
result_min_gor = pso_optimizer.evaluate_solution(control_min_gor)

pareto_results = []

for i, solution in enumerate(pareto_solutions):
    result = pso_optimizer.evaluate_solution(solution)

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
result_compromise = pso_optimizer.evaluate_solution(
    control_compromise
)

pattern_compromise = result_compromise['pattern']

# Save the Pareto results and control points.
pareto_df.drop(columns=['Control Points']).to_csv(
    'PSO_Pareto_Front_Results.csv', index=False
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
    'PSO_Pareto_Control_Points.csv', index=False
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
# 8. BASELINE: MEASURED TEST PRODUCTION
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
# 9. CONVERT INJECTION PATTERNS TO PHYSICAL UNITS
# ============================================================

pattern_max_oil_physical = (
    pso_optimizer.pattern_to_physical_units(pattern_max_oil)
)

pattern_min_gor_physical = (
    pso_optimizer.pattern_to_physical_units(pattern_min_gor)
)

pattern_compromise_physical = (
    pso_optimizer.pattern_to_physical_units(pattern_compromise)
)

actual_injection_physical = test_df[
    'Gas Lift Inj Volume (MMscf/d)'
].to_numpy()


# ============================================================
# 10. PLOT THE PARETO FRONT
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
plt.title('Particle Swarm Multi-objective Optimisation: Pareto Front')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 11. PRODUCTION AND INJECTION COMPARISON PLOTS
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
plt.title('Oil Production Comparison - Particle Swarm Optimisation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1040, max(time_test))
plt.ylim(0, max(max(oil_actual), max(oil_max), max(oil_min), max(oil_comp))*1.1)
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
plt.title('GOR Comparison - Particle Swarm Optimisation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1040, max(time_test))
plt.ylim(0, max(max(gor_actual), max(gor_max), max(gor_min), max(gor_comp))*1.1)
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
plt.title('Optimised Injection Patterns - PSO')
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
plt.title('Cumulative Oil Production - Particle Swarm Optimisation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(1040, max(time_test))
plt.ylim(0, max(max(cumulative_actual), max(cumulative_max), max(cumulative_min), max(cumulative_comp))*1.1)
plt.tight_layout()
plt.show()


print("\nPSO optimisation completed.")
print("Saved:")
print("- PSO_Pareto_Front_Results.csv")
print("- PSO_Pareto_Control_Points.csv")
print("- PSO_Pareto_Front.png")
print("- PSO_Oil_Rate_Comparison.png")
print("- PSO_GOR_Comparison.png")
print("- PSO_Injection_Patterns.png")
print("- PSO_Cumulative_Oil.png")