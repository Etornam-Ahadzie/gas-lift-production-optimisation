Genetic Algorithm for Gas-Lift Production Optimisation

1. Overview

This directory contains the Genetic Algorithm (GA) implementation developed for gas-lift production optimisation.

The framework combines XGBoost surrogate modelling with evolutionary optimisation techniques to identify gas-lift injection-rate profiles that improve production performance.

Two optimisation approaches are implemented:

- Single-objective Genetic Algorithm.
- Multi-objective optimisation using Non-dominated Sorting Genetic Algorithm II (NSGA-II).

2. Surrogate Model Integration

The implementation trains two independent XGBoost regression models to predict:

- Oil production rate.
- Gas production rate.

Bayesian optimisation using "BayesSearchCV" is employed to identify suitable model hyperparameters.

The trained models are subsequently used to evaluate candidate gas-lift injection strategies during optimisation.

3. Decision Variables

The optimisation process represents the gas-lift injection strategy using eight normalised control points.

Linear interpolation is applied to convert these control points into a complete injection-rate profile over the testing period.

The normalised injection rates are converted into physical units (MMscf/d) using the injection-rate limits obtained from the training dataset.

4. Single-Objective Genetic Algorithm

The single-objective GA implementation considers two optimisation scenarios.

4.1 Cumulative Oil Production Maximisation

The objective is to maximise cumulative predicted oil production over the selected production period.

For minimisation-based fitness evaluation:

[
f_1=-N_p
]

4.2 Overall GOR Minimisation

The objective is to minimise the overall gas-oil ratio, calculated as the ratio of cumulative gas production to cumulative oil production.

[
f_2=\frac{G_p}{N_p}
]

Where:

- (G_p) represents cumulative gas production.
- (N_p) represents cumulative oil production.

5. Genetic Algorithm Configuration

The implementation uses the following principal parameters:

Parameter| Value
Population size| 50
Number of generations| 100
Mutation probability| 0.1
Elitism ratio| 0.1
Tournament selection size| 3
Number of control points| 8
Crossover operator| Simulated Binary Crossover
Mutation operator| Polynomial Mutation

The implementation also applies elitism to preserve high-performing solutions between generations.

6. Multi-Objective Optimisation Using NSGA-II

NSGA-II is implemented to investigate the trade-off between cumulative oil production and overall GOR.

The two objectives are formulated as:

[
\min f_1=-N_p
]

[
\min f_2=\frac{G_p}{N_p}
]

The implementation incorporates:

- Non-dominated sorting.
- Crowding-distance calculation.
- Rank and crowding-distance-based tournament selection.
- Simulated Binary Crossover.
- Polynomial Mutation.
- Elitist environmental selection.

The final non-dominated solutions represent the Pareto front, illustrating the trade-off between oil production and overall GOR.

7. Implementation

The main Python implementation is contained in:

"ga_optimisation.py"

The script includes data preparation, XGBoost surrogate model training, Bayesian hyperparameter optimisation, single-objective GA optimisation and NSGA-II multi-objective optimisation.

8. Results

The optimisation results are organised in:

"results/ga/"

Relevant visualisations are organised in:

"figures/ga/"

These outputs support the analysis of optimised injection-rate profiles, predicted production responses, optimisation convergence and multi-objective trade-offs.

9. Limitations

The optimisation outcomes depend on the predictive accuracy of the XGBoost surrogate models and the operating conditions represented in the training data.

The injection-rate search limits are also restricted to the minimum and maximum values observed in the training dataset.

The resulting solutions should therefore be interpreted as model-based optimisation outcomes rather than independently validated field operating recommendations.
