Particle Swarm Optimisation (PSO)

Overview

This directory contains the Particle Swarm Optimisation (PSO) implementation developed for gas-lift production optimisation. The algorithm uses XGBoost surrogate models to predict oil and gas production rates under different gas-lift injection strategies.

The implementation includes two optimisation approaches:

- Single-objective PSO: optimises gas-lift injection for maximum cumulative oil production or minimum overall gas–oil ratio (GOR).
- Multi-objective PSO (MOPSO): simultaneously maximises cumulative oil production and minimises overall GOR, generating a Pareto archive of non-dominated solutions.

Methodology

1. Data preparation

The dataset is cleaned by removing missing observations and sorting the records chronologically.

The data is divided into training and testing subsets using a chronological 70/30 split. MinMax scaling is applied, with the scalers fitted exclusively on the training data.

Nine input features are used:

1. Time
2. Water Volume
3. Water Cut (WC)
4. Gas Lift Injection Volume
5. Casing Pressure
6. Tubing Pressure
7. Active Pressure
8. Line Pressure
9. Sandface Pressure

The prediction targets are:

- Oil production rate (stb/d)
- Gas production rate (scf/d)

GOR is excluded from the input features because it may be derived from the oil and gas production targets, potentially introducing target leakage.

2. XGBoost surrogate models

Two independent XGBoost regression models are trained to predict oil and gas production rates.

Bayesian optimisation using "BayesSearchCV" is applied separately to each model. The hyperparameter search uses three-fold "TimeSeriesSplit" cross-validation and minimises mean absolute error (MAE).

The search parameters include:

Hyperparameter| Search range
Number of estimators| 50–500
Maximum depth| 3–10
Learning rate| 0.01–0.30
Subsample| 0.70–1.00
Column sampling| 0.70–1.00

The trained models provide production predictions during the optimisation process.

3. Gas-injection representation

Each particle represents eight normalised gas-injection control points.

The control points are interpolated linearly to generate a complete injection profile across the testing period. Particle positions are bounded between 0 and 1, corresponding to the normalised gas-injection range represented by the training data.

Only the gas-lift injection feature is modified during optimisation. The other testing-period input features remain fixed.

4. Production evaluation

The surrogate models predict oil and gas production rates for each candidate injection profile.

Cumulative oil and gas production are calculated by numerical integration using the trapezoidal rule.

Overall GOR is calculated as:

[
GOR_{\mathrm{overall}} =
\frac{\text{Cumulative Gas Production}}
{\text{Cumulative Oil Production}}
]

This is a ratio of integrated production volumes, rather than the arithmetic mean of daily GOR values.

Optimisation approaches

Single-objective PSO

Two independent optimisation scenarios are implemented:

Maximum cumulative oil production

The algorithm maximises cumulative oil production by minimising its negative value.

Minimum overall GOR

The algorithm minimises the ratio of cumulative gas production to cumulative oil production.

The PSO implementation uses the following parameters:

Parameter| Value
Swarm size| 50
Iterations| 100
Inertia weight| 0.7
Cognitive coefficient| 1.5
Social coefficient| 1.5
Number of control points| 8
Random seed| 42

Particle velocities and positions are updated using the standard PSO update mechanism. Particle positions are clipped to the normalised range [0, 1].

Multi-objective PSO (MOPSO)

MOPSO addresses the competing objectives simultaneously:

- Maximise cumulative oil production.
- Minimise overall GOR.

The implementation uses:

- Non-dominated solution comparison.
- A Pareto archive to retain non-dominated solutions.
- Crowding distance to encourage solution diversity.
- Archive-based leader selection.
- Personal-best updates for individual particles.

The archive has a maximum capacity of 100 solutions.

The final Pareto solutions are sorted according to cumulative oil production. A compromise solution is also selected by calculating the normalised Euclidean distance to the ideal point, representing the best value of each objective.

Results and outputs

The script evaluates the maximum-oil solution, minimum-GOR solution and selected Pareto compromise against measured production over the testing period.

It generates the following files:

CSV outputs

File| Description
"PSO_Pareto_Front_Results.csv"| Cumulative oil, cumulative gas and overall GOR for the Pareto solutions.
"PSO_Pareto_Control_Points.csv"| Eight gas-injection control points for each Pareto solution.

Figures

File| Description
"PSO_Pareto_Front.png"| Trade-off between cumulative oil production and overall GOR.
"PSO_Oil_Rate_Comparison.png"| Comparison of measured and optimised oil production rates.
"PSO_GOR_Comparison.png"| Comparison of measured and optimised pointwise GOR profiles.
"PSO_Injection_Patterns.png"| Historical and optimised gas-lift injection profiles.
"PSO_Cumulative_Oil.png"| Comparison of cumulative oil production profiles.

The CSV files and figures are saved in the script's current working directory unless output paths are changed.

Requirements

The implementation uses:

- Python
- NumPy
- Pandas
- XGBoost
- Matplotlib
- Scikit-learn
- Scikit-optimize

The script uses "numpy.trapezoid", which requires NumPy 2.0 or later.

Limitations and considerations

- The optimisation is dependent on the predictive accuracy of the XGBoost surrogate models.
- Gas-injection rates are restricted to the minimum and maximum values represented in the training data.
- Only gas-lift injection is varied; the other testing-period input features are held constant.
- The optimisation uses testing-period input conditions and compares model-generated scenarios with measured production over that same period. This is a scenario-analysis exercise, not independent validation of the optimised strategy.
- The selected compromise solution depends on the normalisation and ideal-point selection method used for the two objectives.
- The implementation does not establish whether the resulting injection profiles are operationally feasible under all field, facility or gas-availability constraints.
