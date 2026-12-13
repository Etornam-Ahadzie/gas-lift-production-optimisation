Optimisation Objectives

Overview

This directory documents the objective functions used in the gas-lift production optimisation project.

The objective calculations are implemented directly within the Genetic Algorithm (GA) and Particle Swarm Optimisation (PSO) scripts. No separate objective-function module is currently used.

Objective 1: Maximum cumulative oil production

The first objective is to maximise cumulative oil production over the testing period.

Cumulative oil production is calculated by numerical integration of the predicted oil production rate:

[
N_p = \int_{t_0}^{t_f} q_o(t),dt
]

where:

- (N_p) is cumulative oil production (stb).
- (q_o(t)) is the predicted oil production rate (stb/d).
- (t) represents time in days.

For minimisation-based optimisation algorithms, this objective is represented as:

[
f_1 = -N_p
]

Minimising the negative cumulative oil production is equivalent to maximising cumulative oil production.

Objective 2: Minimum overall gas–oil ratio

The second objective is to minimise overall GOR.

Overall GOR is calculated as the ratio of cumulative gas production to cumulative oil production:

[
GOR_{\mathrm{overall}} =
\frac{G_p}{N_p}
]

where:

- (G_p) is cumulative gas production (scf).
- (N_p) is cumulative oil production (stb).

The objective is:

[
f_2 = GOR_{\mathrm{overall}}
]

A lower overall GOR represents lower cumulative gas production relative to cumulative oil production.

Multi-objective optimisation

Both objectives are considered simultaneously in the multi-objective GA and MOPSO implementations:

[
\min F(x) =
\begin{bmatrix}
-N_p(x)\
GOR_{\mathrm{overall}}(x)
\end{bmatrix}
]

where (x) represents the gas-injection control points defining the injection profile.

The algorithms identify non-dominated solutions that represent different trade-offs between cumulative oil production and overall GOR.

These solutions form the Pareto front, from which a compromise solution can be selected.

Implementation

The objective calculations are embedded in:

- "../genetic_algorithm/ga_optimisation.py"
- "../particle_swarm/pso_optimisation.py"

Both implementations use numerical integration of predicted production rates to calculate cumulative production.

Important consideration

The optimisation objectives are evaluated using XGBoost-predicted production rates. Consequently, the resulting objective values depend on the accuracy and generalisation capability of the surrogate models.
