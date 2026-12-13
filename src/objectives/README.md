Optimisation Objective Functions

1. Overview

This directory contains the mathematical formulations used to evaluate candidate gas-lift injection strategies in the optimisation framework.

The objective functions are designed to assess production performance in terms of cumulative oil production and gas-oil ratio (GOR).

2. Objective 1: Maximisation of Cumulative Oil Production

The first objective seeks to maximise cumulative oil production over the selected production period.

Mathematically:

[
\max f_1 = \sum_{t=1}^{N} q_{o,t}
]

Where:

- (q_{o,t}) is the predicted oil production rate at time (t).
- (N) is the number of production observations.

For algorithms requiring minimisation, the objective can be expressed as:

[
\min f_1 = -\sum_{t=1}^{N} q_{o,t}
]

3. Objective 2: Minimisation of Average GOR

The second objective seeks to minimise the average predicted gas-oil ratio over the selected production period.

[
\min f_2 = \frac{1}{N}\sum_{t=1}^{N} GOR_t
]

Where:

- (GOR_t) is the predicted gas-oil ratio at time (t).
- (N) is the number of production observations.

4. Objective 3: Combined Optimisation

The third objective combines cumulative oil production and average GOR into a single objective function.

The implemented formulation is:

[
\min f_3 =
\frac{\exp\left(\sum_{t=1}^{N}q_{o,t}\right)}
{\overline{GOR}+1}
]

Where:

- (\sum q_{o,t}) represents cumulative predicted oil production.
- (\overline{GOR}) represents average predicted gas-oil ratio.

Important: This expression is a placeholder pending verification against the actual Python implementation. The final README must reproduce the exact mathematical formulation used in the code.

5. Objective Evaluation

Candidate gas-lift injection strategies are evaluated using the XGBoost surrogate model.

The resulting predicted production responses are passed to the objective functions to determine the performance of each candidate solution.

6. Implementation

The objective-function implementations are contained in:

"objective_functions.py"

The functions are used by the Genetic Algorithm and Particle Swarm Optimisation implementations.

7. Interpretation

The objectives represent different production optimisation priorities.

Maximising cumulative oil production focuses on production improvement, while minimising average GOR considers the relationship between gas production and oil production.

The combined objective provides an alternative evaluation criterion that considers both production and GOR performance.
