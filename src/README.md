Source Code Documentation

1. Overview

This directory contains the Python source code developed for the surrogate-assisted gas-lift production optimisation framework.

The implementation is organised into four main components:

1. Surrogate model development.
2. Genetic Algorithm optimisation.
3. Particle Swarm Optimisation.
4. Optimisation objective functions.

Each component is maintained separately to improve code organisation, readability and maintainability.

2. Directory Structure

src/
│
├── surrogate_model/
│   └── xgboost_surrogate.py
│
├── genetic_algorithm/
│   └── ga_optimisation.py
│
├── particle_swarm/
│   └── pso_optimisation.py
│
└── objectives/
    └── objective_functions.py

3. Source Code Components

3.1 Surrogate Model

The "surrogate_model/" directory contains the implementation of the XGBoost surrogate model.

The model approximates the relationship between production operating conditions and the corresponding production responses. Its predictions are used by the optimisation algorithms to evaluate candidate gas-lift injection strategies.

3.2 Genetic Algorithm

The "genetic_algorithm/" directory contains the Genetic Algorithm implementation.

The algorithm uses evolutionary search operations to identify gas-lift injection strategies that optimise the specified production objectives.

3.3 Particle Swarm Optimisation

The "particle_swarm/" directory contains the Particle Swarm Optimisation implementation.

The algorithm searches for suitable gas-lift injection strategies by updating particle positions and velocities based on individual and collective search experiences.

3.4 Objective Functions

The "objectives/" directory contains the mathematical formulations used to evaluate candidate solutions.

The objectives considered include:

- Maximisation of cumulative oil production.
- Minimisation of average gas-oil ratio (GOR).
- Combined optimisation of oil production and average GOR.

4. General Workflow

The source code follows this general workflow:

1. Load and prepare the production data.
2. Load or develop the trained XGBoost surrogate model.
3. Define the gas-lift injection-rate decision variables.
4. Evaluate candidate solutions using the surrogate model.
5. Apply the selected optimisation algorithm.
6. Evaluate the resulting optimisation solutions.
7. Save the optimisation results for analysis and visualisation.

5. Implementation Notes

The Genetic Algorithm and Particle Swarm Optimisation implementations are maintained independently.

Both algorithms use the same general surrogate-assisted optimisation framework, allowing their optimisation approaches and results to be examined separately.

Implementation details, algorithm-specific parameters and optimisation results are documented in their respective directories.
