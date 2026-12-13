Particle Swarm Optimisation for Gas-Lift Production Optimisation

1. Overview

This directory contains the Particle Swarm Optimisation (PSO) implementation developed for gas-lift production optimisation.

The algorithm is used to identify gas-lift injection-rate profiles that improve production performance based on the specified optimisation objectives.

2. Algorithm Description

Particle Swarm Optimisation is a population-based metaheuristic algorithm inspired by the collective movement and search behaviour of social organisms.

The algorithm represents candidate solutions as particles moving through a search space.

Each particle updates its position and velocity based on:

- Its own best-known position (personal best).
- The best-known position identified by the swarm (global best).
- An inertia component that influences the particle's previous movement.

Through repeated updates, the swarm explores the solution space in search of improved candidate solutions.

3. Decision Variables

The decision variables represent the gas-lift injection-rate profile over the production period.

Multiple control points are used to define the injection-rate profile, with intermediate values obtained through linear interpolation.

This enables the optimisation algorithm to explore time-dependent gas-lift injection strategies.

4. Optimisation Objectives

The PSO implementation considers three optimisation scenarios:

1. Oil production maximisation: Maximises cumulative predicted oil production.
2. GOR minimisation: Minimises the average predicted gas-oil ratio.
3. Combined optimisation: Evaluates cumulative oil production and average GOR using a combined objective function.

5. Algorithm Configuration

The PSO implementation includes configurable parameters such as:

- Swarm population size.
- Number of iterations.
- Inertia weight.
- Cognitive coefficient.
- Social coefficient.
- Particle velocity and position limits.

The actual parameter values and implementation details are specified in the Python source code.

6. Surrogate Model Integration

The algorithm uses the trained XGBoost surrogate model to predict production responses for candidate gas-lift injection profiles.

These predictions are used to calculate the objective-function values that guide particle movement and optimisation.

7. Implementation

The main Python implementation is contained in:

"pso_optimisation.py"

8. Results

The PSO optimisation outputs, performance plots and relevant analysis are documented in:

"results/pso/"

and

"figures/pso/"

These materials support the evaluation of the resulting gas-lift injection strategies and optimisation performance.
