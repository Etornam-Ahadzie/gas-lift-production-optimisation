Genetic Algorithm for Gas-Lift Production Optimisation

1. Overview

This directory contains the Genetic Algorithm (GA) implementation developed for gas-lift production optimisation.

The algorithm uses an evolutionary search approach to identify suitable gas-lift injection-rate profiles that improve production performance based on the defined optimisation objectives.

2. Algorithm Description

A Genetic Algorithm is a population-based metaheuristic optimisation technique inspired by the principles of natural selection and genetic evolution.

The algorithm iteratively improves a population of candidate solutions through the following operations:

- Initialisation: Generates an initial population of candidate gas-lift injection strategies.
- Selection: Selects candidate solutions for reproduction based on their fitness.
- Crossover: Combines selected parent solutions to generate new candidate solutions.
- Mutation: Introduces variations into candidate solutions to maintain population diversity.
- Elitism: Preserves selected high-quality solutions across generations.

The process continues until the specified termination condition is satisfied.

3. Decision Variables

The optimisation problem involves determining appropriate gas-lift injection rates over the production period.

The injection-rate profile is represented using multiple control points. Intermediate injection rates are obtained through linear interpolation between these points.

This representation allows the algorithm to optimise an injection strategy that varies over time rather than relying on a single constant injection rate.

4. Optimisation Objectives

The implementation considers three optimisation scenarios:

1. Oil production maximisation: Maximises cumulative predicted oil production.
2. GOR minimisation: Minimises the average predicted gas-oil ratio.
3. Combined optimisation: Evaluates oil production and average GOR using a combined objective function.

The optimisation objective determines how candidate solutions are evaluated and compared.

5. Algorithm Configuration

The implementation uses configurable parameters, including:

- Population size.
- Number of generations.
- Mutation probability.
- Elitism proportion.
- Tournament selection size.
- Crossover and mutation operators.
- Number of gas-lift injection control points.

The actual parameter values are defined in the Python implementation.

6. Surrogate Model Integration

Candidate gas-lift injection profiles are evaluated using the trained XGBoost surrogate model.

The predicted production responses are subsequently used to calculate the relevant objective-function values.

7. Implementation

The main Python implementation is contained in:

"ga_optimisation.py"

8. Results

The optimisation outputs, performance plots and relevant analysis are documented in:

"results/ga/"

and

"figures/ga/"

These materials provide the basis for examining the optimisation performance and the resulting gas-lift injection strategies.
