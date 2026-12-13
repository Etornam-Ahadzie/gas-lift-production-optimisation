Gas-Lift Production Optimisation Using Machine Learning and Metaheuristic Algorithms

1. Project Overview

This project investigates the optimisation of gas-lift injection rates in oil production wells using machine-learning surrogate modelling and metaheuristic optimisation algorithms.

Gas lift is an artificial lift technique used to improve oil production by injecting gas into the production tubing. However, selecting an appropriate gas injection rate is important because insufficient or excessive gas injection can result in inefficient production performance.

The project applies an XGBoost-based surrogate model to represent the relationship between gas-lift injection rates and production responses. The trained surrogate model is subsequently used within two optimisation algorithms: Genetic Algorithm (GA) and Particle Swarm Optimisation (PSO).

The overall aim is to identify gas-lift injection strategies that improve oil production while considering gas utilisation efficiency.

2. Project Objectives

The specific objectives are to:

- Develop and apply an XGBoost surrogate model to predict production responses under different gas-lift injection conditions.
- Implement a Genetic Algorithm (GA) for gas-lift injection-rate optimisation.
- Implement Particle Swarm Optimisation (PSO) for gas-lift injection-rate optimisation.
- Evaluate alternative optimisation objectives relating to oil production and gas utilisation.
- Compare the optimisation approaches based on their respective performance.

3. Methodology

The project follows a surrogate-assisted optimisation approach consisting of three main stages.

3.1 Surrogate Modelling

XGBoost is employed as the surrogate modelling algorithm to approximate the relationship between the input production variables and the corresponding production responses.

The surrogate model provides predictions that can be evaluated repeatedly during the optimisation process without requiring repeated execution of the original production model.

3.2 Metaheuristic Optimisation

Two population-based optimisation algorithms are implemented:

Genetic Algorithm (GA)

The Genetic Algorithm uses evolutionary operations, including selection, crossover and mutation, to explore possible gas-lift injection strategies and identify solutions that satisfy the defined optimisation objectives.

Particle Swarm Optimisation (PSO)

Particle Swarm Optimisation uses the collective search behaviour of particles to explore the solution space and identify promising gas-lift injection strategies.

Both algorithms utilise the surrogate model to evaluate candidate solutions.

3.3 Optimisation Objectives

The optimisation framework considers three objectives:

1. Maximum oil production: Identify gas-lift injection strategies that maximise cumulative oil production.
2. Minimum gas-oil ratio (GOR): Identify strategies that minimise the average predicted GOR.
3. Combined objective: Evaluate oil production and average GOR together using a combined objective function.

The combined objective is formulated to account for cumulative oil production and average GOR.

4. Algorithms and Technologies

Component| Technology
Programming language| Python
Surrogate modelling| XGBoost
Optimisation algorithm 1| Genetic Algorithm
Optimisation algorithm 2| Particle Swarm Optimisation
Data processing| Python data analysis libraries
Visualisation| Python plotting Resultsnt

5. Results and Evaluation

The repository contains the results and visualisations generated from the Genetic Algorithm and Particle Swarm Optimisation implementations.

These include relevant optimisation outputs, comparisons of candidate gas-lift injection strategies and plots illustrating the optimisation performance.

Detailed numerical results and comparisons will be documented in the respective results directories.

6. Applications

The project demonstrates the application of machine learning and metaheuristic optimisation to petroleum production engineering, particularly:

- Gas-lift injection-rate optimisation.
- Surrogate-assisted production optimisation.
- Oil production improvement.
- Gas utilisation efficiency analysis.
- Application of evolutionary and swarm-based optimisation methods in petroleum engineering.

7. References

The dataset, modelling approaches and optimisation methods used in this project are based on the relevant academic literature and data sources. Supporting references are provided in the "references/" directory.

8. Author
Etornam Ahadzie
MSc Petroleum Engineering
