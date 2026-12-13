XGBoost Surrogate Model

1. Overview

This directory contains the implementation of the XGBoost surrogate model used in the gas-lift production optimisation framework.

The surrogate model provides an approximation of the relationship between gas-lift injection conditions and production responses. It is used to evaluate candidate injection strategies during the optimisation process.

2. Model Description

Extreme Gradient Boosting (XGBoost) is a gradient-boosted decision-tree algorithm that builds an ensemble of decision trees sequentially to improve predictive performance.

In this project, XGBoost is employed as the surrogate modelling algorithm to predict production responses based on the relevant operating variables.

The model was selected following the comparative evaluation of XGBoost, Random Forest and ARIMA models in the production forecasting stage.

3. Role in the Optimisation Framework

The trained surrogate model serves as the predictive component of the optimisation framework.

Its primary functions are to:

- Predict oil production responses.
- Predict gas production responses.
- Evaluate candidate gas-lift injection-rate profiles.
- Provide predicted production responses to the optimisation algorithms.

4. Integration with Optimisation Algorithms

The XGBoost surrogate model is integrated into both the Genetic Algorithm and Particle Swarm Optimisation implementations.

Each algorithm generates candidate gas-lift injection strategies, which are evaluated using the surrogate model and the defined objective functions.

5. Implementation

The main Python implementation is contained in:

"xgboost_surrogate.py"

The model configuration, input variables, prediction procedure and any preprocessing requirements should be documented alongside the implementation.

6. Limitations

The optimisation results depend on the predictive accuracy and generalisation capability of the surrogate model.

Consequently, the resulting injection strategies should be interpreted within the range of operating conditions represented by the training data.
