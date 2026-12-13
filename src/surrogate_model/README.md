XGBoost Surrogate Model

1. Overview

This directory contains the XGBoost-based surrogate modelling implementation developed for the gas-lift production optimisation framework.

The surrogate model approximates the relationship between production operating conditions and production responses. It is subsequently used to evaluate candidate gas-lift injection strategies within the Genetic Algorithm (GA) and Particle Swarm Optimisation (PSO) frameworks.

2. Model Development

XGBoost (Extreme Gradient Boosting) is employed to develop two independent regression models:

- Oil production prediction model.
- Gas production prediction model.

The models are trained separately using the same set of input variables but different prediction targets.

XGBoost was selected following a comparative evaluation of XGBoost, Random Forest and ARIMA models during the production forecasting stage.

3. Input Variables

The surrogate modelling implementation uses ten input variables:

Variable| Unit
Time| days
Water Volume| stb/d
Gas-Oil Ratio (GOR)| scf/stb
Water Cut (WC)| %
Gas-Lift Injection Volume| MMscf/d
Casing Pressure| psia
Tubing Pressure| psia
Active Pressure| psia
Line Pressure| psia
Sandface Pressure| psia

4. Prediction Targets

The two prediction targets are:

1. Oil Volume: Daily oil production rate, expressed in stb/d.
2. Gas Volume: Daily gas production rate, expressed in scf/d.

Separate XGBoost regression models are developed for these targets.

5. Data Preparation

The implementation follows these data preparation procedures:

- Loading the production dataset from an Excel worksheet.
- Assigning descriptive column names.
- Removing observations containing missing values.
- Sorting observations chronologically using production time.
- Normalising input variables and prediction targets using MinMax scaling, with a range of 0 to 1.
- Dividing the dataset chronologically into 70% training data and 30% testing data.

6. Hyperparameter Optimisation

Bayesian optimisation is applied independently to the oil and gas prediction models using "BayesSearchCV".

The search process uses three-fold time-series cross-validation and 50 optimisation iterations.

The hyperparameter search space includes:

Hyperparameter| Search Range
Number of estimators| 50–500
Maximum tree depth| 3–10
Learning rate| 0.01–0.3
Subsample| 0.7–1.0
Column subsampling| 0.7–1.0

The best-performing hyperparameter configurations are subsequently used to train the final regression models.

7. Model Evaluation

Model performance is assessed using the following regression metrics:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Coefficient of Determination (R²).

MAE and RMSE are used as the principal evaluation metrics for comparing predictive performance.

Predicted and actual production values are also compared using scatter plots for both training and testing datasets.

8. Feature Importance Analysis

Feature importance is extracted separately from the trained oil and gas prediction models.

The analysis provides an indication of the relative contribution of the input variables to the predictive performance of each model.

The resulting feature importance plots are used to examine the relative importance of operating and production variables in predicting oil and gas production.

These importance scores represent model-based relationships and should not be interpreted as direct evidence of causal effects.

9. Role in Gas-Lift Optimisation

The trained XGBoost models serve as surrogate models within the gas-lift optimisation framework.

The optimisation algorithms generate candidate gas-lift injection-rate profiles, which are incorporated into the model input variables to predict the corresponding production responses.

The predicted oil and gas production responses are subsequently used to evaluate the optimisation objectives.

Both GA and PSO utilise this surrogate modelling approach.

10. Implementation

The main implementation is contained in:

"xgboost_surrogate.py"

The script includes data preparation, model training, Bayesian hyperparameter optimisation, model evaluation, prediction visualisation and feature importance analysis.

11. Limitations and Considerations

The predictive performance of the surrogate models depends on the quality and representativeness of the historical production data.

The optimisation results are also influenced by the accuracy of the surrogate predictions and the operating conditions represented in the training dataset.

The model should therefore be applied within an appropriate range of operating conditions, with care taken when evaluating injection strategies outside the observed data range.
