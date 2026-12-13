1. Overview

This directory contains information relating to the production dataset used in the gas-lift production optimisation project.

The dataset originates from the SPE Data Repository, Data Set 1, Well Number 3, which contains historical production data from an Eagle Ford Shale well.

The dataset provides production and operating variables used in developing the machine-learning surrogate model.

2. Data Source

- Source: Society of Petroleum Engineers (SPE) Data Repository
- Dataset: Data Set 1
- Well: Well Number 3
- Field/Formation: Eagle Ford Shale

The original dataset should be appropriately acknowledged in any report, publication or other document that uses the data.

3. Relevant Dataset Variables

The dataset contains the following variables:

Variable| Description
Time (days)| Production time in days
Gas Volume (scf/d)| Daily gas production volume
Oil Volume (stb/d)| Daily oil production volume
Water Volume (stb/d)| Daily water production volume
GOR (scf/stb)| Gas-oil ratio
WC (%)| Water cut
Gas Lift Inj Volume (MMscf/d)| Gas-lift injection rate
Casing Pressure (psia)| Casing pressure
Tubing Pressure (psia)| Tubing pressure
Active Pressure (psia)| Active pressure
Line Pressure (psia)| Production line pressure
Sandface Pressure (psia)| Sandface pressure

4. Role of the Dataset

The production dataset provides the historical observations required for surrogate model development.

The relevant production and operating variables are used to establish relationships between gas-lift injection conditions and production responses.

The resulting surrogate model is subsequently integrated into the GA and PSO optimisation frameworks to evaluate alternative gas-lift injection strategies.

5. Data Availability

The original dataset is not included in this directory by default.

Users should obtain the dataset from its original source and comply with the applicable data-use and redistribution conditions.

6. Data Citation

The original SPE Data Repository dataset must be cited appropriately when used.

The complete bibliographic reference and source URL should be provided here once verified.
