# Assignment 3 — Diabetes Prediction with Spark MLlib

## Preprocessing and pipeline

The features are pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age. The target `Outcome` is 1 for a positive diabetes outcome and 0 for a negative outcome.

The program converts the fields to numeric values and treats zeros in glucose, blood pressure, skin thickness, insulin, and BMI as missing. A count of zero pregnancies is valid. Each pipeline uses a median `Imputer`, `VectorAssembler`, `StandardScaler`, and a classifier. The pipeline is fitted on the training subset and applied to the test records and synthetic patients.

## Model comparison

All three models used 645 training records and 123 test records. Decision Tree was selected for the highest positive-class F1 (0.7391) and also had the highest accuracy (80.49%) on this split. Logistic Regression had the highest precision (78.13%). [Comparison table and predictions](output.txt)

## Distributed processing

Spark distributes DataFrame partitions across executors for feature processing and prediction. During training, MLlib combines statistics across partitions, such as counts for candidate tree splits. Caching lets the three pipelines reuse the training and test subsets.
