# StackOverflow-Compensation-Model
#### How to run:
- Download all the results.csv and rename to fit the program.
- https://github.com/StackExchange/Survey/tree/main/packages/archive
- Install pandas, statsmodels, xgboost, sklearn
- HarmonizingDifferencesBetweenYears.py creates the combined_2023_2026.csv file
- Compensation2023-2026.py creates the model using the data from combined_2023_2026.csv with the statsmodels library.
- CompareYears has a lot of helper functions that is used in Compensation2023-2026.py
- The next model is XGBoost which is a gradient boosted decision tree modeling algorithm, it also uses the same combined_2023_2026.csv file
- The output from Compensation2023-2026.py and XGBoost.py is in output directory
