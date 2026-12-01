import pandas as pd
import numpy as np

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv("combined_2023_2026.csv")
years = range(2023, 2027)

import CompareYears as cy

variables = ['Age', 'DevType', 'EdLevel', 'WorkExp', 'OrgSize', 'AISelect', 'Year']
categorical_variables = ['Age', 'DevType', 'EdLevel', 'OrgSize']
for col in categorical_variables:
    valid_selections = cy.FindWhatsInAll(df, years, col, False)
    df = df[df[col].isin(valid_selections)]

df["Year"] = df["Year"] - years[0]

df = df.dropna(subset=variables + ["ConvertedCompYearlyInflation"])

# This is a reminder that a forest regressor model does not recognize
# categories in plain text, it only recognizes them if they're labeled in numbers
for col in categorical_variables:
    df[col] = df[col].astype("category")


model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=0)

train = df[df["Year"] < 3]
test = df[df["Year"] == 3]

X_train = train[variables]
y_train = np.log(train["ConvertedCompYearlyInflation"])

model.fit(X_train, y_train)

X_test = test[variables]
y_test = np.log(test["ConvertedCompYearlyInflation"])
y_pred = model.predict(X_test)

print ("Test R²: ", r2_score(y_test, y_pred))
print ("Test MAE: ", mean_absolute_error(y_test, y_pred))
print ("Test RMSE: ", np.sqrt(mean_squared_error(y_test, y_pred)))

result = permutation_importance(model, X_test, y_test, random_state=0)
importance = pd.Series(result.importances_mean, index=variables).sort_values(ascending=False)
print(importance)