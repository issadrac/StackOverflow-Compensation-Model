import pandas as pd
import numpy as np
import re 

def find_multiselect_options(df, column):
    """
    Finds options that appear inside ;X; in a row and if that happens then the column is considered multiselect
    """
    values = df[column].dropna().astype(str).str.strip()

    # Find options appearing in the middle of a semicolon-separated value
    middle_options = (
        values
        .str.extractall(r";\s*([^;]+?)\s*;")[0]
        .str.strip()
        .dropna()
        .unique()
    )
    
    if len(middle_options) > 0:
        return df[column].dropna().str.split(";").explode().str.strip().unique()
    else:
        return []


def compareColumn(df, years, column, getOutput=False, PRINT=True):
    allOfThem = []
    for year in years:
        yearly_data = df[df["Year"]==year]
        multiselectOptions = find_multiselect_options(yearly_data, column)
        if PRINT:
            print(year)
        if len(multiselectOptions) > 0:
            if PRINT:
                print(multiselectOptions)
            if getOutput:
                allOfThem.append(multiselectOptions)
        else:
            if PRINT:
                print(yearly_data[column].unique())
            if getOutput:
                allOfThem.append(yearly_data[column].unique())
        if PRINT:
            print()
    if PRINT:
        print()
    if getOutput:
        return allOfThem

def FindWhatsNotIn(df, years, column, printIn=True, printNotIn=True):
    selection_all_years = compareColumn(df, years, column, True, False)
    set_selections = [{value for value in selection if pd.notna(value)} for selection in selection_all_years]
    
    current = 0
    for year in years:
        addingAllButOneSet = set()
        for i, set_year in enumerate(set_selections):
            if i != current:
                addingAllButOneSet.update(set_year)
            else:
                if printIn:
                    print(f"Variables in {year}:")
                    print(sorted(set_year))
        notIn = addingAllButOneSet - set_selections[current]
        if printNotIn:
            print(f"Everything not included in {year} for column: {column}")
            print(sorted(notIn))
        if printNotIn or printIn:
            print()
        current += 1
   
def FindWhatsInAll(df, years, column, PRINT=False):
    selection_all_years = compareColumn(df, years, column, True, False)

    set_selections = [{value for value in selection if pd.notna(value)} for selection in selection_all_years]
    if not set_selections:
        return set()

    combiningSet = set_selections[0]
    for set_year in set_selections[1:]:
        combiningSet.intersection_update(set_year)
    if PRINT:
        print("All selections shared in years:", years)
        print(sorted(combiningSet))

    return combiningSet

def GetCounts(df, years, column, string, NOT=False):
    counts = {}
    for year in years:
        yearly_data = df[df["Year"] == year]
        matches = yearly_data[column].astype("string").str.contains(string, na=False, regex=False)
        if NOT:
            matches = ~matches
        counts[year] = int(matches.sum())

    return counts

def CountsPerYear(df, years, column, MULTI=False, PRINT=True):
    results = []

    for year in years:
        yearly_data = df[df["Year"] == year].copy()

        valid_mask = yearly_data[column].notna()

        if MULTI:
            valid_mask &= yearly_data[column].astype(str).str.strip().ne("")

            values = (
                yearly_data[column]
                .fillna("N/A")
                .astype(str)
                .str.split(";")
                .explode()
                .str.strip()
                .replace("", "N/A")
            )
            counts = values.value_counts(dropna=False)
        else:
            counts = yearly_data[column].value_counts(dropna=False)

        year_counts = counts.rename_axis(column).reset_index(name="Count")
        year_counts.insert(0, "Year", year)

        total_respondents = len(yearly_data)
        total_non_na = valid_mask.sum()

        year_counts["Percentage"] = (
            year_counts["Count"] / total_respondents * 100
            if total_respondents > 0
            else 0
        )

        year_counts["Percentage_No_NA"] = (
            year_counts["Count"] / total_non_na * 100
            if total_non_na > 0
            else 0
        )

        # N/A should not receive a percentage in the no-NA calculation
        year_counts.loc[
            year_counts[column].astype(str).eq("N/A"),
            "Percentage_No_NA"
        ] = pd.NA

        results.append(year_counts)

        if PRINT:
            print("Year:", year)
            print(year_counts)
            print()

    return (
        pd.concat(results, ignore_index=True)
        if results
        else pd.DataFrame(
            columns=[
                "Year",
                column,
                "Count",
                "Percentage",
                "Percentage_No_NA",
            ]
        )
    )
    
#years = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
#FindWhatsInAll(years, "DevType")


def GetTestResults(df, years, formula, PRINT=True):
    import statsmodels.formula.api as smf
    import numpy as np
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )
    df = df.dropna(subset="WorkExp")
    # Split the data
    train_df = df[df["Year"] < years[-1] - years[0]].copy()
    test_df = df[df["Year"] == years[-1] - years[0]].copy()

    # Fit model on training data
    model_test = smf.ols(
        formula=formula,
        data=train_df
    ).fit(cov_type="HC3")

    # Actual and predicted log compensation
    y_actual_log = np.log(test_df["ConvertedCompYearlyInflation"])
    y_pred_log = model_test.predict(test_df)

    # Log-scale metrics
    mae = mean_absolute_error(y_actual_log, y_pred_log)
    rmse = np.sqrt(mean_squared_error(y_actual_log, y_pred_log))
    test_r2 = r2_score(y_actual_log, y_pred_log)

    # Reverse log transformation
    y_actual = np.exp(y_actual_log)
    y_pred = np.exp(y_pred_log)

    # Original-scale metrics (USD)
    r_mae = mean_absolute_error(y_actual, y_pred)
    r_rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    r_r2 = r2_score(y_actual, y_pred)

    # Baseline: training-set mean in log space
    baseline_pred_log = np.repeat(
        np.log(train_df["ConvertedCompYearlyInflation"]).mean(),
        len(test_df)
    )

    # Baseline metrics on log scale
    baseline_mae = mean_absolute_error(y_actual_log, baseline_pred_log)
    baseline_rmse = np.sqrt(
        mean_squared_error(y_actual_log, baseline_pred_log)
    )

    # Baseline predictions on original scale
    baseline_pred = np.exp(baseline_pred_log)

    # Baseline metrics in USD
    r_baseline_mae = mean_absolute_error(y_actual, baseline_pred)
    r_baseline_rmse = np.sqrt(
        mean_squared_error(y_actual, baseline_pred)
    )

    # Percentage improvements
    mae_improvement = 100 * (1 - mae / baseline_mae)
    rmse_improvement = 100 * (1 - rmse / baseline_rmse)

    r_mae_improvement = 100 * (1 - r_mae / r_baseline_mae)
    r_rmse_improvement = 100 * (1 - r_rmse / r_baseline_rmse)

    if PRINT:
        print("\n--- Log Scale ---")
        print(f"R-Squared: {test_r2:.4f}")
        print(f"Baseline MAE: {baseline_mae:.4f}")
        print(f"Model MAE: {mae:.4f}")
        print(f"MAE Improvement: {mae_improvement:.2f}%")
        print()
        print(f"Baseline RMSE: {baseline_rmse:.4f}")
        print(f"Model RMSE: {rmse:.4f}")
        print(f"RMSE Improvement: {rmse_improvement:.2f}%")

        print("\n--- Original Scale (USD) ---")
        print(f"R-Squared: {r_r2:.4f}")
        print(f"Baseline MAE: ${r_baseline_mae:,.2f}")
        print(f"Model MAE: ${r_mae:,.2f}")
        print(f"MAE Improvement: {r_mae_improvement:.2f}%")
        print()
        print(f"Baseline RMSE: ${r_baseline_rmse:,.2f}")
        print(f"Model RMSE: ${r_rmse:,.2f}")
        print(f"RMSE Improvement: {r_rmse_improvement:.2f}%")
        print()
        percentage_errors = (
            np.abs(y_actual - y_pred) / y_actual
        ) * 100
        
        mdape = np.median(percentage_errors)
        
        print(f"Median Absolute Percentage Error: {mdape:.2f}%")
        for threshold in [10, 20, 30, 50]:
            accuracy = np.mean(percentage_errors <= threshold) * 100
        print(f"Within {threshold}%: {accuracy:.2f}%")

    return {
        "model": model_test,
        "R2_log": test_r2,
        "MAE_log": mae,
        "RMSE_log": rmse,
        "R2": r_r2,
        "MAE": r_mae,
        "RMSE": r_rmse,
        "baseline_MAE_log": baseline_mae,
        "baseline_RMSE_log": baseline_rmse,
        "baseline_MAE": r_baseline_mae,
        "baseline_RMSE": r_baseline_rmse
    }

def AI_Tests(df, model, print_influential_instance_results=False, original_mean = 0):
    # AI TESTS ----------------------------------
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.api as sm
    
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson
    
    
    # ============================================================
    # 1. Basic model diagnostics
    # ============================================================
    
    X = model.model.exog
    y = model.model.endog
    n, p = X.shape
    
    print("========== BASIC DIAGNOSTICS ==========")
    print("Observations:", n)
    print("Design matrix columns:", p)
    print("Matrix rank:", np.linalg.matrix_rank(X))
    print("Condition number:", np.linalg.cond(X))
    print("R-squared:", model.rsquared)
    print("Adjusted R-squared:", model.rsquared_adj)
    print("AIC:", model.aic)
    print("BIC:", model.bic)
    
    
    # ============================================================
    # 2. VIF for individual design-matrix columns
    # ============================================================
    
    print("\n========== INDIVIDUAL VIF VALUES ==========")
    
    vif_results = []
    
    for i, column_name in enumerate(model.model.exog_names):
        if column_name == "Intercept":
            continue
    
        try:
            vif_value = variance_inflation_factor(X, i)
        except Exception:
            vif_value = np.inf
    
        vif_results.append({
            "column": column_name,
            "VIF": vif_value
        })
    
    vif_df = pd.DataFrame(vif_results).sort_values(
        "VIF",
        ascending=False
    )
    
    print(vif_df.to_string(index=False))
    
    
    # ============================================================
    # 3. VIF grouped by model term
    #    This is more useful with categorical variables
    # ============================================================
    
    print("\n========== TERM-LEVEL VIF VALUES ==========")
    
    import patsy
    
    # Recreate the design matrix from the model formula
    y_design, x_design = patsy.dmatrices(
        model.model.formula,
        model.model.data.frame,
        return_type="dataframe"
    )
    design_info = x_design.design_info
    term_vif_results = []
    for term_name, column_slice in design_info.term_name_slices.items():
    
        if term_name == "Intercept":
            continue
    
        term_columns = x_design.columns[column_slice]
    
        term_vifs = vif_df[
            vif_df["column"].isin(term_columns)
        ]["VIF"]
    
        term_vif_results.append({
            "term": term_name,
            "maximum_VIF": term_vifs.max(),
            "average_VIF": term_vifs.mean(),
            "number_of_columns": len(term_columns)
        })
    
    term_vif_df = pd.DataFrame(term_vif_results).sort_values(
        "maximum_VIF",
        ascending=False
    )
    
    print(term_vif_df.to_string(index=False))
    
    
    # ============================================================
    # 4. Residual diagnostics
    # ============================================================
    
    residuals = model.resid
    fitted_values = model.fittedvalues
    
    influence = model.get_influence()
    
    studentized_residuals = influence.resid_studentized_internal
    leverage = influence.hat_matrix_diag
    cooks_distance = influence.cooks_distance[0]
    
    diagnostics_df = pd.DataFrame({
        "fitted": fitted_values,
        "residual": residuals,
        "studentized_residual": studentized_residuals,
        "leverage": leverage,
        "cooks_distance": cooks_distance
    }, index=model.model.data.row_labels)
    
    # ============================================================
    # 5. Diagnostic plots
    # ============================================================
    
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 11)
    )
    
    # Residuals versus fitted values
    sns.residplot(
        x=fitted_values,
        y=residuals,
        lowess=True,
        scatter_kws={"alpha": 0.35},
        line_kws={"color": "red"},
        ax=axes[0, 0]
    )
    
    axes[0, 0].axhline(0, color="black", linestyle="--")
    axes[0, 0].set_title("Residuals vs Fitted Values")
    axes[0, 0].set_xlabel("Fitted Values")
    axes[0, 0].set_ylabel("Residuals")
    
    
    # Normal Q-Q plot
    sm.qqplot(
        residuals,
        line="45",
        fit=True,
        ax=axes[0, 1]
    )
    
    axes[0, 1].set_title("Normal Q-Q Plot")
    
    
    # Scale-location plot
    sqrt_abs_studentized = np.sqrt(
        np.abs(studentized_residuals)
    )
    
    axes[1, 0].scatter(
        fitted_values,
        sqrt_abs_studentized,
        alpha=0.35
    )
    
    sns.regplot(
        x=fitted_values,
        y=sqrt_abs_studentized,
        scatter=False,
        lowess=True,
        line_kws={"color": "red"},
        ax=axes[1, 0]
    )
    
    axes[1, 0].set_title("Scale-Location Plot")
    axes[1, 0].set_xlabel("Fitted Values")
    axes[1, 0].set_ylabel(
        "Square Root of Absolute Studentized Residual"
    )
    
    
    # Residuals versus leverage
    axes[1, 1].scatter(
        leverage,
        studentized_residuals,
        alpha=0.35
    )
    
    axes[1, 1].axhline(0, color="black", linestyle="--")
    
    high_leverage_cutoff = 2 * p / n
    axes[1, 1].axvline(
        high_leverage_cutoff,
        color="red",
        linestyle="--",
        label=f"Leverage cutoff = {high_leverage_cutoff:.4f}"
    )
    
    axes[1, 1].set_title("Residuals vs Leverage")
    axes[1, 1].set_xlabel("Leverage")
    axes[1, 1].set_ylabel("Studentized Residuals")
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    
    # ============================================================
    # 6. Influential observations
    # ============================================================
    
    print("\n========== INFLUENTIAL OBSERVATIONS ==========")
    
    cook_cutoff = 4 / n
    
    print("Cook's distance cutoff:", cook_cutoff)
    print("High-leverage cutoff:", high_leverage_cutoff)
    
    influential_observations = diagnostics_df[
        (diagnostics_df["cooks_distance"] > cook_cutoff)
        | (diagnostics_df["leverage"] > high_leverage_cutoff)
        | (np.abs(diagnostics_df["studentized_residual"]) > 3)
    ].sort_values(
        "studentized_residual",
        ascending=False,
        key=lambda x: x.abs()
    )
    
    print(
        influential_observations.head(25).to_string()
    )
    
    print()
    print()
    pd.set_option("display.float_format", "{:.2f}".format)
    if print_influential_instance_results:
        df["WorkExp"] = df["WorkExp"] + original_mean
        df["Year"] = df["Year"] + 2023
        rows = df.loc[influential_observations.head(25).index, ["ID", "Year", "Age", "OrgSize", "WorkExp", "DevType", "ConvertedCompYearly", "ConvertedCompYearlyInflation"]]
        df["WorkExp"] = df["WorkExp"] - original_mean
        df["Year"] = df["Year"] - 2023
        print(rows.to_string())
    # ============================================================
    # 7. Heteroskedasticity test
    # ============================================================
    
    print("\n========== BREUSCH-PAGAN TEST ==========")
    
    bp_results = het_breuschpagan(
        residuals,
        X
    )
    
    bp_labels = [
        "LM statistic",
        "LM p-value",
        "F statistic",
        "F p-value"
    ]
    
    print(dict(zip(bp_labels, bp_results)))
    
    
    # ============================================================
    # 8. Durbin-Watson statistic
    # ============================================================
    
    print("\n========== DURBIN-WATSON ==========")
    print(durbin_watson(residuals))
    
    
    # ============================================================
    # 9. Save diagnostic tables if desired
    # ============================================================
    
    vif_df.to_csv("Created/output/individual_vif_results.csv", index=False)
    term_vif_df.to_csv("Created/output/term_vif_results.csv", index=False)
    diagnostics_df.to_csv("Created/output/observation_diagnostics.csv")
    
    from statsmodels.stats.multitest import multipletests
    import pandas as pd
    
    # Exclude the intercept unless you specifically want to test it
    p_values = model.pvalues.drop("Intercept")
    
    reject, p_corrected, _, _ = multipletests(
        p_values,
        method="fdr_bh"
    )
    
    results = pd.DataFrame({
        "term": p_values.index,
        "original_p": p_values.values,
        "adjusted_p": p_corrected,
        "significant_after_fdr": reject
    })
    
    print(results.to_string(index=False))
    
    wald_table = model.wald_test_terms(
        skip_single=False,
        scalar=True
    ).table.copy()
    
    print(wald_table.columns)  # optional: inspect column names
    
    joint_results = wald_table.reset_index()
    joint_results = joint_results.rename(columns={
        "index": "term",
        "pvalue": "original_p"
    })
    
    p_values = joint_results["original_p"].astype(float)
    
    reject, adjusted_p, _, _ = multipletests(
        p_values,
        method="fdr_bh"
    )
    
    joint_results["adjusted_p"] = adjusted_p
    joint_results["significant_after_fdr"] = reject
    
    print(joint_results.to_string(index=False))


def XGBoost_Tests(
    pipeline,
    X_train,
    y_train,
    X_test,
    y_test,
    test_index=None,
    PRINT=True,
    PLOT=True,
    save_prefix=None
):
    """
    Diagnostics for an XGBoost regression pipeline.

    Unlike AI_Tests(), this function does not calculate OLS-only diagnostics
    such as p-values, VIF, Cook's distance, leverage, AIC, or BIC. Instead it
    evaluates the fitted tree model using predictions, residuals, error
    patterns, and feature importance.

    y_train and y_test must be on the same scale used to train the model.
    In XGBoost.py, that scale is log1p(salary).
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy import stats
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    predictions = np.asarray(pipeline.predict(X_test))

    residuals = y_test - predictions
    absolute_errors = np.abs(residuals)

    log_r2 = r2_score(y_test, predictions)
    log_mae = mean_absolute_error(y_test, predictions)
    log_rmse = np.sqrt(mean_squared_error(y_test, predictions))

    # Mean-only baseline on the training target scale
    baseline_prediction = np.repeat(y_train.mean(), len(y_test))
    baseline_mae = mean_absolute_error(y_test, baseline_prediction)
    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline_prediction)
    )

    mae_improvement = 100 * (1 - log_mae / baseline_mae)
    rmse_improvement = 100 * (1 - log_rmse / baseline_rmse)

    # Convert log1p predictions back to salary dollars.
    actual_salary = np.expm1(y_test)
    predicted_salary = np.expm1(predictions)
    baseline_salary = np.expm1(baseline_prediction)

    salary_r2 = r2_score(actual_salary, predicted_salary)
    salary_mae = mean_absolute_error(actual_salary, predicted_salary)
    salary_rmse = np.sqrt(
        mean_squared_error(actual_salary, predicted_salary)
    )
    baseline_salary_mae = mean_absolute_error(
        actual_salary,
        baseline_salary
    )
    baseline_salary_rmse = np.sqrt(
        mean_squared_error(actual_salary, baseline_salary)
    )

    percentage_errors = (
        np.abs(actual_salary - predicted_salary) / actual_salary
    ) * 100

    mdape = np.median(percentage_errors)
    within_50 = np.mean(percentage_errors <= 50) * 100

    if PRINT:
        print("\n========== XGBOOST DIAGNOSTICS ==========")
        print("Training observations:", len(y_train))
        print("Testing observations:", len(y_test))

        print("\n--- Log Scale ---")
        print(f"R-squared: {log_r2:.4f}")
        print(f"Baseline MAE: {baseline_mae:.4f}")
        print(f"Model MAE: {log_mae:.4f}")
        print(f"MAE Improvement: {mae_improvement:.2f}%")
        print(f"Baseline RMSE: {baseline_rmse:.4f}")
        print(f"Model RMSE: {log_rmse:.4f}")
        print(f"RMSE Improvement: {rmse_improvement:.2f}%")

        print("\n--- Original Scale (USD) ---")
        print(f"R-squared: {salary_r2:.4f}")
        print(f"Baseline MAE: ${baseline_salary_mae:,.2f}")
        print(f"Model MAE: ${salary_mae:,.2f}")
        print(f"Baseline RMSE: ${baseline_salary_rmse:,.2f}")
        print(f"Model RMSE: ${salary_rmse:,.2f}")
        print(f"Median Absolute Percentage Error: {mdape:.2f}%")
        print(f"Within 50%: {within_50:.2f}%")

    diagnostics_df = pd.DataFrame({
        "actual_log_salary": y_test,
        "predicted_log_salary": predictions,
        "residual": residuals,
        "absolute_error": absolute_errors,
        "actual_salary": actual_salary,
        "predicted_salary": predicted_salary,
        "percentage_error": percentage_errors
    })

    if test_index is not None:
        diagnostics_df.index = test_index

    if PRINT:
        print("\n========== LARGEST ABSOLUTE ERRORS ==========")
        print(
            diagnostics_df
            .sort_values("absolute_error", ascending=False)
            .head(25)
            .to_string()
        )

    # Feature importance from the fitted XGBoost estimator.
    feature_importance_df = pd.DataFrame()
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        xgb_model = pipeline.named_steps["model"]

        feature_names = preprocessor.get_feature_names_out()
        importances = xgb_model.feature_importances_

        feature_importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values(
            "importance",
            ascending=False
        )

        if PRINT:
            print("\n========== TOP XGBOOST FEATURE IMPORTANCE ==========")
            print(feature_importance_df.head(25).to_string(index=False))
    except Exception as error:
        print("Could not calculate XGBoost feature importance:", error)

    if PLOT:
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        axes[0, 0].scatter(
            predictions,
            residuals,
            alpha=0.35
        )
        axes[0, 0].axhline(0, color="black", linestyle="--")
        axes[0, 0].set_title("XGBoost Residuals vs Predicted Values")
        axes[0, 0].set_xlabel("Predicted log salary")
        axes[0, 0].set_ylabel("Residual")

        stats.probplot(
            residuals,
            dist="norm",
            plot=axes[0, 1]
        )
        axes[0, 1].set_title("XGBoost Residual Q-Q Plot")

        axes[1, 0].scatter(
            predictions,
            np.sqrt(absolute_errors),
            alpha=0.35
        )
        axes[1, 0].set_title("XGBoost Scale-Location Plot")
        axes[1, 0].set_xlabel("Predicted log salary")
        axes[1, 0].set_ylabel("Square root of absolute error")

        axes[1, 1].scatter(
            actual_salary,
            predicted_salary,
            alpha=0.35
        )
        minimum = min(actual_salary.min(), predicted_salary.min())
        maximum = max(actual_salary.max(), predicted_salary.max())
        axes[1, 1].plot(
            [minimum, maximum],
            [minimum, maximum],
            color="red",
            linestyle="--"
        )
        axes[1, 1].set_title("Actual Salary vs Predicted Salary")
        axes[1, 1].set_xlabel("Actual salary")
        axes[1, 1].set_ylabel("Predicted salary")

        plt.tight_layout()

        if save_prefix is not None:
            plt.savefig(f"{save_prefix}_xgboost_diagnostics.png", dpi=200)
        else:
            plt.show()

    if save_prefix is not None:
        diagnostics_df.to_csv(
            f"{save_prefix}_xgboost_observation_diagnostics.csv"
        )
        feature_importance_df.to_csv(
            f"{save_prefix}_xgboost_feature_importance.csv",
            index=False
        )

    return {
        "predictions": predictions,
        "diagnostics": diagnostics_df,
        "feature_importance": feature_importance_df,
        "R2_log": log_r2,
        "MAE_log": log_mae,
        "RMSE_log": log_rmse,
        "R2": salary_r2,
        "MAE": salary_mae,
        "RMSE": salary_rmse,
        "baseline_MAE_log": baseline_mae,
        "baseline_RMSE_log": baseline_rmse,
        "baseline_MAE": baseline_salary_mae,
        "baseline_RMSE": baseline_salary_rmse,
        "median_absolute_percentage_error": mdape,
        "within_50_percent": within_50
    }
