# Credit Risk Classification and OOS Forecasting Project

This project applies machine learning to multiclass credit-risk assessment. It turns raw loan and account records into leakage-controlled risk-group predictions for two five-class targets, NHOMNO and NHOMNOMOI, then tests how well the selected model holds up when the portfolio moves forward in time or differs from the training population.

## Why This Project Matters

Traditional credit assessment relies heavily on expert judgment and the qualitative 5 Cs: Character, Capacity, Capital, Collateral and Conditions. That judgment remains important, but it can be difficult to apply consistently at portfolio scale. A quantitative model can add a repeatable second view, surface nonlinear patterns and help credit teams prioritize manual review.

Credit-risk data also creates practical modeling challenges: severe class imbalance, extreme but valid exposure values, mixed date formats, leakage-prone account descriptions and changing product or customer mixes. The project addresses those issues explicitly instead of treating model accuracy as the only objective.

## Research Questions

1. How can raw loan and account data be cleaned, transformed and standardized into reliable, leakage-controlled predictors for five credit-risk groups?
2. Which traditional or ensemble classifier provides the best class-balanced performance for NHOMNO and NHOMNOMOI?
3. How stable is the selected model under temporal and out-of-sample distribution shift, and which risk drivers can inform business action?

## Data Scope

| Dataset | Role | Size |
|---|---|---:|
| Training data | EDA, model development and labeled evaluation | 27,001 raw rows |
| Modeling data | Training data after removing 44 exact duplicates and 8 conflicting-label rows | 26,949 rows |
| OOS data | Unlabeled portfolio scoring | 25,000 rows |

Both targets contain five ordered credit-risk groups and are highly imbalanced. Group 1 accounts for roughly 78% of the training data, while some minority groups represent only about 2%. Macro F1 is therefore the primary model-selection metric because it gives equal importance to every class.

## End-to-End Workflow

### 1. Exploratory Data Analysis (EDA)

Inspect the training and OOS schemas, data types, missingness, duplicate rows, numeric percentiles and category frequencies. Plot the distribution of each target, log-transformed balances, interest rates and common categories by product, tenor and customer type. Record the original OOS row order for the scoring output.

Group 1 dominates both targets and exposure values have a long right tail. These findings motivate stratified sampling, class weights, Macro F1 for model selection and fold-fitted clipping for extreme balances.

### 2. Data Cleaning and Leakage Control

- Remove 44 exact duplicates and 8 rows from four groups where identical predictor profiles have conflicting labels, leaving 26,949 modeling rows.
- Keep `NHOMNO` and `NHOMNOMOI` out of both predictor sets. Exclude the label proxy `NHOMNO_TCBS`, the overdue-status fields `CURRMIACCTTYPCD` and `MIACCTTYPDESC`, and descriptions that duplicate retained codes (`DESC_TIME` and `MJACCTTYPDESC`). Keep `SEX` for the post-model subgroup audit.
- Standardize Excel serial dates and day-first date strings, convert decimal commas to points for numeric parsing, and normalize category codes and currency labels. Audit malformed dates, non-positive terms, negative balances and discrepancies between balance fields.

### 3. Feature Engineering

| Feature group | Transformations | Purpose |
|---|---|---|
| Loan timing and date quality | Calculate `TERM_DAYS`, extract opening and maturity year/month, and flag invalid, reversed or equal dates. Treat non-positive terms as missing. | Capture tenor and origination cohorts while retaining records with date anomalies. |
| Exposure and utilization | Divide `CURR_BAL` by `BASE_BAL` with a small stabilizer. Apply `log1p` to `BASE_BAL` and `DUNO_QD`, and flag `DUNO_QD` above `BASE_BAL`. | Represent exposure, utilization and balance anomalies. The utilization ratio uses balances in the same currency. |
| Currency | Flag non-VND currencies and currencies absent from the fitting data. | Identify currency profiles outside the model's training experience. |
| Interest rate and loan purpose | Flag zero interest and extract the leading numeric code from `MUCDICHVAY`. | Retain zero-rate cases and create a standardized loan-purpose segment. |

The exposure features are derived after clipping the monetary inputs. The pipeline skips the `DUNO_QD / BASE_BAL` ratio because `DUNO_QD` can represent converted exposure while `BASE_BAL` stays in the original currency.

### 4. Preprocessing and Feature Selection

1. **Clip extreme values.** Winsorize `BASE_BAL`, `CURR_BAL`, `DUNO_QD` and `LAISUAT` at the 1st and 99th percentiles estimated from the fitting data.
2. **Encode and scale.** Impute numeric values with the training median. Normalize missing text values to `Unknown` and use a most-frequent fallback in the categorical pipeline. Apply one-hot encoding, grouping categories seen fewer than 50 times and handling unseen categories at scoring time. Apply `RobustScaler` to numeric features for Logistic Regression. The tree models use unscaled numeric inputs.
3. **Test how many features to keep.** Apply `SelectPercentile` with the `f_classif` score after transformation. Search 50%, 70% and 100% retention for Logistic Regression and Decision Tree, and 70% and 100% for the ensembles. The selected Random Forest kept 100% for both targets, yielding 226 transformed features for `NHOMNO` and 221 for `NHOMNOMOI` in the holdout evaluation.

The fitted transformations and feature selector are estimated separately within each cross-validation training fold. The fitted pipeline then applies those settings to that fold's validation data.

### 5. Model Development and Tuning

Train a separate five-class classifier for each target. Use a stratified 75/25 split with a fixed random seed (42). Within the 75% training partition, use three shuffled stratified folds to compare baseline and tuned versions of each model. `RandomizedSearchCV` evaluates up to six configurations per model and target, including the feature-retention setting.

| Model | Role | Parameters explored in addition to feature retention |
|---|---|---|
| Multinomial Logistic Regression | Linear baseline | Regularization strength (`C`) |
| Decision Tree | Single-tree baseline | Maximum depth and minimum samples per leaf |
| Random Forest | Bagged tree ensemble | Maximum depth and minimum samples per leaf, with 100 trees and square-root feature sampling |
| Extra Trees | More randomized tree ensemble | Maximum depth and minimum samples per leaf, with 100 trees and square-root feature sampling |

Use balanced class weights for Logistic Regression, Decision Tree and Extra Trees. Random Forest computes balanced weights within each bootstrap sample. Select the winning model for each target by mean cross-validated Macro F1 on the training partition. The 25% holdout is reserved for evaluation.

### 6. Holdout Evaluation

- **Overall and class-balanced performance.** Compare accuracy, balanced accuracy, and macro and weighted F1. Use confusion matrices, per-class precision and recall, and class support to see which groups are missed.
- **Discrimination.** Report macro and weighted one-vs-rest ROC-AUC and Gini, along with per-class ROC-AUC and average precision.
- **Severity of errors.** Use mean absolute distance between predicted and actual risk groups and quadratic weighted kappa. Track predictions that miss by at least two groups and count severe underestimation separately.

### 7. Out-of-Sample Scoring and Drift Diagnostics

Before scoring, compare the training and OOS portfolios on missingness, unseen categories, product and loan-purpose mix, balance and interest-rate percentiles, origination and maturity dates, and loan terms. Check currency composition and whether `CURR_BAL` and `DUNO_QD` match.

Refit each selected pipeline on all 26,949 cleaned training records. Score the 25,000 unlabeled OOS records and append both predictions in the original row order. Verify the export's row count, column order, non-missing predictions and valid class labels (1–5). Compare the OOS predicted class shares with the observed training class shares as a diagnostic.

### 8. Temporal Robustness and Date-Feature Sensitivity

Refit the selected configurations on the 20,248 records with an `OPEN_DATE` through 2018-11-20 and evaluate them on the 6,701 records opened after that cutoff. This measures performance on later originations under a chronological split.

Compare three refitted variants on the temporal split and in OOS scoring. The variants use the full feature set, neutralize opening and maturity years, or neutralize all features engineered from the raw dates, including months, term length and date-quality flags. The original tenor code `ID_TIME` remains in all variants. Use labeled metrics for the temporal split and predicted class shares for the unlabeled OOS portfolio.

### 9. Model Interpretation and Subgroup Review

Measure permutation importance by shuffling one original input at a time and recording the average drop in Macro F1 across five repeats on up to 3,000 holdout records per target. Shuffling an input date captures its contribution through all features derived from that date.

For recorded `SEX` categories with at least 30 holdout records, compare Macro F1, the predicted share in groups 4–5 and recall for actual groups 4–5. Include missing values as an `UNKNOWN` subgroup and consider sample size when reading differences across groups.

## Model Results

The tuned Random Forest is selected for both targets because it produces the highest cross-validated Macro F1.

| Target | CV Macro F1 | Holdout Accuracy | Holdout Balanced Accuracy | Holdout Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `NHOMNO` | 0.6197 | 0.8796 | 0.6197 | 0.6128 | 0.9290 |
| `NHOMNOMOI` | 0.5983 | 0.8692 | 0.5910 | 0.5955 | 0.8997 |

For both targets, tuning selected 100 trees, a minimum of three samples per leaf, no depth limit and all transformed features. Compared with the baseline Random Forest, tuning raised holdout balanced accuracy from 0.5424 to 0.6197 for `NHOMNO` and from 0.5068 to 0.5910 for `NHOMNOMOI`. Overall accuracy fell by about 3–4 percentage points, while holdout Macro F1 improved for both targets.

The selected models recover about 94% of true group-1 cases and 83–84% of group-5 cases. Recall for groups 2–4 ranges from 34% to 53% across the two targets.

## Robustness and OOS Findings

Random holdout results do not fully transfer to future-period data.

| Target | Temporal Accuracy | Temporal Macro F1 | Temporal Macro ROC-AUC |
|---|---:|---:|---:|
| `NHOMNO` | 0.8405 | 0.2816 | 0.7977 |
| `NHOMNOMOI` | 0.8254 | 0.2861 | 0.7482 |

Temporal Macro F1 falls from about 0.60 on the random holdout to about 0.28. Neutralizing the year signal or the full set of date-derived features reduces temporal Macro F1 further for both targets, even as temporal balanced accuracy improves.

| Target | Observed group 4 in training | Predicted group 4 in OOS | Predicted group 5 in OOS |
|---|---:|---:|---:|
| `NHOMNO` | 2.683% | 59.144% | 1.988% |
| `NHOMNOMOI` | 2.902% | 59.040% | 2.436% |

Neutralizing year features reduces the predicted group-4 share to roughly 16–17% while raising group 5 to roughly 59–60%. The OOS portfolio also has a different product and loan-purpose mix. Its median origination date is March 2020 versus April 2018 in the training data, and its median loan term is 366 days versus 1,461 days. These differences and the sensitivity results make the prediction shift worth investigating. Observed risk-group prevalence and model performance in OOS require ground-truth labels.

## Business Insights

Permutation importance identifies a consistent set of drivers across both targets:

- **Maturity and origination timing** (`NGAYDENHAN`, `OPEN_DATE`, `ID_TIME`) capture vintage, tenor and maturity-bucket risk.
- **Exposure variables** (`BASE_BAL`, `CURR_BAL`, `DUNO_QD`) support limit, utilization and concentration monitoring.
- **Branch and product context** (`ORGNBR`, `PARENTORGNBR`, `MUCDICHVAY`, `MJACCTTYPCD`) helps locate segments that need deeper portfolio review.
- **Interest rate** (`LAISUAT`) can reveal pricing or product patterns, but should not be treated as a standalone causal driver.
- **Sensitive attributes** are handled cautiously: `SEX` is excluded from training and used only for post-model fairness checks.

## Recommendations

1. **Use the model as decision support first.** Combine risk-group predictions with credit-officer judgment; do not use the current model for fully automated approvals or rejections.
2. **Prioritize targeted review.** Monitor high-risk predictions by vintage, maturity bucket, exposure size, branch, product and loan purpose, while treating the unusual OOS group-4 concentration as a drift alert.
3. **Create a model-monitoring layer.** Track input PSI, unseen categories, missingness, predicted class shares and performance by class once labels arrive.
4. **Recalibrate with recent labeled data.** Retrain on a rolling or scheduled basis, with an initial 3-6 month review window or earlier when drift thresholds are breached.
5. **Gate automation on evidence.** Consider low-risk auto-decisioning only after stable temporal validation, calibrated probabilities, fairness review and business-approved thresholds are demonstrated.

## Limitations

- The OOS data is unlabeled, so OOS predictive performance cannot be measured directly.
- Temporal performance is materially weaker than random holdout performance. The project documents shifts in the scoring population, while the cause of the performance drop needs further investigation.
- Permutation importance describes predictive contribution, not causality.
- The model should be independently validated, calibrated and monitored before any production credit decisioning.
