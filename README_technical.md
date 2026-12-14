# Urban Infrastructure Failure Risk

## Additional Technical Details

### Data and validation design

| Split | Records | Failures | Non-failures | Used for |
| --- | ---: | ---: | ---: | --- |
| Training | 273 | 101 | 172 | Fit candidate pipelines |
| Validation | 91 | 33 | 58 | Compare and select configurations |
| Test | 92 | 34 | 58 | Evaluate the refitted model |

The split uses stratified sampling with seed 42. The first split reserves 20% for test. The second reserves 25% of the remaining development data for validation. The CSV has eight continuous and two categorical predictors, one inspector identifier and one binary target.

### Cleaning and preprocessing

- **Category labels.** Replace `sumer` with `summer` and `morni7ng` with `morning` before one-hot encoding. Unseen categories are handled with `handle_unknown="ignore"`.
- **Missing values.** The original CSV has 11 missing cells across five numeric columns and zero exact duplicate rows. Each numeric column uses its median fitted on the relevant training partition.
- **Suspect reading.** In the training data, `material_flexibility = 91.16` was separated from the next-highest value, 40.45. The analysis flags values above 60 as suspected errors. The cutoff is a dataset-specific assumption because the data dictionary gives no valid range. The flagged training value is imputed with the unflagged training median (31.91). The training sample standard deviation falls from 4.45 to 2.66.
- **Scaling and leakage control.** Standardise numeric inputs for logistic regression and the MLP. The decision tree uses unscaled numeric inputs. Fit imputation, scaling and encoding inside each candidate pipeline on train, then refit them on train + validation for the selected model.

### Model configurations

| Family | Configurations | Fixed settings |
| --- | --- | --- |
| Logistic regression | `C = 0.01, 0.1, 1, 10` | L-BFGS, max 3,000 iterations |
| Decision tree | `(depth, minimum leaf size) = (2,5), (4,5), (8,5), (unrestricted,1)` | Seed 42 |
| MLP | `(hidden units, alpha) = (4,0.1), (8,0.1), (16,0.1), (16,1)` | One tanh hidden layer, L-BFGS, max 3,000 iterations and 50,000 function evaluations, seed 42 |

The grid varies regularisation strength, tree complexity and hidden-layer width. Validation AP determines the winner across all 12 runs. Train AP helps diagnose overfitting. The unrestricted tree reached 1.0000 train AP and 0.6450 validation AP. The selected logistic model led the `C = 1` configuration by roughly 0.0034 validation AP on this split.

### Permutation importance and standalone prediction

Permutation importance measures the mean drop in validation AP after shuffling one original feature, repeated 50 times with seed 42. The full pipeline used for shuffling is fitted on train. Each standalone model uses the selected logistic settings and one predictor. For standalone validation AP it fits on train. For standalone test AP it fits on train + validation.

| Feature | Validation AP drop when shuffled | Standalone validation AP | Standalone test AP |
| --- | ---: | ---: | ---: |
| Inspection season | 0.076975 | 0.739221 | 0.825851 |
| Surface debris | 0.015868 | 0.836213 | 0.950936 |
| Material flexibility | 0.004030 | 0.813441 | 0.946610 |

Season caused the largest validation AP drop when shuffled. Surface debris and material flexibility scored higher when fitted and evaluated individually. The two numeric predictors were strongly correlated in cleaned training data (Pearson `r = 0.968`), so either may provide information that overlaps with the other. Feature importance describes the fitted model on this dataset. Explaining a specific alert requires looking at the model’s inputs and coefficients for that record.

### Inspector identifier sensitivity check

The poster’s sensitivity check can be reproduced by running the following cell after Notebook 02. It adds `inspector_id` as a one-hot encoded category and keeps the selected logistic settings and data split fixed. The check is exploratory. Validation AP and test AP with the identifier are **0.938151** and **0.986360**, respectively. The main comparison uses the ten original predictors.

```python
id_features = features + ["inspector_id"]
id_model = build_pipeline(clone(best_estimator), scale_numeric=best_scale)
prep = id_model.named_steps["preprocess"]
prep.set_params(transformers=[
    (name, transformer, columns + ["inspector_id"] if name == "categorical" else columns)
    for name, transformer, columns in prep.transformers
])

id_model.fit(train[id_features], train["failure"])
val_scores = id_model.predict_proba(validation[id_features])[:, 1]
print(f"Validation AP: {average_precision_score(y_validation, val_scores):.6f}")

id_model.fit(development[id_features], development["failure"])
test_scores_with_id = id_model.predict_proba(test[id_features])[:, 1]
print(f"Test AP: {average_precision_score(y_test, test_scores_with_id):.6f}")
```

### Scope and reproducibility

- The constant-score baseline AP is the test failure prevalence, 34/92. Validation F1 and the test confusion matrix use a fixed threshold of 0.50. Lowering the threshold is a possible inspection-policy adjustment. Its operating point would need to be chosen using development data.
- The evaluation uses one stratified split of 456 records, with 34 failures in test. Generalisation to new locations or future inspection periods remains untested.
- The notebook workflow was rerun with Python 3.12 and scikit-learn 1.8.0 in a separate environment. Main model selection and test metrics matched the saved notebook. Neural-network validation AP differed slightly. Use the pinned packages for the submission environment.
