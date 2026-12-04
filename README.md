# Kickstarter Campaign Recommendation Engine for State Street

Team 1C · Break Through Tech AI Studio · Fall 2026

Compare a proposed Kickstarter budget and timeline before launch. The U.S. advisor scores the original plan and a hypothetical alternative, explains which inputs shaped the estimate, and shows median goals and durations for comparable historical campaigns.

[Open the dashboard](https://1c-kickstarter-recommendation-engine.streamlit.app/) · [Follow the two-minute demo](docs/final_presentation_demo.md) · [Read the validation results](docs/final_application_validation.md)

### 👥 Team Members

| Contributor | GitHub | Work to date |
|---|---|---|
| Anna Sehgal | [@annasehgal](https://github.com/annasehgal) | Data handling, cleaning, preprocessing, validation, U.S. scope workflow, and project documentation |
| Zasha Benites | [@zm-michelle](https://github.com/zm-michelle) | Feature engineering, EDA, visualization, CatBoost tuning (71.01% historical test accuracy), online training and prediction workflow |
| Nitya Vobugari | [@nityavobugari18](https://github.com/nityavobugari18) | Initial Streamlit campaign advisor interface and saved U.S. model integration |

## 🎯 Project Highlights

- Zasha Benites’s CatBoost model reached **71.01% accuracy** on 12,590 test campaigns in the historical combined dataset. It identified 80% of funded campaigns and 60% of failures. [Evaluation notebook](notebooks/06_evaluation_and_tuning.ipynb)
- Compared four classifiers on the same 26,945 U.S. training campaigns and selected histogram-based gradient boosting for the conservative five-input workflow.
- Reached **66.93% development accuracy** using goal, duration, category, subcategory and listed location. The model identified **55.72% of failed campaigns**, an important limit for a creator seeking an early warning.
- Delivered a dashboard that loads frozen models locally and offers experimental international and mixed-cohort estimates.

## 👩🏽‍💻 Setup and Installation

From an authorized checkout, use Python 3.12 (the model was saved with 3.12.3).

```bash
git clone https://github.com/Break-Through-Tech/Global-Financial-Firm-1C-kickstarter-crowdfunding-recommendation-engine.git
cd Global-Financial-Firm-1C-kickstarter-crowdfunding-recommendation-engine
python3.12 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The runtime pins match the frozen model: scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5 and joblib 1.6.0, with Streamlit 1.67.0. Research notebooks use `requirements-reviewed.txt`; optional algorithm comparisons use `requirements-model-comparison.txt` when available in your checkout. The public app needs no Drive access, API keys, datasets or LLM. All model fitting happens offline.

In Windows PowerShell, create the environment with `py -3.12 -m venv .venv-dashboard` and activate it with `.\.venv-dashboard\Scripts\Activate.ps1`. Run the install and Streamlit commands above.

### Try a campaign

Select **U.S. prediction**. Enter **Indie Album**, **Music / Rock**, **Austin, TX**, a **$5,000** goal, **30 days**, rewards of `$10,$25,$100,$500`, and launch date **March 1, 2026**. Under **Compare a hypothetical plan**, enter **$6,000** and **30 days**, then select **Analyze campaign**.

| Plan | Estimated success | Predicted outcome at 50% |
|---|---:|---|
| Original, $5,000 over 30 days | 42.82% | Failed |
| Alternative, $6,000 over 30 days | 39.17% | Failed |

The higher target scores 3.65 percentage points lower. In the historical U.S. training group, 1,108 Music / Rock campaigns had a median recorded goal of 2,500 and a median duration of 33 days. The creator can weigh those figures against the cost of recording and fulfilling rewards. The scenario measures how the model responds to a different goal. It cannot establish what changing the goal would cause.

![The original campaign scores 42.82%. At a $6,000 goal the same plan scores 39.17%.](docs/readme-figures/demo-goal-comparison.png)

![Five largest SHAP contributions to the original $5,000 campaign estimate](docs/readme-figures/demo-shap-drivers.png)

### Dashboard modes

| Mode | Saved model | What the creator sees |
|---|---|---|
| U.S. prediction | Zasha’s online CatBoost pipeline | Estimated outcome, grouped SHAP contributions, budget and duration scenarios, and historical benchmarks where enough campaigns are available |
| International (experimental) | International logistic regression | Historical estimate for a named non-U.S. location using duration, category, subcategory and region |
| Mixed (experimental) | Mixed-cohort logistic regression | Historical estimate for a supported U.S. or international location using the same four inputs |

Both experimental modes omit monetary inputs because source currencies are uncertain. Anna’s conservative five-input HGB and Zasha’s historical combined-cohort CatBoost experiment have separate evaluation results below.

### Validation and deployment

The final local suite passed **117 tests** with zero failures or skips. Dashboard predictions matched direct inference in all three modes. Tests also reproduced the grouped SHAP score and the published historical medians. Both GitHub CI checks passed before the application changes merged into `main`. [Engineering validation](docs/final_application_validation.md) · [Integration PR](https://github.com/Break-Through-Tech/Global-Financial-Firm-1C-kickstarter-crowdfunding-recommendation-engine/pull/72)

For Streamlit Community Cloud, use branch `main`, Python 3.12 and root entrypoint `app.py`. Keep the tracked models, metadata and benchmark CSV in their repository paths. Optional Gemini commentary requires a server-side `API_KEY` and explicit selection in the form. The public check could not confirm anonymous access to the merged revision. The local setup above is the verified presentation fallback.

### Reproduce the U.S. development results

1. Use a separate checkout for research. The validation runner saves notebook outputs and can overwrite local model artifacts.
2. Restore the team's cleaned CSV and original training-ID file under `data/Processed-Data/us_only/`. The validation runner expects `DSI_kickstarterscrape_dataset_cleaned.csv` and `train_project_ids.csv` there. If starting with the Kaggle CSV, follow the data preparation guide and retain the team's saved split. [Data access](data/README.md) · [U.S. data preparation](docs/us_only_workflow.md)
3. From the repository root, create a Python 3.12 research environment and run the two training-only notebooks in order.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reviewed.txt
python scripts_execute_us_validation.py 06_us_accuracy_experiments.ipynb
python scripts_execute_us_validation.py 06_us_validation.ipynb
```

For interactive exploration, run `python -m jupyter lab` and open the EDA notebook. [Research environment](docs/environment_reproducibility.md)

## 🏗️ Project Overview

Can a creator assess a Kickstarter plan before the first pledge arrives? For State Street’s Fall 2026 Break Through Tech AI Studio challenge, Team 1C built a dashboard that estimates whether a campaign will reach its funding goal. A creator enters a funding goal, duration, category, subcategory and location. The primary U.S. model returns a score and classifies the plan at a 0.50 threshold. [Challenge brief](Challenge-Project-Overview.md) · [Dashboard contracts](docs/final_application_validation.md)

The decision has two costs. A missed warning can leave a creator confident in a plan that falls short. A false alarm can prompt them to reconsider a viable campaign. That trade-off is why the team reports how often the model catches failures alongside overall accuracy. State Street supplied the challenge context. The analysis uses historical Kickstarter campaign data.

## 📊 Data Exploration

The Kaggle Kickstarter scrape contains approximately **45,957 campaigns and 17 columns** from 2009–2012. Each row describes a project, including its goal, category, location, duration and observed status. We used successful and failed campaigns for binary classification and used listed state or DC as a proxy for U.S. location. The following charts come from the broader exploratory training cohort. [Dataset](https://www.kaggle.com/datasets/parienza/kickstarter) · [Exploration notebook](notebooks/01_explore_data.ipynb)

**From raw CSV to U.S. modeling cohort.** The listed location had to end in a recognized state code or DC. Missing and ambiguous locations drop out of this cohort, and the scrape cannot verify a creator’s registration country. The resulting U.S. split contains 38,420 campaigns. The team used 26,945 (70.1%) for development and reserved 11,475 (29.9%). Saved project IDs preserve membership across experiments. [U.S. cohort workflow](docs/us_only_workflow.md) · [Data dictionary](data/data_dictionary.md)

![Historical success rate by funding goal bracket](docs/eda-goal.png)

**Funding goals.** Success fell from 71.9% in the lowest goal bracket to 8.3% in the highest. The highest bracket contained only 206 campaigns, compared with 2,058 in the lowest. The brackets use recorded amounts, whose currency units remain unverified.

![Historical success rates by recorded category](docs/eda-category.png)

**Categories.** Dance campaigns succeeded in 75.9% of cases (478 campaigns), compared with 32.8% for Fashion (692 campaigns). Film & Video appears twice because the source contains both literal and HTML-escaped labels. Category comparisons depend on how those labels are grouped.

### Which campaigns shape these averages?

Film & Video and Music together account for 53.0% of the exploratory training cohort. The six smallest categories together account for 12.3%. An overall success rate therefore reflects the experiences of film and music creators more heavily than those of creators in smaller categories.

![Campaign counts by category and the 15 most common subcategories](docs/readme-figures/category-mix.png)

The category-by-goal chart lets a creator compare funding targets within one category. Each printed rate represents at least 30 campaigns. The goal-by-duration chart gives a second way to read the same cohort, comparing campaign lengths within a funding bracket. Both describe historical outcomes. Neither estimates what would happen if an individual creator changed their plan.

![Historical success rates within category and funding-goal brackets](docs/readme-figures/category-goal.png)

![Historical success rates across combinations of funding goal and duration](docs/readme-figures/goal-duration.png)

Among state labels with at least 200 campaigns, 35.9% of Florida’s 956 campaigns succeeded, compared with 65.0% of New York’s 4,669. These are unadjusted rates. The chart groups campaigns by the state suffix in their listed location, and each state can have a different mix of goals and categories. [Exploratory analysis and group counts](notebooks/01_explore_data.ipynb)

![Historical success rates for state labels with at least 200 campaigns](docs/readme-figures/state.png)

## 🧠 Model Development

Logistic Regression provided a linear baseline. Random Forest, Extra Trees and histogram-based gradient boosting (HGB) could capture interactions such as goal varying in importance by category. Each training fold learned its own goal references, numeric preprocessing and category encodings. The five-input policy excluded engagement counts accumulated during a campaign.

The team compared previously explored settings using three stratified outer folds and two inner folds. Inner ROC-AUC guided selection. The table pools predictions from the outer validation folds at a 0.5 decision threshold. Prior tuning informed the candidates, and 1,486 of the 11,475 reserved campaign IDs had historical development exposure. These figures describe **development validation**. Independent test performance remains unknown. [Final model selection and protocol](docs/final_model_selection.md)

For the selected U.S. pipeline, missing numeric values took the training-fold median before scaling. Category, subcategory and state used five-fold cross-fitted target encoding with smoothing of 50. This lets a category contribute information about past funding outcomes while keeping a row’s own outcome out of its encoding. The selected HGB used a learning rate of 0.0432, at most 219 boosting iterations, at most 14 leaves per tree and at least 43 samples per leaf. [Saved model settings](models/us_primary_model_v1.metadata.json)

Of the U.S. development campaigns, 14,716 succeeded and 12,229 failed. Always predicting success would therefore achieve **54.62% accuracy** and catch zero failures. The conservative HGB comparison uses that population throughout. [Validation report](docs/final_model_selection.md)

## 📈 Results & Key Findings

### Zasha’s historical combined-cohort experiment

Zasha compared boosted tree models on a fresh split of the historical raw data. CatBoost led the tuning comparison with a cross-validation ROC-AUC of 0.7724, followed by XGBoost (0.7716) and LightGBM (0.7705). The left panel shows how much scores varied across tuning trials. The right panel shows the training time associated with those scores. [Tuning notebook](notebooks/06_evaluation_and_tuning.ipynb)

![Cross-validation scores across tuning trials and mean fit time versus score](docs/readme-figures/tuning.png)

| CatBoost on the historical test split | Result |
|---|---:|
| Test campaigns | 12,590 |
| Accuracy at threshold 0.50 | **71.01%** |
| Accuracy from always predicting funded | 54.73% |
| ROC-AUC | 0.7722 |
| Funded-class F1 | 0.7513 |
| Brier score | 0.1908 |

CatBoost improved accuracy by **16.28 percentage points** over always predicting the majority class. The confusion matrix shows the remaining asymmetry. It recognized about four in five funded campaigns, but only three in five failed campaigns. The ROC curves show how the models ranked campaigns across decision thresholds.

![Historical CatBoost test confusion matrix and competing models’ ROC curves](docs/readme-figures/catboost-evaluation.png)

Choosing a threshold of 0.54 from cross-validation predictions yielded 70.68% test accuracy. The headline 71.01% uses the default threshold of 0.50. This experiment used a different cohort, features and split from the conservative U.S. evaluation below, so the gap between headline scores cannot establish which algorithm performs better. [Historical experiment and U.S. protocol](docs/06_training_comparison.md)

![Classification metrics across candidate thresholds for the historical model](docs/readme-figures/threshold.png)

### Conservative U.S. HGB research model

| U.S. model | Accuracy | ROC-AUC | Success F1 | Failure recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 66.64% | 0.7196 | 0.7095 | 57.04% |
| Random Forest | 66.46% | 0.7197 | 0.6937 | **62.74%** |
| Extra Trees | 66.76% | 0.7186 | 0.7142 | 55.61% |
| **Selected HGB** | **66.93%** | **0.7239** | **0.7158** | 55.72% |

**What worked.** HGB led on accuracy and ranking, though its accuracy advantage over Logistic Regression was only 0.29 percentage points. Random Forest caught about seven more failures per 100 actual failures than HGB. That trade-off matters if the dashboard’s main purpose becomes flagging risky plans.

The U.S. model correctly flagged 6,814 of the 12,229 campaigns that failed. It labeled the remaining 5,415 as successful. These counts describe errors in conservative HGB development validation. [U.S. validation notebook](notebooks/06_us_validation.ipynb)

![Selected U.S. HGB confusion matrix on pooled outer validation folds](docs/readme-figures/us-errors.png)

### Which creators are most likely to miss a warning?

The U.S. model caught **22.60%** of actual failures in Music and **81.41%** in Publishing. It caught **11.57%** of failures among campaigns with recorded goals up to 1,000, versus **90.43%** for goals above 10,000 through 50,000. A Music creator or a creator with a small goal could therefore receive a reassuring prediction even when the campaign would ultimately fail. The analysis included groups with at least 100 campaigns and at least 20 examples of each outcome. These descriptive gaps warrant follow-up because campaign mix and underlying success rates differ across groups. Demographic fairness remains unverified. [Subgroup error analysis](docs/final_model_selection.md)

### Which inputs shaped the predictions?

In a separate baseline HGB analysis, shuffling funding goal across validation campaigns reduced ROC-AUC by 0.0902 on average. Shuffling subcategory reduced it by 0.0619, followed by location (0.0254) and duration (0.0251). Goal carried the most ranking information in that experiment. The size of the drop measures model reliance and cannot predict the benefit of lowering an individual creator’s goal. [Interpretability notebook](notebooks/07_interpretability.ipynb)

### How much do additional inputs help?

Holding the U.S. cohort and HGB model fixed, encoding city frequency raised development accuracy from 66.93% to 67.70%. Adding reward count to the baseline reached 70.15%. The historical scrape leaves open whether the recorded rewards match the tiers offered at launch, so reward-based estimates remain exploratory. [Feature experiment report](docs/launch_feature_experiment_report.md)

![Paired outer-fold accuracy comparisons for candidate launch features](docs/launch_feature_results/paired_accuracy.png)

Across four boosted-tree algorithms, the exploratory reward-ladder feature set produced accuracies between 71.00% and 71.17% at the 0.5 threshold. On the conservative inputs, the same four algorithms ranged from 66.93% to 67.13%. In these folds, changing the available campaign details mattered more for accuracy than switching boosting libraries. [Algorithm results by feature set](docs/additional_model_results/summary.csv)

![Paired accuracy comparison across boosting algorithms and feature sets](docs/additional_model_results/paired_accuracy.png)

**Where the evidence is weaker.** The experimental international Logistic Regression achieved 60.41% accuracy on 1,427 training campaigns, below the 60.97% majority baseline. The mixed model achieved 62.23% on 29,288 training campaigns. Both used five-fold development validation and excluded monetary inputs because currencies were uncertain. Mixed includes U.S., international and unresolved locations. [Experimental model results](docs/historical_scope_models.md)

### Code guide

| File or directory | Role |
|---|---|
| [app.py](app.py) | Collects a campaign plan and displays the selected model’s estimate. |
| [utils/us_prediction.py](utils/us_prediction.py) | Validates U.S. planning inputs and loads the conservative research HGB. |
| [utils/preprocessing.py](utils/preprocessing.py) | Implements the transformations shared by training and prediction. |
| [utils/us_modeling.py](utils/us_modeling.py) | Reconstructs training membership from saved campaign IDs. |
| [notebooks](notebooks/) | Contains data exploration, preparation, model comparisons and evaluation. |
| [tests](tests/) | Checks preprocessing, prediction and dashboard integration. |

## 🚀 Next Steps

- Evaluate the frozen model on newer, timestamped launch records with verified currency and duration. Check calibration before interpreting a displayed percentage as an individual campaign’s odds.
- Measure missed failures across categories and locations, especially groups with few training examples.
- Test historical peer comparisons and goal or duration scenarios with creators. The dashboard estimates historical associations. Whether acting on a suggestion improves funding outcomes remains an open question.

## 📝 License

The team’s custom license permits personal educational reference, portfolio review and attributed discussion. Modification and redistribution require prior written permission. Third-party data and software retain their own terms. [Project license](LICENSE) · [Contribution guide](CONTRIBUTING.md)

## 📄 References

- The original campaign records and field definitions underpin the cohort and feature choices. [Kickstarter dataset](https://www.kaggle.com/datasets/parienza/kickstarter) · [Team data dictionary](data/data_dictionary.md)
- The challenge brief sets out the prediction and recommendation objectives. [AI Studio challenge brief](Challenge-Project-Overview.md)
- The historical experiment records the CatBoost tuning trials, test metrics and threshold comparison. [Zasha’s evaluation notebook](notebooks/06_evaluation_and_tuning.ipynb)
- The conservative HGB report documents feature eligibility, candidate selection, subgroup errors and the limits of reserved-set evaluation. [U.S. model selection report](docs/final_model_selection.md)

## 🙏 Acknowledgements

Thank you to Challenge Advisor Parth Rana, AI Studio Coach Darshan Ugale, Break Through Tech AI Studio and State Street’s challenge sponsors for supporting Team 1C.
