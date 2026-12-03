# Kickstarter Campaign Success Prediction for State Street

Streamlit app: https://1c-kickstarter-recommendation-engine.streamlit.app/

Break Through Tech AI Studio, Fall 2026, State Street challenge. This project does not use State Street data. See [the challenge brief](Challenge-Project-Overview.md) and the existing [custom license](LICENSE).

Can a creator assess a Kickstarter plan before the first pledge arrives? For State Street’s Fall 2026 Break Through Tech AI Studio challenge, Team 1C built a Streamlit dashboard that estimates campaign success from five details a creator can enter when planning a launch. The project illustrates a financial decision under uncertainty: a missed warning can leave a creator confident in an unrealistic funding target. The project uses historical Kickstarter records. [Challenge brief](Challenge-Project-Overview.md)

## Team members

| Contributor | GitHub | Work to date |
|---|---|---|
| Anna Sehgal | [@annasehgal](https://github.com/annasehgal) | Data handling, cleaning, preprocessing, validation, U.S. scope workflow, and project documentation |
| Zasha Benites | [@zm-michelle](https://github.com/zm-michelle) | Feature engineering, EDA, visualization, modeling collaboration, online training and prediction workflow |
| Nitya Vobugari | [@nityavobugari18](https://github.com/nityavobugari18) | Initial Streamlit campaign advisor interface and saved U.S. model integration |

## Project highlights

- Compared four classifiers on the same 26,945 U.S. training campaigns and selected histogram-based gradient boosting for the dashboard.
- Reached **66.93% development accuracy** using goal, duration, category, subcategory and listed location. The model identified **55.72% of failed campaigns**, an important limit for a creator seeking an early warning.
- Delivered a dashboard that loads frozen models locally and offers experimental international and mixed-cohort estimates.

## Setup and installation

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

**Try a campaign.** Select U.S. prediction and enter Music / Rock, Austin, TX, a goal of 5000 and a duration of 30 days. The saved model returns **59.75%** and labels the plan **Successful** at its 0.5 threshold. This example checks that the dashboard loaded the expected model. Each mode requires its matching model and metadata in `models/`. [Deployment and troubleshooting](docs/streamlit_integration_handoff.md)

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

## Data exploration

The Kaggle Kickstarter scrape contains approximately **45,957 campaigns and 17 columns** from 2009–2012. Each row describes a project, including its goal, category, location, duration and observed status. We used successful and failed campaigns for binary classification and used listed state or DC as a proxy for U.S. location. The following charts come from the broader exploratory training cohort. [Dataset](https://www.kaggle.com/datasets/parienza/kickstarter) · [Exploration notebook](notebooks/01_explore_data.ipynb)

![Historical success rate by funding goal bracket](docs/eda-goal.png)

**Funding goals.** Success fell from 71.9% in the lowest goal bracket to 8.3% in the highest. The highest bracket contained only 206 campaigns, compared with 2,058 in the lowest. The brackets use recorded amounts, whose currency units remain unverified.

![Historical success rates by recorded category](docs/eda-category.png)

**Categories.** Dance campaigns succeeded in 75.9% of cases (478 campaigns), compared with 32.8% for Fashion (692 campaigns). Film & Video appears twice because the source contains both literal and HTML-escaped labels. Category comparisons depend on how those labels are grouped.

## Model development

Logistic Regression provided a linear baseline. Random Forest, Extra Trees and histogram-based gradient boosting (HGB) could capture interactions such as goal varying in importance by category. Each training fold learned its own goal references, numeric preprocessing and category encodings. The five-input policy excluded engagement counts accumulated during a campaign.

The team compared previously explored settings using three stratified outer folds and two inner folds. Inner ROC-AUC guided selection. The table pools predictions from the outer validation folds at a 0.5 decision threshold. Prior tuning informed the candidates, and 1,486 of the 11,475 reserved campaign IDs had historical development exposure. These figures describe **development validation**. Independent test performance remains unknown. [Final model selection and protocol](docs/final_model_selection.md)

## Results and key findings

| U.S. model | Accuracy | ROC-AUC | Success F1 | Failure recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 66.64% | 0.7196 | 0.7095 | 57.04% |
| Random Forest | 66.46% | 0.7197 | 0.6937 | **62.74%** |
| Extra Trees | 66.76% | 0.7186 | 0.7142 | 55.61% |
| **Selected HGB** | **66.93%** | **0.7239** | **0.7158** | 55.72% |

**What worked.** HGB led on accuracy and ranking, though its accuracy advantage over Logistic Regression was only 0.29 percentage points. Random Forest caught about seven more failures per 100 actual failures than HGB. That trade-off matters if the dashboard’s main purpose becomes flagging risky plans.

**Where the evidence is weaker.** The experimental international Logistic Regression achieved 60.41% accuracy on 1,427 training campaigns, below the 60.97% majority baseline. The mixed model achieved 62.23% on 29,288 training campaigns. Both used five-fold development validation and excluded monetary inputs because currencies were uncertain. Mixed includes U.S., international and unresolved locations. [Experimental model results](docs/historical_scope_models.md)

## Code highlights

| File or directory | Role |
|---|---|
| [app.py](app.py) | Collects a campaign plan and displays the selected model’s estimate. |
| [utils/us_prediction.py](utils/us_prediction.py) | Checks the saved U.S. model and metadata and serves predictions. |
| [utils/preprocessing.py](utils/preprocessing.py) | Implements the transformations shared by training and prediction. |
| [utils/us_modeling.py](utils/us_modeling.py) | Reconstructs training membership from saved campaign IDs. |
| [notebooks](notebooks/) | Contains data exploration, preparation, model comparisons and evaluation. |
| [tests](tests/) | Checks preprocessing, prediction and dashboard integration. |

## Next steps

- Evaluate the frozen model on newer, timestamped launch records with verified currency and duration. Check calibration before interpreting a displayed percentage as an individual campaign’s odds.
- Measure missed failures across categories and locations, especially groups with few training examples.
- Test historical peer comparisons and goal or duration scenarios with creators. The dashboard estimates historical associations. Whether acting on a suggestion improves funding outcomes remains an open question.

## License and contributions

The team’s custom license permits personal educational reference, portfolio review and attributed discussion. Modification and redistribution require prior written permission. Third-party data and software retain their own terms. [Project license](LICENSE) · [Contribution guide](CONTRIBUTING.md)

## Acknowledgements

Thank you to Challenge Advisor Parth Rana, AI Studio Coach Darshan Ugale, Break Through Tech AI Studio and State Street’s challenge sponsors for supporting Team 1C.
