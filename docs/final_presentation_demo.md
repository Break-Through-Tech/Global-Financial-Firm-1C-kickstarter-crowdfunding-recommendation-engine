# Team 1C presentation demo

## Two-minute walkthrough

1. From this branch, run `.venv-dashboard/bin/python -m streamlit run app.py` and open the local URL. Use this copy for the presentation until the hosted revision is verified.
2. Select **U.S. prediction**. Enter **Indie Album**, **Music**, **Rock**, **Austin, TX**, goal **5000**, duration **30**, rewards **$10,$25,$100,$500** and launch date **March 1, 2026**. The model uses the month. Leave optional Gemini commentary off.
3. Expand **Compare a hypothetical plan**. Enter **6000** and **30**. Click **Analyze campaign**. The original plan scores **42.82%**, classified **Failed** at 50%. “Failed” is the predicted class for this proposed plan.
4. Point to the reward-tier count. Four tiers had the largest absolute grouped SHAP contribution for this example, about **-0.845 log-odds**. That describes how the fitted model arrived at its score.
5. Show the **1,108** Music / Rock campaigns in the historical U.S. training group. Their median recorded goal was **2,500**, and median duration was **33.0 days**. At 6,000 the model scores the proposed plan **39.17%**, a **3.65 percentage-point decrease**. Ask whether the original budget covers fulfillment before discussing changes.
6. If time permits, switch to **International (experimental)**, use Music / Rock, Toronto, Canada and 30 days, then submit. The estimate is **80.37%**. Explain the international model's weak development result and why the form omits money.

If venue internet fails, use the same local command with the prepared environment. If projection or startup fails, the table in the [validation report](final_application_validation.md) preserves the measured outputs.

## Offline presentation figures

Show the [goal comparison](readme-figures/demo-goal-comparison.png) when introducing the budget decision. Then show the [SHAP drivers](readme-figures/demo-shap-drivers.png) to explain why the model scored the original campaign as it did. Both images use the saved U.S. model and the campaign entered above.

## Talking points and judge questions

| Question | What we can say |
|---|---|
| Who benefits? | A creator can examine a proposed budget and timeline before asking for pledges. The dashboard pairs a historical estimate with comparable plans and a concrete alternative. |
| Where did the records come from? | The historical scrape has about 45,957 campaigns from 2009 to 2012. We kept settled outcomes, removed duplicate project IDs in the online pipeline and used listed location as a geographic proxy. |
| Why exclude updates and engagement? | Those counts accumulate after launch. They could improve retrospective accuracy by giving the model information a creator lacks when drafting a plan. |
| How did we address leakage? | Anna’s conservative workflow freezes project-ID membership, fits transformations inside development folds and excludes outcome-derived fields. The online pipeline has a separate training workflow. Its historical reward snapshots have uncertain launch-time availability. |
| Why choose HGB? | On the conservative U.S. comparison, HGB led at 66.93% development accuracy and 0.7239 ROC-AUC. Random Forest detected more failures. HGB caught 55.72% of failures overall and only 22.60% in Music. |
| Why is CatBoost on screen? | Zasha built an online pipeline that accepts planned titles and reward tiers. Nitya’s interface serves that saved pipeline. The 71.01% historical CatBoost test result used another population and split, so we do not attach it to the displayed score. |
| What does SHAP explain? | We transform this submission with the saved pipeline and ask its CatBoost estimator for contributions. Their sum plus the baseline reproduces the model’s log-odds. Related one-hot terms are grouped for readability. |
| Are the suggestions causal? | We substitute a proposed goal and duration and score again. A lower target changes what success means and may leave production underfunded. |
| How did we evaluate the advisor? | Automated checks compare UI probabilities to saved-model inference, reconstruct SHAP scores, verify training-group medians and exercise invalid plans. We have not measured whether following advice improves funding outcomes. |
| Why do international and mixed results differ? | They have different populations, region support and class balances. Both omit money because currency units are unresolved. International development accuracy was 60.41%, below its 60.97% majority baseline. Mixed reached 62.23% in its own cohort. |
| What would improve confidence? | Collect timestamped launch plans with verified currencies, evaluate by launch date, check probability calibration and measure whether creators can use the comparisons to make better budget decisions. |
