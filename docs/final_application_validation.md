# Final application validation

Verified locally on December 3, 2026, using Python 3.12 and the dashboard requirements. The integration branch starts at main commit `91e9e93`. Models, official splits and historical notebooks retain their original contents.

## Serving contracts

| Dashboard mode | Repository artifact | Inputs and behavior |
|---|---|---|
| U.S. prediction | `models/trained_models/online_us_catboostclassifier.pkl` | Saved feature builder, numeric imputation/scaling, one-hot encoder and CatBoost. Accepts name, listed state or city/state, category, subcategory, positive goal and duration, proposed reward amounts and launch date. Launch month enters the model. The state validates eligibility, while the estimator uses location presence. |
| International | `models/international_historical_v1.joblib` | Logistic regression on duration, category, subcategory and listed country/region. Requires an explicit supported non-U.S. location. |
| Mixed | `models/mixed_historical_v1.joblib` | Separate logistic regression with the same four inputs. Accepts recognized U.S. and named international locations. |

Each mode uses the probability of class 1 and classifies scores at or above 0.50 as Successful. Models are cached by Streamlit. U.S. pickle bytes are SHA-256 checked before loading. The experimental loaders check their digest, adjacent metadata, runtime versions, input order and class labels. The frozen conservative HGB and historical combined-cohort CatBoost results are separate research evidence. The dashboard previously described a held-out score without establishing a link to the exact U.S. pickle. That claim has been removed.

## Reproducible checks

Use the demo's Indie Album inputs, March 1 launch, Music / Rock and 30 days. The following are observed outputs from the saved artifacts.

| Mode and change | Estimated success | Class |
|---|---:|---|
| U.S., goal 5,000 | 42.82% | Failed |
| U.S., goal 6,000 | 39.17% | Failed |
| U.S., goal 4,000 | 51.96% | Successful |
| U.S., goal 100 | 75.97% | Successful |
| U.S., goal 100,000 | 1.85% | Failed |
| International, Toronto, Canada | 80.37% | Successful |
| Mixed, CA | 71.64% | Successful |

The 5,000 and 6,000 scores appeared in the same AppTest submission as original and hypothetical plans. Four reward tiers contributed about -0.845 log-odds for the original. The explanation tests sum all grouped SHAP contributions plus CatBoost’s baseline and compare the result to the prediction log-odds. SHAP uses the exact transformed row and estimator from the scoring pipeline. The experimental views show scope limitations and validation metrics without SHAP.

U.S. scenarios substitute goal and duration and hold the other fields fixed. The comparison permits 1 to 60 days and goals from half to twice the original budget. These are interface limits for exploring nearby plans, not empirically estimated support intervals. An out-of-range goal suppresses the hypothetical result while retaining the base assessment. A notice marks original scores within five percentage points of the threshold. All probabilities are uncalibrated.

Historical context uses counts and medians from the 26,945 official conservative U.S. training IDs. This is a separate reference population from the online model training workflow. The offline builder emits only category/subcategory groups with at least 30 campaigns. Sparse or unmatched subcategories fall back to their category. Unknown categories get an unavailable message. Music / Rock had 1,108 campaigns, median goal 2,500 and median duration 32.98 days. The integration test recomputes every published count and median. The app reads only the aggregate CSV. Individual campaign retrieval remains research-only.

## Executed engineering checks

- Full suite: **117 passed, 0 failed, 0 skipped** with official training inputs available locally. Run `python -m unittest discover -s tests -v` in the dashboard environment. Some tests use small synthetic fixtures. The reserved evaluation was never executed.
- Streamlit AppTest submitted real plans in every mode, including an unseen subcategory, invalid U.S. locations, missing fields, malformed rewards and an unsupported alternative budget. It checked rendered probabilities, outcome labels, cache reuse, driver values, scope warnings and isolated optional Gemini behavior using stubs.
- Critical flake8 checks and Git whitespace checks passed. The pinned dashboard environment passed `python -m pip check`.
- The local headless server returned HTTP 200 and body `ok` from `/_stcore/health`. One local AppTest process peaked at approximately 311 MiB across five U.S. submissions. Hosted memory and concurrent load have not been measured.

## Fixes and deployment status

The prior loader attempted to retrain and save a model when deserialization failed. The request path now fails closed and displays an error. U.S. inputs now use the existing location and numeric validator. Malformed reward strings receive an actionable error. Added deterministic planning, corrected reward ratio descriptions, removed an inaccurate unseen-category explanation and replaced the obsolete HGB demo score. Optional Gemini commentary now requires explicit opt-in and is limited to U.S. mode.

The repository includes all three prediction artifacts, matching experimental metadata, the new aggregate and root package pins. The host needs Python 3.12 and entrypoint `app.py`. Dark-theme settings live in `.streamlit/config.toml`. Core functionality needs no API key, data download or Drive credentials. Artifact distribution remains through the existing repository. No new model binaries, campaign records, keys or identifiers are included. Independent verification of historical data redistribution rights is outside the evidence in this checkout.

An anonymous HTTP request to the public URL encountered repeated Streamlit login redirects. Hosted startup, visibility, configured branch and live revision could not be confirmed. The repository CI runs checks rather than deploying. A merge could trigger a hosting update if Community Cloud tracks main. No merge or deployment was performed. Use the verified local branch for the presentation. Tests establish software behavior, not whether adopting a suggested plan improves real fundraising.
