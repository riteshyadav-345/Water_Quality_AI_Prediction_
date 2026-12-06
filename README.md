# AquaCheck — Water Quality and Sanitation Toolkit

A Streamlit educational app for exploring drinking-water measurements, a screening model, household water use, rainwater harvesting, purifier options, and sanitation practices.

![Borewell demo showing four out-of-range readings](docs/borewell.png)

## Run locally

Use Python 3.10 or newer. From this folder, create and activate a virtual environment, then install dependencies and start Streamlit:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints the local URL (usually <http://localhost:8501>).
Use the **Appearance** control at the top of the sidebar to switch between Light and Dark mode.

## Optional real dataset

In the sidebar, choose **Upload Kaggle CSV** and upload the Kaggle Water Potability dataset (`water_potability.csv`). The expected fields are `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Turbidity`, and `Potability` (labels `0` or `1`). Missing measurements are filled with medians learned from the training split and reused for evaluation and prediction. Invalid rows and unsupported label values are skipped; upload errors are shown in the app.

## How the estimates work

- The default Logistic Regression model is trained on generated examples whose labels are based on the app's configured parameter ranges. This demonstrates a workflow; it is not a validated drinking-water classifier.
- The uploaded-data option trains a Random Forest and reports a holdout accuracy. Dataset quality, class balance, and sampling affect that score.
- The Water Quality Index is a simple weighted deviation score defined in the app, not an official regulatory index.

These results cannot detect pathogens or contaminants that are not measured by the listed inputs. Do not use the app to certify water as safe. For drinking decisions, use a certified laboratory and local public-health guidance.

## Project files

- `app.py` — Streamlit application, data preparation, and models.
- `requirements.txt` — Python dependencies.
- `.gitignore` — local environments, caches, and generated files excluded from version control.

## Walk through a Borewell sample

Open **Water Check**, choose **Borewell** under **Quick sample**, and keep **Generated examples** as the training source. These eight preset readings are illustrative. They have no collection date or field location.

| Measurement | Demo reading | Configured range |
| --- | ---: | ---: |
| pH | 7.9 | 6.5–8.5 |
| TDS | 780 mg/L | Up to 500 mg/L |
| Hardness | 420 mg/L | Up to 300 mg/L |
| Chloramines | 3 mg/L | Up to 4 mg/L |
| Sulfate | 320 mg/L | Up to 250 mg/L |
| Conductivity | 1,100 µS/cm | Up to 800 µS/cm |
| Organic carbon | 3 mg/L | Up to 4 mg/L |
| Turbidity | 2 NTU | Up to 5 NTU |

Four readings exceed their configured ranges. The resulting AquaCheck index is **62/100**, a weighted summary of deviations. Download the report to see the readings, sample origin, active model, and model score together. Editing a preset reading switches the sample to **Custom**.

**About AI** shows the holdout size, the accuracy of always predicting the training set’s majority class, and how many labeled non-potable samples the classifier predicted potable. **Water Resources** groups the household calculators, purifier guide, and hygiene checklist.
