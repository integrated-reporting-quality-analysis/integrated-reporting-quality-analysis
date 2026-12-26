# Predicting the Quality of Integrated Reports Using Text Analysis and Machine Learning

**BUSI-1783 Business Analytics Project**

## Project overview

This project examines whether text analysis and machine learning can classify the quality of integrated reports published by JSE-listed companies from 2021 to 2024.

## Data sources

The analysis covers 204 integrated reports obtained from company websites. Reporting-quality categories were based on EY's Excellence in Integrated Reporting assessments (2022–2025). Reports rated Excellent or Good were classified as higher-ranked (117 reports), and the remaining categories as lower-ranked (87 reports). These categories measure reporting quality rather than ESG performance. Source links are provided in `references.txt`.

## Repository contents

- `Public_Analysis_Summary.ipynb` – executed notebook summarising the analysis and checking selected performance measures.
- `data/` – data dictionary describing the research variables.
- `results/` – summary tables, model evaluation results and figures.
- Python files – text extraction, data preparation, modelling and analysis.
- `references.txt` – data sources and supporting references.

## Running the notebook

Use Python 3.12, Jupyter, pandas and NumPy. Open the notebook from the repository folder and run all cells. It uses the summary results already provided and does not retrain the models.

## Data access and limitations

The full dataset and analysis notebook are held separately for authorised academic assessment because public redistribution rights for the EY-derived labels have not been confirmed. The public repository contains code and aggregate results only, so the full models cannot be reproduced from this repository alone. Separate submission of the full materials is subject to supervisor approval.

The sample does not represent all JSE-listed companies. The models classify existing reports rather than forecast future reporting quality.
