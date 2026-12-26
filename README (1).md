# Predicting the Quality of Integrated Reports Using Text Analysis and Machine Learning

BUSI-1783 Business Analytics Project

## Project overview and data sources

This project examines the quality of 204 integrated reports from JSE-listed companies for 2021–2024, using EY's 2022–2025 integrated reporting assessments. Excellent and Good are higher-ranked (117 reports); other categories are lower-ranked (87 reports). These are reporting-quality ranks, not ESG performance scores. Sources are documented in references.txt.

## Repository contents

- Public_Analysis_Summary.ipynb: executed summary and checks of selected primary and follow-up aggregate results.
- data/: data dictionary only.
- results/: aggregate evaluation, descriptive analysis, figures and robustness checks.
- Python files: extraction, modelling, diagnostic and robustness code.
- references.txt and requirements.txt: sources and dependencies.

The original TF-IDF test performance was 0.617 macro-F1 and 0.741 ROC-AUC. The exploratory follow-up used repeated nested grouped validation of the 23 numerical text features and sector variables. Mean macro-F1 was 0.638 for sector-only, 0.699 for numerical text-only and 0.693 for the combined model. The difference over sector alone was uncertain. The follow-up reused the same sample and was not a fresh independent test.

## Running the notebook

Use Python 3.12, Jupyter, pandas and NumPy. Open the public notebook from the repository's root and run all cells. It reads aggregate files, not individual reports, and cannot retrain the models or independently recompute all intervals. The script robustness_analysis.py requires the separate authorised dataset.

