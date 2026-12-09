# DSC8203 Data Science Lifecycle: Drug Safety Report Triage

**Course:** DSC8203 Data Science Lifecycle, MSc Data Science, Uganda Christian University (Advent 2026)
**Group:** B40341 and B35396
**Sector / stakeholder:** Health / hospital pharmacovigilance officer
**Problem:** Which drug adverse-event reports are likely to be *serious*, so that they can be reviewed first (SDG 3, Uganda NDP IV health pillar)?

## Data sources and collection
| Data | Source | Collected | Rows | File |
|---|---|---|---|---|
| Adverse-event reports (structured) | openFDA Drug Adverse Event API (public) | 2026-12-09 | 7,769 | `B40341_B35396_raw.csv` |
| Abstracts (text) | PubMed E-utilities (NCBI, public) | 2026-12-09 | 439 | `B40341_B35396_text.csv` |

Link between datasets: drug name (12 drugs). Reports received 2018 to 2024.
Privacy: only a hashed report ID is kept; no names, contact details or free text from reports. Both sources are public and used within their terms of service for academic work.
No credentials or API keys are used. Raw, clean and text files contain no personal data.

## Software environment
- Python 3.14.7 (macOS). Install packages: `pip install -r requirements.txt`
- Random seed: **42** everywhere (`SEED = 42`); train/test split: `GroupShuffleSplit(test_size=0.25, random_state=42)` by drug.

## How to reproduce (run in this order)
1. `python3 01_collect_data.py` collects the raw and text data (needs internet; a few minutes).
2. `PartA_Milestone1.ipynb` problem framing, cleaning, EDA, hypothesis tests; saves `B40341_B35396_clean.csv`.
3. `PartB_Milestones2_3.ipynb` statistical model, ML models, comparison; saves `B40341_B35396_Stat_model.pkl`, `B40341_B35396_ML_model.pkl`, `B40341_B35396_recommended_model.pkl`.
4. `PartC_Milestone4.ipynb` text preprocessing, clustering, linking, recommendations.
5. `streamlit run streamlit_app.py` launches the prototype (needs the recommended model and clean file in the same folder).

## Repository contents
- `01_collect_data.py`: data collection script
- `PartA_Milestone1.ipynb`, `PartB_Milestones2_3.ipynb`, `PartC_Milestone4.ipynb`: executed notebooks (cleaning, training and evaluation code are inside the notebooks)
- `streamlit_app.py`: decision-support prototype
- `requirements.txt`: environment
- Model files (`*.pkl`) and data files (`*_raw.csv`, `*_clean.csv`, `*_text.csv`)

## Limitations
Voluntary reports (under-reporting, no denominator), US data used for a Ugandan stakeholder (needs local validation), only 12 drugs, and the model supports human review; it does not replace it.
