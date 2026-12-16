# NLP
Natural Language Processing

# Project Structure

## Data
Contains all raw, processed, and annotated datasets used throughout the project.

- **Tiebreaker Data**
  - `Commentary Dataset` – Original tennis commentary data.
  - `Scraping Dataset` – Data collected through web scraping.

- **CVP Data**
  - `All Data` – Complete CVP dataset.
  - `LLM Sorted` – CVP data filtered and sorted by the LLM.

- **Gold Label**
  - `LLM Sorted` – LLM-sorted gold-label dataset.

- **Annotation Data**
  - `Gold Label Annotations` – Human annotations of the gold-label dataset.
  - `CVP Annotations` – Human annotations of the CVP dataset.

## Scripts
Contains scripts for data collection, processing, annotation, and analysis.

- `CVP` – CVP generation and processing.
- `Scraping` – Data collection and web scraping.
- `Perplexity` – Perplexity-related scripts.
- **Annotation**
  - `Experiment Script` – Script for conducting annotation experiments.
  - `Bradley-Terry Script` – Implementation of the Bradley-Terry model.
- **Analysis**
  - `Analysis Script` – Statistical analysis and model evaluation.
  - `Plotting Script` – Data visualization and plotting.

## Results
Contains the outputs and visualizations generated throughout the project.

- `Model Comparison Table` – Comparison of model performance and results.
- `Plots` – Figures and visualizations generated during analysis.


project/
│
├── Data/
│   ├── Tiebreaker_Data/
│   │   ├── Commentary_Dataset/
│   │   └── Scraping_Dataset/
│   │
│   ├── CVP_Data/
│   │   ├── All_Data/
│   │   └── LLM_Sorted/
│   │
│   ├── Gold_Label/
│   │   └── LLM_Sorted/
│   │
│   └── Annotation_Data/
│       ├── Gold_Label_Annotations/
│       └── CVP_Annotations/
│
├── Scripts/
│   ├── CVP/
│   ├── Scraping/
│   ├── Perplexity/
│   │
│   ├── Annotation/
│   │   ├── Experiment_Script/
│   │   └── Bradley_Terry_Script/
│   │
│   └── Analysis/
│       ├── Analysis_Script/
│       └── Plotting_Script/
│
└── Results/
    ├── Model_Comparison_Table/
    └── Plots/
