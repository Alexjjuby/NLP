# Game, Set, Match: Investigating gender bias in sports journalism using CVP

## About

This repository contains the code needed to run the analysis for the NLP Exam (2027), specifically for our report: "Game, Set, Match: Investigating gender bias in sports journalism using CVP". 

The data was obtained from Fu et al. (2016), which contains ~6,500 interview questions addressed to 167 female and 191 male players. For more information, see the following website: https://www.cs.cornell.edu/~liye/tennis.html

A scraping script has been made available which was used to collect additional data to construct the seed phrases used in Concept Vector Projection (CVP). Otherwise, the specified seed phrases has been made available in the report. 


## Project overview

The following repository is organized as such:

| Folder/File   | Description   |
| ------------- | ------------- |
| ```Data/```   | contains the datasets used for annotation, created csv files and the like |
| ```Results/```  | contains results and figures from the analysis  |
| ```Scripts/```  | python and R scripts related to the project  |


It is structured in the following way: 

```text
project/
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
│   ├── Annotation/
│   │   ├── Experiment_Script/
│   │   └── Bradley_Terry_Script/
│   └── Analysis/
│       ├── Model_Comparison/
│       ├── Analysis_Script/
│       └── Plotting_Script/
│
└── Results/
    ├── Model_Comparison_Table/
    └── Plots/
```

## Technical Requirements

The analysis was run on UCloud using 32 core machines. While this is not a necessity for running the analysis, it does indeed speed up the CVP fitting in particular. 

## Setup
To pull the Github repo, write the following in the terminal:

```{python}
git pull https://github.com/Alexjjuby/NLP.git
```

Prior to running the code, run the following code below to (1) create a virtual environment (venv) and (2) download the required packages in Python.

```{python}
bash AlexAnders/NLP/bash.sh
```
The Bayesian analysis and visualisations were conducted using the following R packages:

| Package  | Version |
|----------|---------|
| brms     | 2.24.1  |
| ggplot2  | 4.0.5   |
| bayesplot| 1.17.0  |
| dplyr    | 1.2.1   |
| tidyr    | 1.3.2   |

These packages must be manually downloaded separately from the requirements.txt file since that only contains the Python packages. 

## Usage

To run any script in the Scripts folder, you can type specify the script's path in the terminal (with the .venv active):

```{python}
# activate env
source .venv/bin/activate

# run script (example)
python Scripts/CVP/CVP_fitting.py

# quit env 
deactivate
```

Please note that paths (working directories) might have to be corrected.

## Acknowledgements

Thanks to Mina for making a very nice template for this! :D
