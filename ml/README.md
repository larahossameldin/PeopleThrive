# `ml/` - Attrition risk prediction (Member1)

Predicts employee attrition risk and answers "what if" questions for the **Employee Attrition HR Assistant** agent.

> **Safety:** outputs are decision support only. They must **never** be used for hiring, firing, promotion, pay or any real employment decision. Every tool response carries this disclaimer.

## Structure

```
my_project/                  <- run all commands from HERE (the folder that contains ml/)
└── ml/
    ├── __init__.py          package entry: `from ml import run_tool, ...`
    ├── data/
    │   └── employee_attrition.csv      IBM HR Analytics dataset (1,470 rows)
    ├── notebooks/
    │   ├── employee_attrition_analysis.ipynb   EDA, evaluation, tool tests, diagrams
    │   └── figures/                    saved charts + architecture diagrams (PNG)
    ├── models/
    │   └── attrition_pipeline.pkl      trained model + metadata (created by train.py)
    ├── preprocessing.py     load data, drop ID/sensitive/noise columns, split, preprocessor, input schema
    ├── train.py             tune 3 models, choose the best, set risk bands, save the .pkl
    ├── predictor.py         load the .pkl, validate input, probability, risk band, explanations
    ├── prediction_tool.py   the agent tools + tool specs + `run_tool` dispatcher
    └── README.md
```

