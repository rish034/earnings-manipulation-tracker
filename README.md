# earnings-manipulation-tracker
ML powered tool that detects any manipulation in the financial reporting by a firm

🚀 Earnings Manipulation Detection System
🔍 Overview

This project builds an AI-powered forensic accounting tool to detect potential earnings manipulation using financial statement data.

It combines:

📊 Financial forensic indicators (Beneish Model)
🤖 Machine Learning (Logistic Regression)
🧠 Explainability (SHAP)
🖥️ Interactive dashboard (Streamlit)

💡 Problem Statement

Earnings manipulation is difficult to detect using traditional methods.
This project aims to identify companies likely engaging in creative accounting practices.

⚙️ Methodology
1. Feature Engineering

Financial indicators used:

DSRI (Receivables Index)
GMI (Gross Margin Index)
AQI (Asset Quality Index)
SGI (Sales Growth Index)
DEPI (Depreciation Index)
SGAI (SG&A Index)
TATA (Accruals)
LVGI (Leverage Index)

2. Target Creation

Based on Beneish M-score:

Manipulator → M-score > -2.22
Non-manipulator → otherwise

3. Models Used
Logistic Regression (final model)
Random Forest (benchmark)

4. Risk Scoring System

In addition to ML predictions, a rule-based risk score is computed using financial red flags:

High receivables growth
Margin deterioration
High accruals
Leverage increase

5. Explainability

SHAP values are used to:

Understand feature importance
Explain individual predictions

📊 Results
Logistic Regression ROC-AUC: ~0.94
Key predictors:
DSRI (Revenue manipulation)
AQI (Asset quality deterioration)
GMI (Margin pressure)

🖥️ Streamlit App

The app allows users to:

Input financial indicators
Get fraud probability (%)
View risk score
See red-flag indicators

🧠 Key Insights
Combining financial logic with ML improves interpretability
Receivables growth and accruals are strong fraud indicators
Logistic Regression performed better due to dataset size

💼 Applications
Audit & Assurance
Forensic Accounting
Consulting (Risk & Compliance)
Investment Analysis

🚀 Future Improvements
Integrate real financial statement data (SEC / Screener)
Add time-series fraud detection
Deploy live web app
Enhance explainability with SHAP dashboards
