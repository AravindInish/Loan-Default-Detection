<div align="center">

# Loan Default Risk Prediction

### End-to-End Deep Learning Pipeline for Customer Credit Risk Classification

**TensorFlow · Keras · Scikit-learn · Pandas · Streamlit**

<br>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge\&logo=python\&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge\&logo=tensorflow\&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Neural_Network-D00000?style=for-the-badge\&logo=keras\&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Preprocessing-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)

<br>

![Task](https://img.shields.io/badge/Task-Binary_Classification-blue)
![Validation Accuracy](https://img.shields.io/badge/Validation_Accuracy-87.83%25-brightgreen)
![Validation Loss](https://img.shields.io/badge/Validation_Loss-0.3624-success)
![Training Samples](https://img.shields.io/badge/Training_Samples-252K-purple)
![Test Samples](https://img.shields.io/badge/Test_Samples-28K-informational)
![Status](https://img.shields.io/badge/Status-Prototype-success)

<br>

> A complete deep-learning workflow for estimating customer loan-default risk from financial, demographic, employment, geographic and ownership attributes.

</div>

---

## Executive Summary

Credit-risk assessment is a fundamental problem in financial services. Lending institutions must evaluate large volumes of customer information while attempting to identify applicants with an elevated probability of default.

This repository implements an **end-to-end Deep Learning classification pipeline** for loan-risk prediction.

The project covers the complete model lifecycle:

```text
Raw Customer Data
       │
       ▼
Data Inspection
       │
       ▼
Feature Engineering
       │
       ▼
Categorical Encoding
       │
       ▼
Feature Standardization
       │
       ▼
Train / Validation Split
       │
       ▼
Artificial Neural Network
       │
       ▼
Model Training & Validation
       │
       ▼
Risk Probability
       │
       ▼
Binary Risk Classification
       │
       ▼
Model Serialization
       │
       ▼
Streamlit Inference Application
```

The final ANN achieves a **validation accuracy of 87.83%** with a **binary cross-entropy validation loss of 0.3624**.

> **Important:** Accuracy should not be interpreted as sufficient evidence of real-world credit-risk performance. Default prediction is an imbalanced-classification problem, and metrics such as recall, F1, PR-AUC, ROC-AUC and calibration should be evaluated before considering operational use.

---

# Table of Contents

1. [Business Problem](#business-problem)
2. [Solution Overview](#solution-overview)
3. [System Architecture](#system-architecture)
4. [Dataset](#dataset)
5. [Feature Schema](#feature-schema)
6. [Data Pipeline](#data-pipeline)
7. [Feature Engineering](#feature-engineering)
8. [Neural Network Architecture](#neural-network-architecture)
9. [Training Configuration](#training-configuration)
10. [Training Results](#training-results)
11. [Inference Pipeline](#inference-pipeline)
12. [Model Artifacts](#model-artifacts)
13. [Streamlit Application](#streamlit-application)
14. [Repository Structure](#repository-structure)
15. [Installation](#installation)
16. [Running the Project](#running-the-project)
17. [Technology Stack](#technology-stack)
18. [Engineering Observations](#engineering-observations)
19. [Limitations](#limitations)
20. [Production Roadmap](#production-roadmap)
21. [Responsible AI](#responsible-ai)

---

# Business Problem

Loan default represents a major source of financial risk for lending institutions.

The objective of this project is to learn a mapping:

$$
f(X) \rightarrow P(Y = 1 \mid X)
$$

where:

* $X$ represents customer attributes,
* $Y = 0$ represents the negative risk class,
* $Y = 1$ represents the positive risk class,
* and the neural network estimates the probability associated with the customer's risk classification.

The final decision rule currently uses:

$$
\hat{Y} =
\begin{cases}
1, & P(Y=1|X) > 0.5 \
0, & P(Y=1|X) \leq 0.5
\end{cases}
$$

The threshold is currently fixed at **0.50**.

For a real lending system, this threshold should be optimized according to the institution's relative cost of false positives and false negatives.

---

# Solution Overview

The system consists of five primary layers:

```mermaid
flowchart LR

A["Data Layer<br/>Customer Records"]
--> B["Processing Layer<br/>Encoding + Scaling"]

B --> C["Model Layer<br/>Artificial Neural Network"]

C --> D["Inference Layer<br/>Risk Probability"]

D --> E["Application Layer<br/>Streamlit UI"]
```

### Layer 1 — Data

Customer behavioral and financial records are loaded from the source dataset.

### Layer 2 — Processing

Raw variables are transformed into numerical features compatible with the neural network.

### Layer 3 — Modeling

A four-layer fully connected neural network learns nonlinear relationships between customer characteristics and risk labels.

### Layer 4 — Inference

The sigmoid output generates a probability between 0 and 1.

### Layer 5 — Application

A Streamlit interface enables interactive inference on manually supplied customer information.

---

# System Architecture

```mermaid
flowchart TD

    A["Kaggle Dataset"] --> B["Pandas DataFrames"]

    B --> C["Data Validation"]
    C --> D["Remove Identifier Columns"]

    D --> E{"Feature Type"}

    E -->|Numerical| F["StandardScaler"]
    E -->|Low Cardinality| G["One-Hot Encoding"]
    E -->|High Cardinality| H["Label Encoding"]

    F --> I["Processed Feature Matrix"]
    G --> I
    H --> I

    I --> J["80% Training Set"]
    I --> K["20% Validation Set"]

    J --> L["ANN<br/>128 → 64 → 32 → 1"]

    L --> M["Adam Optimizer"]
    M --> N["Binary Cross-Entropy"]

    N --> O["Validation Evaluation"]

    O --> P["Saved Model"]
    O --> Q["Test Predictions"]

    P --> R["Streamlit Application"]
```

---

# Dataset

The project uses the **Loan Prediction Based on Customer Behavior** dataset.

### Dataset Dimensions

| Dataset          |        Rows | Role                              |
| ---------------- | ----------: | --------------------------------- |
| Training Data    | **252,000** | Training + validation             |
| Test Data        |  **28,000** | Inference                         |
| Training Columns |      **13** | 12 predictors/identifier + target |
| Test Columns     |      **12** | Predictors/identifier             |

The dataset contains **no missing values in the inspected training data**.

---

# Feature Schema

The raw dataset combines multiple dimensions of borrower information.

| Feature             | Type        | Description                   |
| ------------------- | ----------- | ----------------------------- |
| `Income`            | Numerical   | Reported customer income      |
| `Age`               | Numerical   | Customer age                  |
| `Experience`        | Numerical   | Total professional experience |
| `Married/Single`    | Categorical | Marital status                |
| `House_Ownership`   | Categorical | Housing status                |
| `Car_Ownership`     | Categorical | Vehicle ownership             |
| `Profession`        | Categorical | Customer occupation           |
| `CITY`              | Categorical | City of residence             |
| `STATE`             | Categorical | State of residence            |
| `CURRENT_JOB_YRS`   | Numerical   | Years in current job          |
| `CURRENT_HOUSE_YRS` | Numerical   | Years in current residence    |
| `Risk_Flag`         | Binary      | Prediction target             |

---

# Feature Engineering

Raw categorical values cannot be consumed directly by the dense neural network.

The preprocessing strategy therefore separates features according to cardinality.

## Low-Cardinality Features

```text
Married/Single
House_Ownership
Car_Ownership
```

These features are transformed using **one-hot encoding** with the first category dropped.

Example:

```text
House_Ownership
       │
       ├── owned
       ├── rented
       └── norent_noown

                ↓

House_Ownership_owned
House_Ownership_rented
```

---

## High-Cardinality Features

```text
Profession
CITY
STATE
```

These variables are converted to integer representations using `LabelEncoder`.

---

## Numerical Features

The numerical attributes are standardized using:

```python
StandardScaler()
```

For each feature:

$$
z = \frac{x-\mu}{\sigma}
$$

where:

* $x$ = original observation
* $\mu$ = training mean
* $\sigma$ = training standard deviation

Standardization helps prevent large-scale numerical variables such as income from dominating gradient-based optimization.

---

# Final Model Input

Following preprocessing, the network receives **12 features**:

```text
┌─────────────────────────────────┐
│        MODEL INPUT — 12D        │
├─────────────────────────────────┤
│ Age                             │
│ CITY                            │
│ CURRENT_HOUSE_YRS               │
│ CURRENT_JOB_YRS                 │
│ Car_Ownership_yes               │
│ Experience                      │
│ House_Ownership_owned           │
│ House_Ownership_rented          │
│ Income                          │
│ Married/Single_single           │
│ Profession                      │
│ STATE                           │
└─────────────────────────────────┘
```

---

# Train / Validation Strategy

The 252,000 training observations are divided using an **80/20 stratified split**.

```mermaid
pie title Training Dataset Allocation
    "Training — 201,600" : 80
    "Validation — 50,400" : 20
```

| Partition  |     Records | Share |
| ---------- | ----------: | ----: |
| Training   | **201,600** |   80% |
| Validation |  **50,400** |   20% |
| Total      | **252,000** |  100% |

The split uses:

```python
random_state=42
stratify=y
```

Stratification helps preserve the original target-class distribution across both subsets.

---

# Neural Network Architecture

The predictive model is a **feed-forward Artificial Neural Network (ANN)** implemented using TensorFlow/Keras.

```mermaid
flowchart LR

A["Input<br/>12 Features"]
--> B["Dense<br/>128 Neurons<br/>ReLU"]

B --> C["Dense<br/>64 Neurons<br/>ReLU"]

C --> D["Dense<br/>32 Neurons<br/>ReLU"]

D --> E["Output<br/>1 Neuron<br/>Sigmoid"]

E --> F["Risk<br/>Probability"]
```

### Architecture Specification

| Stage          | Units | Activation | Purpose                          |
| -------------- | ----: | ---------- | -------------------------------- |
| Input          |    12 | —          | Processed customer features      |
| Hidden Layer 1 |   128 | ReLU       | High-dimensional representation  |
| Hidden Layer 2 |    64 | ReLU       | Intermediate feature abstraction |
| Hidden Layer 3 |    32 | ReLU       | Compact nonlinear representation |
| Output         |     1 | Sigmoid    | Binary probability               |

---

## Model Definition

```python
model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])
```

The architecture progressively compresses learned representations:

```text
12
│
▼
128
│
▼
64
│
▼
32
│
▼
1
```

---

# Activation Functions

## ReLU

Hidden layers use the Rectified Linear Unit:

$$
ReLU(x)=max(0,x)
$$

ReLU introduces nonlinear behavior while remaining computationally efficient.

## Sigmoid

The final layer uses:

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

producing:

$$
0 < \sigma(x) < 1
$$

which can be interpreted as the model's output probability for the positive class.

---

# Training Configuration

| Hyperparameter     | Configuration        |
| ------------------ | -------------------- |
| Framework          | TensorFlow / Keras   |
| Architecture       | Feed-forward ANN     |
| Optimizer          | Adam                 |
| Learning Rate      | **0.001**            |
| Loss               | Binary Cross-Entropy |
| Training Metric    | Accuracy             |
| Epochs             | **20**               |
| Batch Size         | **32**               |
| Training Samples   | **201,600**          |
| Validation Samples | **50,400**           |
| Decision Threshold | **0.50**             |

---

# Optimization Objective

Binary cross-entropy is used as the objective function:

$$
L=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

The Adam optimizer updates model parameters with a learning rate of:

```text
0.001
```

---

# Training Results

## Final Validation Performance

<div align="center">

| Metric                     |     Result |
| :------------------------- | ---------: |
| **Validation Accuracy**    | **87.83%** |
| **Validation Loss**        | **0.3624** |
| Epochs                     |         20 |
| Batch Size                 |         32 |
| Test Predictions Generated |     28,000 |

</div>

---

## Accuracy Progression

The validation accuracy remained relatively stable while gradually improving during training.

```text
Epoch 01   87.70%  ███████████████████████████████████████████
Epoch 05   87.73%  ███████████████████████████████████████████
Epoch 10   87.86%  ████████████████████████████████████████████
Epoch 13   87.86%  ████████████████████████████████████████████
Epoch 18   87.88%  ████████████████████████████████████████████
Epoch 20   87.83%  ████████████████████████████████████████████
```

### Loss Progression

```text
Epoch 01    0.3729
              │
Epoch 05    0.3702
              │
Epoch 10    0.3664
              │
Epoch 15    0.3640
              │
Epoch 20    0.3624
              ▼
       Lower Validation Loss
```

The validation loss decreases from approximately **0.3729 to 0.3624** over the training process.

---

# Model Performance Dashboard

```text
╔══════════════════════════════════════════════════════╗
║             LOAN RISK MODEL — SUMMARY               ║
╠══════════════════════════════════════════════════════╣
║                                                      ║
║   Architecture          Dense Neural Network         ║
║                                                      ║
║   Input Dimension                    12              ║
║   Hidden Layers                       3              ║
║   Hidden Units                128 / 64 / 32          ║
║                                                      ║
║   Training Records              201,600              ║
║   Validation Records             50,400              ║
║   Test Records                   28,000              ║
║                                                      ║
║   Validation Accuracy             87.83%             ║
║   Validation Loss                  0.3624            ║
║                                                      ║
║   Optimizer                         Adam             ║
║   Learning Rate                    0.001             ║
║   Epochs                              20             ║
║   Batch Size                          32             ║
║                                                      ║
╚══════════════════════════════════════════════════════╝
```

---

# Inference Pipeline

Prediction is not performed directly on raw user input.

Every new observation must pass through the same transformation pipeline used during model training.

```mermaid
sequenceDiagram

participant U as User
participant UI as Streamlit
participant P as Preprocessor
participant M as ANN
participant R as Risk Engine

U->>UI: Enter customer information

UI->>P: Raw customer features

P->>P: Encode categories
P->>P: Standardize numerical values
P->>P: Reorder 12 model features

P->>M: Processed feature vector

M->>R: Sigmoid probability

R->>R: Apply 0.50 threshold

R-->>UI: Risk classification
UI-->>U: Display prediction
```

---

# Prediction Logic

The model produces a continuous output:

```text
0.000 ───────────────────────────────────────── 1.000
  │                       │                       │
Lower                  Threshold               Higher
Output                   0.50                  Output
```

The notebook converts predictions using:

```python
test_predictions_binary = (test_predictions > 0.5).astype(int)
```

---

# Test Inference

After validation, the trained network generates predictions for:

```text
28,000 unseen test records
```

The output is stored in:

```text
submission.csv
```

with the schema:

|  ID | Risk_Flag |
| --: | --------: |
|   1 |         0 |
|   2 |         0 |
|   3 |         0 |
| ... |       ... |

---

# Model Artifacts

The training pipeline persists multiple artifacts required for inference.

```text
Model Training
      │
      ├──────────────────────────┐
      │                          │
      ▼                          ▼
Neural Network              Preprocessing
      │                          │
      ▼                          ├───────────────┐
loan_risk_model.h5               │               │
                                 ▼               ▼
                           scaler.pkl    label_encoders.pkl

                                      │
                                      ▼
                               Streamlit App
```

### Generated Files

| Artifact             | Purpose                         |
| -------------------- | ------------------------------- |
| `loan_risk_model.h5` | Serialized Keras ANN            |
| `scaler.pkl`         | Fitted numerical scaler         |
| `label_encoders.pkl` | Categorical encoders            |
| `submission.csv`     | Test-set predictions            |
| `app.py`             | Streamlit inference application |

---

# Streamlit Application

A lightweight application layer provides interactive model inference.

```text
╭────────────────────────────────────────────────╮
│                                                │
│           LOAN RISK INTELLIGENCE               │
│                                                │
│     Deep Learning Credit Risk Assessment       │
│                                                │
├────────────────────────────────────────────────┤
│                                                │
│   CUSTOMER PROFILE                             │
│                                                │
│   Income                    [____________]      │
│   Age                       [____________]      │
│   Experience                [____________]      │
│   Current Job Years         [____________]      │
│   Current House Years       [____________]      │
│                                                │
│   Marital Status            [ Select ▼ ]       │
│   House Ownership           [ Select ▼ ]       │
│   Car Ownership             [ Select ▼ ]       │
│   Profession                [ Select ▼ ]       │
│   City                      [ Select ▼ ]       │
│   State                     [ Select ▼ ]       │
│                                                │
│          ┌─────────────────────────┐           │
│          │     ANALYZE RISK        │           │
│          └─────────────────────────┘           │
│                                                │
├────────────────────────────────────────────────┤
│                                                │
│            MODEL PREDICTION                    │
│                                                │
│              RISK CLASS                        │
│                                                │
╰────────────────────────────────────────────────╯
```

---

# Repository Structure

A production-style repository structure is recommended:

```text
loan-default-prediction/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── Loan_Default_Prediction.ipynb
│
├── app/
│   └── app.py
│
├── models/
│   ├── loan_risk_model.keras
│   ├── scaler.pkl
│   └── label_encoders.pkl
│
├── outputs/
│   └── submission.csv
│
├── assets/
│   ├── architecture.png
│   ├── pipeline.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── app_preview.png
│
└── src/
    ├── preprocessing.py
    ├── train.py
    ├── evaluate.py
    └── predict.py
```

---

# Installation

## 1. Clone Repository

```bash
git clone <repository-url>
cd loan-default-prediction
```

## 2. Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Core Dependencies

```txt
tensorflow
keras
numpy
pandas
scikit-learn
streamlit
joblib
kagglehub
pyngrok
```

---

# Running the Application

```bash
streamlit run app.py
```

Streamlit will launch the local inference interface.

---

# Technology Stack

| Layer                   | Technology             |
| ----------------------- | ---------------------- |
| Language                | Python                 |
| Deep Learning           | TensorFlow             |
| Neural Network API      | Keras                  |
| Data Processing         | Pandas                 |
| Numerical Computing     | NumPy                  |
| ML Utilities            | Scikit-learn           |
| Serialization           | Joblib                 |
| Dataset Retrieval       | KaggleHub              |
| Frontend / Application  | Streamlit              |
| Development Tunnel      | ngrok                  |
| Development Environment | Jupyter / Google Colab |

---

# Engineering Observations

A professional ML repository should document not only what worked, but also implementation decisions that should be improved.

Several areas in the current prototype deserve attention.

## 1. Categorical Encoding Consistency

The notebook currently fits `LabelEncoder` independently on training and test high-cardinality columns.

That can produce inconsistent numerical mappings.

For example:

```text
TRAIN                          TEST

Engineer → 0                   Doctor   → 0
Doctor   → 1                   Engineer → 1
```

The numerical values are identical, but their meanings have changed.

### Recommended Architecture

```text
Training Data
      │
      ▼
Fit Encoder
      │
      ├─────────────► Transform Training Data
      │
      └─────────────► Transform Validation/Test Data
```

The encoder should be fitted **only on the training data** and reused for every subsequent transformation.

---

# 2. Accuracy Is Not Enough

A validation accuracy of **87.83%** looks strong in isolation, but credit-risk datasets often contain significant class imbalance.

Suppose:

```text
Class 0  ████████████████████████████████████████
Class 1  ██████
```

A classifier biased toward the majority class may report high accuracy without detecting enough actual positive-risk cases.

Therefore, future evaluation should include:

| Metric           | Why It Matters                           |
| ---------------- | ---------------------------------------- |
| Precision        | Reliability of positive-risk predictions |
| Recall           | Ability to identify positive-risk cases  |
| F1 Score         | Precision/recall balance                 |
| ROC-AUC          | Ranking ability across thresholds        |
| PR-AUC           | Particularly useful for imbalance        |
| Confusion Matrix | Error-type visibility                    |
| Specificity      | Negative-class detection                 |
| Calibration      | Probability reliability                  |

---

# 3. Threshold Optimization

The current system assumes:

```text
Threshold = 0.50
```

That is a default mathematical choice—not necessarily the optimal business threshold.

A credit-risk model should evaluate:

```text
              LOWER THRESHOLD
                    │
                    ▼
              Higher Recall
                    │
                    ▼
        More risky customers detected
                    │
                    ▼
          More false positives


              HIGHER THRESHOLD
                    │
                    ▼
             Higher Precision
                    │
                    ▼
        Fewer positive predictions
                    │
                    ▼
       Potentially more missed defaults
```

Threshold selection should ultimately reflect the financial cost associated with each error type.

---

# 4. Model Serialization

The current notebook saves:

```text
loan_risk_model.h5
```

Modern Keras recommends its native model format.

A future version should use:

```python
model.save("loan_risk_model.keras")
```

---

# 5. Reproducible Preprocessing

For stronger deployment reliability, preprocessing should eventually be encapsulated into a single reusable pipeline rather than manually reproducing transformations in the application.

Ideal architecture:

```mermaid
flowchart LR

A["Raw Input"]
--> B["Single Preprocessing Pipeline"]
--> C["Validated Feature Vector"]
--> D["Neural Network"]
--> E["Prediction"]
```

This reduces the risk of **training-serving skew**.

---

# Limitations

This project is currently an **experimental / portfolio-grade prototype**, not a production credit-decision engine.

Current limitations include:

* Evaluation primarily based on accuracy and loss
* No confusion matrix in the current notebook
* No precision/recall/F1 evaluation
* No ROC-AUC or PR-AUC evaluation
* No probability calibration analysis
* Fixed 0.50 classification threshold
* No explicit imbalance-handling strategy
* No cross-validation
* No hyperparameter optimization
* No model explainability layer
* No fairness audit
* No model-drift monitoring
* Potential categorical encoding inconsistency
* No automated data validation
* No automated test suite
* Legacy HDF5 model serialization

Documenting these limitations is important because it distinguishes a credible ML engineering project from a repository that reports only its strongest metric.

---

# Production Roadmap

```mermaid
flowchart TD

A["V1<br/>ANN Prototype"]
--> B["V2<br/>Advanced Evaluation"]

B --> C["V3<br/>Class Imbalance Handling"]

C --> D["V4<br/>Hyperparameter Optimization"]

D --> E["V5<br/>Explainable AI"]

E --> F["V6<br/>API + Docker"]

F --> G["V7<br/>Monitoring + MLOps"]

G --> H["Production-Grade<br/>Risk Platform"]
```

## Phase 1 — Evaluation

Add:

```text
✓ Confusion Matrix
✓ Precision
✓ Recall
✓ F1
✓ ROC-AUC
✓ PR-AUC
✓ Calibration Curve
```

## Phase 2 — Imbalance Management

Experiment with:

```text
Class Weights
Focal Loss
Threshold Optimization
Oversampling
Undersampling
```

## Phase 3 — Architecture Improvements

Evaluate:

```text
Dropout
Batch Normalization
Early Stopping
ReduceLROnPlateau
L2 Regularization
Hyperparameter Optimization
```

## Phase 4 — Baseline Comparison

A deep-learning model should be compared against strong tabular baselines.

Recommended benchmarks:

```text
Logistic Regression
Random Forest
XGBoost
LightGBM
CatBoost
```

Deep Learning should be retained only if it demonstrates a meaningful advantage for the target objective.

## Phase 5 — Explainability

Integrate:

```text
SHAP
Feature Importance
Local Prediction Explanations
Probability Breakdown
```

Example future interface:

```text
Risk Probability
████████████████████░░░░░░░░░░  67%

Primary Drivers
─────────────────────────────────
Income                   ▲ Risk
Job Stability            ▼ Risk
Housing Status           ▲ Risk
Professional Experience  ▼ Risk
```

## Phase 6 — MLOps

Future production architecture:

```text
                    ┌──────────────┐
                    │   CLIENT     │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ REST API     │
                    └──────┬───────┘
                           │
                           ▼
              ┌────────────────────────┐
              │ INPUT VALIDATION       │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │ PREPROCESSING PIPELINE │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │      ANN MODEL         │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │ RISK PROBABILITY       │
              └────────────┬───────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
       Prediction Logs           Monitoring
                                      │
                                      ▼
                              Drift Detection
```

---

# Responsible AI

Credit-risk modeling is a **high-impact financial application**.

A model used in an actual lending workflow requires considerably more governance than a conventional classification project.

A production system should assess:

### Fairness

Model performance should be tested across relevant population groups to identify systematic disparities.

### Explainability

Applicants and decision-makers may require understandable reasons for model outputs.

### Privacy

Sensitive customer information must be protected through appropriate access controls, encryption and retention policies.

### Data Drift

Customer populations and economic conditions change over time.

The model therefore requires ongoing monitoring.

### Human Oversight

A neural-network prediction should not automatically become a final lending decision without appropriate institutional controls.

### Regulatory Compliance

Any operational implementation must comply with applicable financial, privacy, consumer-protection and AI-governance requirements.

---

# Project Status

```text
DATA INGESTION               ████████████████████  100%
PREPROCESSING                ████████████████████  100%
ANN DEVELOPMENT              ████████████████████  100%
MODEL TRAINING               ████████████████████  100%
VALIDATION                   ████████████████████  100%
TEST INFERENCE               ████████████████████  100%
MODEL SERIALIZATION          ████████████████████  100%
STREAMLIT PROTOTYPE          ████████████████████  100%

ADVANCED EVALUATION          █████░░░░░░░░░░░░░░░   25%
EXPLAINABILITY               ░░░░░░░░░░░░░░░░░░░░    0%
AUTOMATED TESTING            ░░░░░░░░░░░░░░░░░░░░    0%
CONTAINERIZATION             ░░░░░░░░░░░░░░░░░░░░    0%
PRODUCTION MLOPS             ░░░░░░░░░░░░░░░░░░░░    0%
```

---

# Skills Demonstrated

This project demonstrates practical experience across:

```text
Deep Learning
    │
    ├── Neural Network Design
    ├── Binary Classification
    ├── TensorFlow / Keras
    └── Gradient-Based Optimization

Data Engineering
    │
    ├── Data Inspection
    ├── Feature Transformation
    ├── Categorical Encoding
    └── Numerical Standardization

Machine Learning Engineering
    │
    ├── Train / Validation Design
    ├── Model Evaluation
    ├── Model Serialization
    └── Inference Pipelines

Application Development
    │
    ├── Streamlit
    ├── Interactive Input
    └── Real-Time Inference

Deployment
    │
    ├── Model Artifacts
    ├── ngrok
    └── Application Serving
```

---

# Disclaimer

> This repository is an educational Deep Learning project and is **not intended to provide financial advice, credit approval, lending recommendations, or automated real-world lending decisions**.

The reported results apply only to the dataset and experimental configuration used in this project.

Real-world deployment would require substantially more evaluation, fairness analysis, security controls, explainability, monitoring, governance and regulatory review.

---

<div align="center">

## Loan Default Risk Prediction

**From raw customer data to an interactive Deep Learning inference system.**

`Data Engineering` → `Deep Learning` → `Risk Prediction` → `Deployment`

<br>

### Built with

**Python · TensorFlow · Keras · Scikit-learn · Pandas · Streamlit**

<br>

If this repository helped you, consider giving it a ⭐.

</div>
