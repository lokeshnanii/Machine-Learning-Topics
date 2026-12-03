# Healthcare Multi-Dataset Classification with Logistic Regression

This repository explores data preprocessing, feature scaling, categorical encoding, and multi-class classification using **Logistic Regression** (`scikit-learn`) across three healthcare datasets:

1. **Diabetes Classification** (`dataset1.ipynb`)
2. **Cancer Type Classification** (`dataset2.ipynb`)
3. **Hospital Diagnosis Classification** (`dataset3.ipynb`)

---

## Repository Structure

```text
├── dataset1.ipynb   # Diabetes dataset preprocessing & Logistic Regression
├── dataset2.ipynb   # Cancer dataset preprocessing & Logistic Regression
├── dataset3.ipynb   # Healthcare diagnosis dataset preprocessing & Logistic Regression
└── README.md
```

---

## Tech Stack & Dependencies

- **Python**: 3.12
- **Libraries**:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `scikit-learn` (`LogisticRegression`, `train_test_split`, `StandardScaler`, `RobustScaler`, `MinMaxScaler`, `OneHotEncoder`, `LabelEncoder`, classification metrics)
  - `category_encoders` (`TargetEncoder` imported)
  - `openpyxl` (required by `pandas.read_excel` for `.xlsx` input in `dataset3.ipynb`)

Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn category_encoders openpyxl
```

---

## Datasets & Experiments Summary

All three notebooks follow a consistent workflow:
1. Load dataset and inspect correlations / data types.
2. Clean identifiers or string formatting where needed and split into features (`x`) and target (`y`).
3. Perform an **80/20 train-test split** (`train_size=0.8`, `random_state=42`).
4. Inspect numeric distributions via boxplots and apply feature scaling (`StandardScaler`, `RobustScaler`, `MinMaxScaler`).
5. Encode categorical features using `OneHotEncoder(sparse_output=False, handle_unknown='ignore')` and target labels using `LabelEncoder`.
6. Train a default `LogisticRegression()` model and evaluate **macro Precision, Recall, F1-Score**, and **Confusion Matrix** on the training predictions.

---

### 1. Diabetes Dataset (`dataset1.ipynb`)

- **Source File**: `Dataset of Diabetes .csv`
- **Dataset Size**: `1,000` rows × `14` columns (`13` features + `1` target)
- **Target Variable (`CLASS`)**:
  - `Y` (Diabetic): `844`
  - `N` (Non-Diabetic): `103`
  - `P` (Pre-Diabetic): `53`
- **Features**:
  - **Numerical (`12`)**: `ID`, `No_Pation`, `AGE`, `Urea`, `Cr`, `HbA1c`, `Chol`, `TG`, `HDL`, `LDL`, `VLDL`, `BMI`
  - **Categorical (`1`)**: `Gender` (`F`, `M`)
- **Preprocessing**:
  - String normalization: `Gender` capitalized; `CLASS` whitespace stripped.
  - Train/Test Split: `800` train / `200` test.
  - Scaling:
    - `StandardScaler`: `HbA1c`, `No_Pation`, `LDL`, `BMI`
    - `RobustScaler`: `AGE`, `Urea`, `Cr`, `Chol`, `TG`, `HDL`, `VLDL`
    - `MinMaxScaler`: `ID`
  - One-Hot Encoding on `Gender` → `14` final input features.
- **Training Results**:
  - **Macro Recall**: `0.7083`
  - **Macro Precision**: `0.7389`
  - **Macro F1-Score**: `0.7114`

---

### 2. Cancer Issue Dataset (`dataset2.ipynb`)

- **Source File**: `cancer issue.csv`
- **Dataset Size**: `17,686` rows × `16` columns (`PatientID` dropped → `14` features + `1` target)
- **Target Variable (`CancerType`)**:
  - `Skin`: `2,980`
  - `Leukemia`: `2,957`
  - `Lung`: `2,939`
  - `Breast`: `2,938`
  - `Prostate`: `2,938`
  - `Colon`: `2,934`
- **Features**:
  - **Numerical (`4`)**: `Age`, `BMI`, `TumorSize`, `SurvivalMonths`
  - **Categorical (`10`)**: `Gender`, `Race/Ethnicity`, `SmokingStatus`, `FamilyHistory`, `Stage`, `TreatmentType`, `TreatmentResponse`, `Recurrence`, `GeneticMarker`, `HospitalRegion`
- **Preprocessing**:
  - Dropped `PatientID`.
  - Train/Test Split: `14,148` train / `3,538` test.
  - Scaling: `MinMaxScaler` on all `4` numerical columns.
  - One-Hot Encoding on the `10` categorical columns → `37` final input features.
- **Training Results**:
  - **Macro Recall**: `0.1887`
  - **Macro Precision**: `0.1882`
  - **Macro F1-Score**: `0.1874`
  - *Note*: Numeric features have near-zero correlation (`-0.008` to `+0.008`), resulting in near-random linear separability across the 6 balanced cancer classes (~16.7% baseline).

---

### 3. Papollo Healthcare Dataset (`dataset3.ipynb`)

- **Source File**: `Papollo-Healtcare-Dataset.xlsx`
- **Dataset Size**: `7,157` rows × `11` columns (`Patient_ID` dropped → `9` features + `1` target)
- **Target Variable (`Diagnosis`)**:
  - `Viral Infection`: `2,004`
  - `Flu`: `1,717`
  - `Malaria`: `1,431`
  - `Typhoid`: `1,145`
  - `Pneumonia`: `573`
  - `Fracture`: `287`
- **Features**:
  - **Numerical (`6`)**: `Admit_Date`, `Discharge_Date`, `Followup Date`, `Feedback`, `Billing Amount`, `Health Insurance Amount`
  - **Categorical (`3`)**: `Bed_Occupancy` (`General`, `ICU`, `Private`), `Test` (`MRI`, `CT Scan`, `X-Ray`, `Blood Test`, `Ultrasound`), `Doctor` (7 doctors)
- **Preprocessing**:
  - Dropped `Patient_ID`.
  - Train/Test Split: `5,725` train / `1,432` test.
  - Scaling:
    - `StandardScaler`: `Feedback`, `Followup Date`
    - `MinMaxScaler`: `Health Insurance Amount`, `Billing Amount`, `Discharge_Date`, `Admit_Date`
  - One-Hot Encoding on `Bed_Occupancy`, `Test`, and `Doctor` → `21` final input features.
- **Training Results**:
  - **Macro Recall**: `0.1668`
  - **Macro Precision**: `0.0834`
  - **Macro F1-Score**: `0.0747`
  - *Note*: Severe class imbalance and administrative/billing features (`Billing Amount` and `Health Insurance Amount` have correlation `1.0`; `Admit_Date` and `Discharge_Date` have correlation `0.997`) cause the linear classifier to collapse mostly onto the majority class (`Viral Infection`).

---

## Comparison Overview

| Notebook | Dataset | Rows | Final Features | Target Classes | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset1.ipynb` | Diabetes | 1,000 | 14 | 3 | 0.7389 | 0.7083 | 0.7114 |
| `dataset2.ipynb` | Cancer Issue | 17,686 | 37 | 6 | 0.1882 | 0.1887 | 0.1874 |
| `dataset3.ipynb` | Papollo Healthcare | 7,157 | 21 | 6 | 0.0834 | 0.1668 | 0.0747 |

> **Note**: Metrics above are reported on the training split (`xtrain`, `ytrain`) as executed in the notebooks.

---

## How to Run

1. Update the local file path inside `pd.read_csv(...)` or `pd.read_excel(...)` in each notebook to point to where your dataset files are stored.
2. Open and run the notebooks using Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

---

## Future Improvements

- Evaluate and log metrics on the held-out test set (`xtest`, `ytest`) in addition to the training set.
- Drop identifier columns (`ID`, `No_Pation`) before training in `dataset1.ipynb` to avoid ID leakage.
- Address class imbalance in `dataset1.ipynb` and `dataset3.ipynb` using `class_weight='balanced'` or resampling techniques (e.g., SMOTE).
- Experiment with non-linear models (Random Forest, XGBoost, LightGBM) and hyperparameter tuning.
