# Telco Customer Churn Prediction

An end-to-end machine learning project that predicts customer churn using telecommunications customer data. The project includes exploratory data analysis, model development, threshold optimization, model evaluation, feature importance analysis, and an interactive Streamlit web application.

## Project Overview

Customer churn is a major challenge for telecommunications companies, as losing existing customers can directly impact revenue and long-term business growth.

This project uses machine learning to analyze customer data and predict whether a customer is likely to discontinue their telecommunications service.

Four classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

The project follows an end-to-end machine learning workflow, from data cleaning and exploratory analysis to model evaluation and an interactive prediction interface.

The final application allows users to enter customer information, estimate churn probability, assess customer risk, and download individual prediction reports.

## Business Problem

Telecommunication companies face customer attrition when subscribers discontinue their services. Identifying customers who are likely to churn in advance can help businesses take proactive retention measures.

This project addresses the following questions:

- Can customer churn be predicted using historical customer information?
- Which customer characteristics are most strongly associated with churn?
- How can classification thresholds be adjusted to identify more potential churners?
- How can machine learning predictions support customer retention strategies?

## Project Objectives

- Perform data cleaning and exploratory data analysis.
- Identify patterns and relationships associated with customer churn.
- Build and compare multiple machine learning classification models.
- Evaluate model performance using appropriate classification metrics.
- Optimize the classification threshold to improve churn detection.
- Identify influential customer attributes and derive business insights.
- Develop an interactive web application for individual customer churn prediction.

## Dataset Description

The project uses the **Telco Customer Churn dataset**, which contains customer-level information from a telecommunications company.

| Dataset Attribute | Description |
|---|---|
| Total records | 7,043 |
| Original features | 21 |
| Target variable | `Churn` |
| Target classes | Yes (churned) and No (retained) |

The dataset includes information about:

| Feature Category | Description |
|---|---|
| Customer Demographics | Gender, senior citizen status, dependents |
| Account Information | Tenure, contract type, payment method, paperless billing |
| Services | Phone, internet, streaming, online security, technical support |
| Charges | Monthly charges and total charges |

### Target Variable

The `Churn` column represents whether a customer discontinued the service:

- `Yes` — Customer churned.
- `No` — Customer did not churn.

The original `customerID` column was excluded from model training because it serves only as a unique identifier.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Jupyter Notebook | Interactive development and experimentation |
| Git & GitHub | Version control and project hosting |

## Project Structure

```text
customer-churn-prediction/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── images/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── app_main.png
│   └── app_prediction.png
│
├── models/
│   └── best_churn_model.joblib   (generated locally)
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   ├── plot_confusion_matrix.py
│   ├── plot_roc_curve.py
│   ├── plot_feature_importance.py
│   └── plot_model_comparison.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

**Note:** The trained model artifact is generated locally and excluded from GitHub through `.gitignore`. Run the model training script before launching the application.

## Methodology

The project follows a structured machine learning workflow.

### 1. Data Cleaning

- Checked for missing values and duplicate records.
- Converted `TotalCharges` into a numeric data type.
- Handled 11 blank `TotalCharges` values by replacing them with 0, as these records corresponded to customers with zero tenure.
- Removed the `customerID` identifier from the modeling dataset.
- Encoded the target variable: Yes = 1 and No = 0.

### 2. Exploratory Data Analysis (EDA)

- Analyzed the distribution of customer churn.
- Examined churn patterns across contract types, payment methods, and subscribed services.
- Investigated customer characteristics associated with higher churn rates.

### 3. Data Preprocessing

- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used a ColumnTransformer to combine preprocessing steps.
- Integrated preprocessing and model training using Scikit-learn Pipelines.

### 4. Train-Test Split

- Split the dataset into 80% training data and 20% testing data.
- Used stratified sampling to preserve the target class distribution.
- Set `random_state=42` for reproducibility.

### 5. Model Training

Trained and compared four classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

### 6. Model Evaluation

Evaluated the models using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### 7. Threshold Optimization

Explored different classification thresholds using validation data and selected 0.35 based on the validation F1-score to improve churn detection.

### 8. Feature Importance

Used model-based feature importance and permutation importance to identify influential predictors of customer churn.

## Model Performance and Results

Four machine learning models were evaluated on the test dataset using a default classification threshold of 0.50.

### Model Comparison

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 0.66 | 0.56 | 0.60 | 0.8421 |
| Decision Tree | 79.84% | 0.63 | 0.57 | 0.60 | 0.8297 |
| Random Forest | 80.27% | 0.67 | 0.50 | 0.57 | 0.8422 |
| Gradient Boosting | 80.41% | 0.67 | 0.51 | 0.58 | **0.8452** |

Gradient Boosting achieved the highest ROC-AUC score of 0.8452, indicating the strongest overall ability to distinguish between churned and retained customers among the evaluated models.

### Classification Threshold Optimization

The default classification threshold of 0.50 was adjusted to 0.35 using validation data to improve the detection of potential churners.

The optimized threshold produced the following test results:

| Metric | Result |
|---|---:|
| Classification Threshold | 0.35 |
| Accuracy | 78.07% |
| Churn Precision | 0.57 |
| Churn Recall | 0.71 |
| Churn F1-score | 0.63 |
| ROC-AUC | 0.8452 |

### Confusion Matrix at 0.35 Threshold

| | Predicted: No Churn | Predicted: Churn |
|---|---:|---:|
| Actual: No Churn | 836 | 199 |
| Actual: Churn | 110 | 264 |

Lowering the threshold increased churn recall from approximately 0.51 to 0.71, allowing the model to identify more actual churners.

However, this improvement came at the cost of increased false positives and reduced overall accuracy. This illustrates the trade-off between identifying more potential churners and incorrectly flagging customers who would otherwise remain.

## Model Evaluation Visualizations

### 1. Confusion Matrix

The confusion matrix illustrates the model's classification performance at the optimized threshold of 0.35.

![Confusion Matrix](images/confusion_matrix.png)

### 2. ROC Curve

The ROC curve evaluates the model's ability to distinguish between customers who churn and those who do not.

**ROC-AUC: 0.8452**

![ROC Curve](images/roc_curve.png)

### 3. Feature Importance

This chart highlights the features that contribute most to the Gradient Boosting model's predictions.

![Feature Importance](images/feature_importance.png)

### 4. Model Performance Comparison

Comparison of four machine learning models across Accuracy, Precision, Recall, F1-score, and ROC-AUC.

![Model Comparison](images/model_comparison.png)

## Feature Importance Analysis

Feature importance was examined using two approaches:

1. **Model-based feature importance:** Used the feature importance values provided by the trained Gradient Boosting model.
2. **Permutation importance:** Measured the decrease in validation ROC-AUC when individual features were randomly shuffled.

The analysis identified the following influential features:

| Feature | Model-based Importance |
|---|---:|
| Contract | 0.4155 |
| Tenure | 0.1417 |
| InternetService | 0.0945 |
| OnlineSecurity | 0.0708 |
| TotalCharges | 0.0674 |
| MonthlyCharges | 0.0573 |
| TechSupport | 0.0505 |
| PaymentMethod | 0.0437 |

Contract type was the most influential feature in the model-based analysis, followed by tenure and internet service type.

Permutation importance also identified Contract and tenure as the two strongest predictors based on their impact on validation ROC-AUC.

*Note: Feature importance indicates predictive contribution within the model and does not establish a causal relationship with customer churn. Correlated features may share predictive information.*

## Interactive Web Application

An interactive web application was developed using Streamlit to make the trained machine learning model accessible through a user-friendly interface.

Users can enter customer information and obtain individual churn predictions without writing Python code.

### 1. Application Interface

The application provides structured input sections for customer demographics, subscribed services, account information, and billing details.

![Streamlit Application Interface](images/app_main.png)

### 2. Prediction Results

The prediction interface displays:

- Estimated churn probability.
- Classification threshold.
- Customer risk category.
- Visual probability gauge.
- Predicted outcome: Likely to Churn or Likely to Stay.

![Streamlit Prediction Results](images/app_prediction.png)

### Application Features

- **Interactive customer inputs:** Collects 19 customer attributes required by the trained model.
- **Dynamic service selections:** Automatically adjusts dependent service fields based on phone and internet subscriptions.
- **Churn probability estimation:** Calculates the probability of customer churn using the trained Gradient Boosting model.
- **Classification threshold:** Applies the optimized 0.35 threshold to determine the predicted outcome.
- **Risk categorization:** Groups predicted probabilities into Low (below 20%), Moderate (20% to below 50%), and High (50% or above) risk categories.
- **Visual probability gauge:** Presents the estimated churn probability graphically.
- **CSV report download:** Allows users to download customer information, predicted probability, classification threshold, predicted outcome, and risk category.

*Note: Risk categories are additional presentation labels based on probability ranges. They are not separately trained or statistically validated risk classes.*

## Business Insights

The exploratory analysis and model results suggest several important observations:

- **Contract type:** Month-to-month customers exhibited substantially higher churn than customers with longer-term contracts.
- **Customer tenure:** Contract duration and customer tenure are important indicators of churn risk.
- **Payment method:** Customers using electronic checks showed higher churn compared with customers using automatic payment methods.
- **Internet services:** Fiber-optic customers exhibited higher churn than DSL customers in the dataset.
- **Additional services:** Customers without online security and technical support showed higher churn rates.

### Potential Business Recommendations

Based on these observations, telecommunications companies could consider:

- Offering suitable incentives to encourage month-to-month customers to adopt longer-term contracts.
- Developing retention programs for customers during their early tenure.
- Reviewing service quality and customer satisfaction among fiber-optic subscribers.
- Promoting online security and technical support services.
- Investigating payment-related friction and encouraging convenient automatic payment options.

These recommendations are potential retention strategies derived from observed patterns, not proven causal interventions.

## Installation and Usage

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/kakshay007/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv churn-env
```

Activate the environment:

**macOS / Linux**

```bash
source churn-env/bin/activate
```

**Windows**

```bash
churn-env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Explore the Dataset

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Navigate to:

```text
notebooks/01_data_understanding.ipynb
```

Run the notebook cells sequentially to reproduce the exploratory analysis and model experiments.

### 5. Train the Model

The trained model artifact is not included in the repository. Generate it locally by running:

```bash
python src/train_model.py
```

This script trains and evaluates the models, optimizes the classification threshold, and saves the selected model and threshold to:

```text
models/best_churn_model.joblib
```

### 6. Run an Individual Prediction

```bash
python src/predict.py
```

### 7. Launch the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

## Future Improvements

Potential extensions to this project include:

- Experimenting with advanced classification algorithms and hyperparameter tuning.
- Applying cross-validation for more robust model evaluation.
- Exploring techniques to address class imbalance.
- Investigating model explainability using SHAP or similar techniques.
- Adding batch prediction for multiple customer records.
- Deploying the application to a cloud hosting platform.
- Monitoring model performance and data drift over time.

## Dataset Source and Acknowledgements

This project uses the **Telco Customer Churn dataset** published in IBM's GitHub repository.

- **Publisher:** IBM
- **Source Repository:** https://github.com/IBM/telco-customer-churn-on-icp4d
- **Dataset File:** `data/Telco-Customer-Churn.csv`
- **Direct Download:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

The dataset was downloaded directly from IBM's public repository and used for educational and machine learning experimentation purposes.

Credit goes to IBM for providing the sample dataset and associated learning resources.

## Project Status

**Status: End-to-end machine learning project with an interactive local web application completed.**

The project includes data analysis, model development, evaluation, threshold optimization, feature importance analysis, and an interactive Streamlit prediction interface.

## Author

**Akshay Kumar**

GitHub: https://github.com/kakshay007