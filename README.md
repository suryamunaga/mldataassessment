# Phishing Website Detection using Machine Learning

This project aims to detect phishing websites using various machine learning algorithms. The notebook covers data loading, exploratory data analysis, preprocessing, model training, hyperparameter tuning, evaluation, and visualization. Finally, it generates a Streamlit application for deployment.

## Project Structure

- `Training Dataset.arff`: The dataset used for training and testing the models.
- `phishing_website_detection.ipynb`: The Google Colab notebook containing the entire ML pipeline.
- `app.py`: The Streamlit application for predicting phishing websites.
- `requirements.txt`: Python dependencies for the Streamlit application.
- `best_phishing_model.pkl`: The best performing machine learning model saved as a pickle file.
- `scaler.pkl`: (Optional) The StandardScaler fitted on the training data, saved as a pickle file, if used by the best model.
- `label_encoder.pkl`: (Optional) Label encoders used for categorical features, saved as a pickle file, if used.

## How to Run the Streamlit Application Locally

1.  **Clone this repository** (or download the files):
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit app**:
    ```bash
    streamlit run app.py
    ```

    This will open the application in your web browser. You can then either manually enter website features or upload a CSV file to get predictions.

## Machine Learning Models Used:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- AdaBoost
- XGBoost
- LightGBM
- CatBoost
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes

Each model is trained with hyperparameter tuning using `RandomizedSearchCV` and `StratifiedKFold` cross-validation.

## Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Cross Validation Score
- Confusion Matrix

## Contact

For any questions or issues, please contact [Your Name/Email/GitHub Profile].
