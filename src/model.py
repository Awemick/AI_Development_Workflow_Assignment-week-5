import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def load_preprocessed_data():
    """
    Load preprocessed data splits.

    Returns:
    tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # Load data from preprocessing script
    from preprocessing import load_data, preprocess_data, split_data, feature_engineering

    data = load_data('data/synthetic_patient_data.csv')
    data_engineered = feature_engineering(data)
    X_preprocessed, y, _ = preprocess_data(data_engineered)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_preprocessed, y)

    return X_train, X_val, X_test, y_train, y_val, y_test

def train_random_forest(X_train, y_train, X_val, y_val):
    """
    Train a Random Forest model with hyperparameter tuning.

    Parameters:
    X_train (array-like): Training features
    y_train (array-like): Training target
    X_val (array-like): Validation features
    y_val (array-like): Validation target

    Returns:
    RandomForestClassifier: Trained model
    """
    # Define hyperparameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    # Initialize Random Forest
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')

    # Perform grid search
    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation F1 score: {grid_search.best_score_:.3f}")

    # Evaluate on validation set
    best_model = grid_search.best_estimator_
    val_predictions = best_model.predict(X_val)
    val_f1 = f1_score(y_val, val_predictions)
    print(f"Validation F1 score: {val_f1:.3f}")

    return best_model

def train_logistic_regression(X_train, y_train, X_val, y_val):
    """
    Train a Logistic Regression model with hyperparameter tuning.

    Parameters:
    X_train (array-like): Training features
    y_train (array-like): Training target
    X_val (array-like): Validation features
    y_val (array-like): Validation target

    Returns:
    LogisticRegression: Trained model
    """
    # Define hyperparameter grid
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear']
    }

    # Initialize Logistic Regression
    lr = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)

    # Perform grid search
    grid_search = GridSearchCV(lr, param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation F1 score: {grid_search.best_score_:.3f}")

    # Evaluate on validation set
    best_model = grid_search.best_estimator_
    val_predictions = best_model.predict(X_val)
    val_f1 = f1_score(y_val, val_predictions)
    print(f"Validation F1 score: {val_f1:.3f}")

    return best_model

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate the trained model on test data.

    Parameters:
    model: Trained model
    X_test (array-like): Test features
    y_test (array-like): Test target
    model_name (str): Name of the model for reporting

    Returns:
    dict: Evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }

    print(f"\n{model_name} Test Results:")
    print("-" * 40)
    for metric, value in metrics.items():
        print(f"{metric.capitalize()}: {value:.3f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")

    # Classification report
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    return metrics

def plot_feature_importance(model, feature_names, model_name):
    """
    Plot feature importance for tree-based models.

    Parameters:
    model: Trained model
    feature_names (list): List of feature names
    model_name (str): Name of the model
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importances - {model_name}")
        plt.bar(range(len(importances)), importances[indices])
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
        plt.tight_layout()
        plt.savefig(f'models/{model_name.lower().replace(" ", "_")}_feature_importance.png')
        plt.close()

def save_model(model, filename):
    """
    Save the trained model to disk.

    Parameters:
    model: Trained model
    filename (str): Filename to save the model
    """
    joblib.dump(model, f'models/{filename}')
    print(f"Model saved to models/{filename}")

if __name__ == "__main__":
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = load_preprocessed_data()

    # Train models
    print("Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train, X_val, y_val)

    print("\nTraining Logistic Regression...")
    lr_model = train_logistic_regression(X_train, y_train, X_val, y_val)

    # Evaluate models
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    lr_metrics = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")

    # Save best model (Random Forest in this case)
    save_model(rf_model, 'best_model.pkl')

    # Plot feature importance for Random Forest
    # Simplified feature names for demonstration
    feature_names = ['age', 'length_of_stay', 'num_diagnoses', 'num_procedures'] + \
                   [f'encoded_feature_{i}' for i in range(X_train.shape[1] - 4)]

    plot_feature_importance(rf_model, feature_names, "Random Forest")