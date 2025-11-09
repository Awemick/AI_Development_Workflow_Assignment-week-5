import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data(filepath):
    """
    Load the synthetic patient data.

    Parameters:
    filepath (str): Path to the CSV file

    Returns:
    pd.DataFrame: Loaded dataset
    """
    return pd.read_csv(filepath)

def preprocess_data(df):
    """
    Preprocess the patient readmission data.

    This function handles:
    - Missing value imputation
    - Feature scaling for numerical features
    - One-hot encoding for categorical features
    - Feature engineering

    Parameters:
    df (pd.DataFrame): Input dataset

    Returns:
    tuple: (X_preprocessed, y, preprocessor)
    """
    # Separate features and target
    X = df.drop('readmitted_within_30_days', axis=1)
    y = df['readmitted_within_30_days']

    # Identify numerical and categorical columns
    numerical_features = ['age', 'length_of_stay', 'number_of_diagnoses', 'number_of_procedures']
    categorical_features = ['gender', 'diabetes', 'hypertension', 'heart_disease',
                           'chronic_kidney_disease', 'insurance_type', 'admission_type']

    # Create preprocessing pipeline
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first'))
    ])

    preprocessor = ColumnTransformer([
        ('numerical', numerical_pipeline, numerical_features),
        ('categorical', categorical_pipeline, categorical_features)
    ])

    # Fit and transform the data
    X_preprocessed = preprocessor.fit_transform(X)

    return X_preprocessed, y, preprocessor

def split_data(X, y, test_size=0.2, val_size=0.2, random_state=42):
    """
    Split data into training, validation, and test sets.

    Parameters:
    X (array-like): Features
    y (array-like): Target
    test_size (float): Proportion of test set
    val_size (float): Proportion of validation set
    random_state (int): Random state for reproducibility

    Returns:
    tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Second split: separate validation set from remaining data
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test

def feature_engineering(df):
    """
    Perform feature engineering on the dataset.

    Parameters:
    df (pd.DataFrame): Input dataset

    Returns:
    pd.DataFrame: Dataset with engineered features
    """
    df_engineered = df.copy()

    # Create comorbidity score
    comorbidity_cols = ['diabetes', 'hypertension', 'heart_disease', 'chronic_kidney_disease']
    df_engineered['comorbidity_score'] = df_engineered[comorbidity_cols].sum(axis=1)

    # Create age groups
    df_engineered['age_group'] = pd.cut(df_engineered['age'],
                                       bins=[0, 40, 60, 80, 100],
                                       labels=['young', 'middle', 'senior', 'elderly'])

    # Create length of stay categories
    df_engineered['los_category'] = pd.cut(df_engineered['length_of_stay'],
                                          bins=[0, 3, 7, 14, float('inf')],
                                          labels=['short', 'medium', 'long', 'very_long'])

    return df_engineered

if __name__ == "__main__":
    # Load and preprocess data
    data = load_data('data/synthetic_patient_data.csv')
    print("Original data shape:", data.shape)

    # Feature engineering
    data_engineered = feature_engineering(data)
    print("Data shape after feature engineering:", data_engineered.shape)

    # Preprocessing
    X_preprocessed, y, preprocessor = preprocess_data(data_engineered)
    print("Preprocessed data shape:", X_preprocessed.shape)

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_preprocessed, y)
    print(f"Train set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")

    # Save preprocessor for later use
    import joblib
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    print("Preprocessor saved to models/preprocessor.pkl")