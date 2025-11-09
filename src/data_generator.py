import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

def generate_synthetic_data(n_samples=10000, random_state=42):
    """
    Generate synthetic dataset for patient readmission prediction.

    Parameters:
    n_samples (int): Number of samples to generate
    random_state (int): Random state for reproducibility

    Returns:
    pd.DataFrame: Synthetic dataset
    """
    # Define features based on typical healthcare data
    features = [
        'age', 'gender', 'length_of_stay', 'number_of_diagnoses',
        'number_of_procedures', 'diabetes', 'hypertension', 'heart_disease',
        'chronic_kidney_disease', 'insurance_type', 'admission_type'
    ]

    # Generate synthetic data using make_classification
    X, y = make_classification(
        n_samples=n_samples,
        n_features=len(features),
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=random_state
    )

    # Create DataFrame
    df = pd.DataFrame(X, columns=features)

    # Transform features to more realistic ranges
    df['age'] = (df['age'] * 30 + 50).astype(int)  # Age between 20-80
    df['gender'] = (df['gender'] > 0).astype(int)  # 0: Female, 1: Male
    df['length_of_stay'] = (df['length_of_stay'] * 10 + 5).astype(int)  # LOS 5-15 days
    df['number_of_diagnoses'] = (df['number_of_diagnoses'] * 5 + 1).astype(int)
    df['number_of_procedures'] = (df['number_of_procedures'] * 3 + 0).astype(int)
    df['diabetes'] = (df['diabetes'] > 0).astype(int)
    df['hypertension'] = (df['hypertension'] > 0).astype(int)
    df['heart_disease'] = (df['heart_disease'] > 0).astype(int)
    df['chronic_kidney_disease'] = (df['chronic_kidney_disease'] > 0).astype(int)
    df['insurance_type'] = np.random.choice([0, 1, 2], size=n_samples)  # 0: Private, 1: Medicare, 2: Medicaid
    df['admission_type'] = np.random.choice([0, 1, 2], size=n_samples)  # 0: Emergency, 1: Elective, 2: Urgent

    # Add target variable
    df['readmitted_within_30_days'] = y

    return df

if __name__ == "__main__":
    # Generate and save synthetic data
    data = generate_synthetic_data()
    data.to_csv('data/synthetic_patient_data.csv', index=False)
    print("Synthetic dataset generated and saved to data/synthetic_patient_data.csv")
    print(f"Dataset shape: {data.shape}")
    print(f"Readmission rate: {data['readmitted_within_30_days'].mean():.2%}")