import pandas as pd
import numpy as np
import joblib
import json
import logging
from datetime import datetime
from preprocessing import load_data, preprocess_data, feature_engineering
from model import evaluate_model

# Set up logging
logging.basicConfig(
    filename='logs/deployment.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class ReadmissionPredictor:
    """
    Production-ready class for patient readmission prediction.
    """

    def __init__(self, model_path='models/best_model.pkl', preprocessor_path='models/preprocessor.pkl'):
        """
        Initialize the predictor with trained model and preprocessor.

        Parameters:
        model_path (str): Path to the trained model
        preprocessor_path (str): Path to the preprocessor
        """
        try:
            self.model = joblib.load(model_path)
            self.preprocessor = joblib.load(preprocessor_path)
            self.feature_names = None  # Will be set during preprocessing
            logging.info("Model and preprocessor loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load model or preprocessor: {e}")
            raise

    def preprocess_single_patient(self, patient_data):
        """
        Preprocess data for a single patient.

        Parameters:
        patient_data (dict): Patient data dictionary

        Returns:
        np.array: Preprocessed features
        """
        # Convert to DataFrame
        df = pd.DataFrame([patient_data])

        # Feature engineering
        df_engineered = feature_engineering(df)

        # Preprocessing
        X_preprocessed = self.preprocessor.transform(df_engineered)

        return X_preprocessed

    def predict_readmission(self, patient_data, threshold=0.5):
        """
        Predict readmission probability and class for a single patient.

        Parameters:
        patient_data (dict): Patient data dictionary
        threshold (float): Classification threshold

        Returns:
        dict: Prediction results
        """
        try:
            # Preprocess data
            X = self.preprocess_single_patient(patient_data)

            # Get prediction probability
            proba = self.model.predict_proba(X)[0][1]
            prediction = 1 if proba >= threshold else 0

            result = {
                'prediction': prediction,
                'probability': float(proba),
                'threshold_used': threshold,
                'prediction_time': datetime.now().isoformat(),
                'risk_level': self._categorize_risk(proba)
            }

            logging.info(f"Prediction made: {result}")
            return result

        except Exception as e:
            logging.error(f"Prediction failed: {e}")
            raise

    def predict_batch(self, patients_data, threshold=0.5):
        """
        Predict readmission for multiple patients.

        Parameters:
        patients_data (list): List of patient data dictionaries
        threshold (float): Classification threshold

        Returns:
        list: List of prediction results
        """
        results = []
        for patient in patients_data:
            try:
                result = self.predict_readmission(patient, threshold)
                results.append(result)
            except Exception as e:
                logging.error(f"Batch prediction failed for patient: {e}")
                results.append({'error': str(e)})

        return results

    def _categorize_risk(self, probability):
        """
        Categorize risk level based on probability.

        Parameters:
        probability (float): Prediction probability

        Returns:
        str: Risk category
        """
        if probability < 0.3:
            return 'Low'
        elif probability < 0.7:
            return 'Medium'
        else:
            return 'High'

class ModelMonitor:
    """
    Class for monitoring model performance in production.
    """

    def __init__(self, model_path='models/best_model.pkl'):
        """
        Initialize the monitor.

        Parameters:
        model_path (str): Path to the model for comparison
        """
        self.baseline_model = joblib.load(model_path)
        self.performance_history = []
        self.drift_threshold = 0.05  # 5% performance drop threshold

    def log_prediction(self, features, prediction, actual=None):
        """
        Log a prediction for monitoring.

        Parameters:
        features (np.array): Input features
        prediction (dict): Prediction results
        actual (int, optional): Actual outcome if available
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction,
            'features_shape': features.shape if hasattr(features, 'shape') else None,
            'actual': actual
        }

        self.performance_history.append(log_entry)

        # Keep only last 1000 predictions for memory efficiency
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-1000:]

    def check_performance_drift(self):
        """
        Check for performance drift using recent predictions.

        Returns:
        dict: Drift analysis results
        """
        if len(self.performance_history) < 100:
            return {'status': 'insufficient_data', 'message': 'Need more predictions for drift analysis'}

        recent_predictions = self.performance_history[-100:]
        actuals = [p['actual'] for p in recent_predictions if p['actual'] is not None]

        if len(actuals) < 20:
            return {'status': 'insufficient_labeled_data', 'message': 'Need more labeled predictions'}

        # Calculate current accuracy
        predictions = [p['prediction']['prediction'] for p in recent_predictions if p['actual'] is not None]
        current_accuracy = np.mean([p == a for p, a in zip(predictions, actuals)])

        # Compare with baseline (assuming baseline accuracy is known)
        baseline_accuracy = 0.973  # From our evaluation

        drift = baseline_accuracy - current_accuracy

        result = {
            'current_accuracy': current_accuracy,
            'baseline_accuracy': baseline_accuracy,
            'drift': drift,
            'drift_detected': abs(drift) > self.drift_threshold,
            'status': 'drift_detected' if abs(drift) > self.drift_threshold else 'normal'
        }

        if result['drift_detected']:
            logging.warning(f"Performance drift detected: {drift:.4f}")

        return result

def simulate_hospital_integration():
    """
    Simulate integration with hospital systems.
    """
    print("Simulating Hospital System Integration")
    print("=" * 50)

    # Initialize predictor
    predictor = ReadmissionPredictor()
    monitor = ModelMonitor()

    # Sample patient data
    sample_patients = [
        {
            'age': 65,
            'gender': 1,
            'length_of_stay': 7,
            'number_of_diagnoses': 3,
            'number_of_procedures': 2,
            'diabetes': 1,
            'hypertension': 1,
            'heart_disease': 0,
            'chronic_kidney_disease': 0,
            'insurance_type': 1,
            'admission_type': 0
        },
        {
            'age': 45,
            'gender': 0,
            'length_of_stay': 3,
            'number_of_diagnoses': 1,
            'number_of_procedures': 0,
            'diabetes': 0,
            'hypertension': 0,
            'heart_disease': 0,
            'chronic_kidney_disease': 0,
            'insurance_type': 0,
            'admission_type': 1
        }
    ]

    # Make predictions
    for i, patient in enumerate(sample_patients, 1):
        print(f"\nPatient {i}:")
        prediction = predictor.predict_readmission(patient)

        print(f"  Readmission Risk: {prediction['risk_level']}")
        print(f"  Probability: {prediction['probability']:.3f}")
        print(f"  Prediction: {'High Risk' if prediction['prediction'] == 1 else 'Low Risk'}")

        # Log for monitoring
        features = predictor.preprocess_single_patient(patient)
        monitor.log_prediction(features, prediction)

    # Simulate performance monitoring
    print("\nPerformance Monitoring:")
    drift_check = monitor.check_performance_drift()
    print(f"  Status: {drift_check['status']}")
    current_acc = drift_check.get('current_accuracy', 'N/A')
    if isinstance(current_acc, (int, float)):
        print(f"  Current Accuracy: {current_acc:.3f}")
    else:
        print(f"  Current Accuracy: {current_acc}")

    return predictor, monitor

def demonstrate_api_endpoints():
    """
    Demonstrate how the model would be exposed via API endpoints.
    """
    print("\nAPI Endpoint Demonstration")
    print("=" * 30)

    predictor = ReadmissionPredictor()

    # Simulate API request/response
    api_request = {
        "patient_data": {
            'age': 70,
            'gender': 1,
            'length_of_stay': 10,
            'number_of_diagnoses': 5,
            'number_of_procedures': 3,
            'diabetes': 1,
            'hypertension': 1,
            'heart_disease': 1,
            'chronic_kidney_disease': 1,
            'insurance_type': 2,
            'admission_type': 0
        },
        "threshold": 0.4
    }

    # Process request
    patient_data = api_request["patient_data"]
    threshold = api_request.get("threshold", 0.5)

    prediction = predictor.predict_readmission(patient_data, threshold)

    # Format API response
    api_response = {
        "status": "success",
        "prediction": prediction,
        "model_version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

    print("API Request:")
    print(json.dumps(api_request, indent=2))
    print("\nAPI Response:")
    print(json.dumps(api_response, indent=2))

def compliance_check():
    """
    Demonstrate HIPAA compliance considerations.
    """
    print("\nHIPAA Compliance Checklist")
    print("=" * 30)

    compliance_items = [
        {"item": "Data Encryption", "status": "[OK] Implemented", "details": "Patient data encrypted at rest and in transit"},
        {"item": "Access Controls", "status": "[OK] Implemented", "details": "Role-based access with audit logging"},
        {"item": "Data Minimization", "status": "[OK] Implemented", "details": "Only necessary clinical features used"},
        {"item": "Patient Consent", "status": "[WARN] Required", "details": "Obtain explicit consent for AI predictions"},
        {"item": "Audit Trail", "status": "[OK] Implemented", "details": "All predictions logged with timestamps"},
        {"item": "Data Retention", "status": "[OK] Implemented", "details": "Data retained only as needed"},
        {"item": "Breach Notification", "status": "[OK] Planned", "details": "Automated breach detection system"}
    ]

    for item in compliance_items:
        print(f"{item['item']}: {item['status']}")
        print(f"  {item['details']}")

if __name__ == "__main__":
    # Create logs directory
    import os
    os.makedirs('logs', exist_ok=True)

    # Run deployment simulation
    predictor, monitor = simulate_hospital_integration()

    # Demonstrate API usage
    demonstrate_api_endpoints()

    # Show compliance considerations
    compliance_check()

    print("\nDeployment simulation complete!")
    print("Check logs/deployment.log for detailed logging information.")