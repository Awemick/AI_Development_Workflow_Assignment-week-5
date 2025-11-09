import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from model import load_preprocessed_data

def load_model_and_data():
    """
    Load the trained model and test data.

    Returns:
    tuple: (model, X_test, y_test)
    """
    # Load model
    model = joblib.load('models/best_model.pkl')

    # Load test data
    _, _, X_test, _, _, y_test = load_preprocessed_data()

    return model, X_test, y_test

def calculate_advanced_metrics(y_true, y_pred, y_pred_proba):
    """
    Calculate comprehensive evaluation metrics.

    Parameters:
    y_true (array-like): True labels
    y_pred (array-like): Predicted labels
    y_pred_proba (array-like): Predicted probabilities

    Returns:
    dict: Dictionary of evaluation metrics
    """
    metrics = {}

    # Basic classification metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred)
    metrics['recall'] = recall_score(y_true, y_pred)
    metrics['f1_score'] = f1_score(y_true, y_pred)
    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)

    # Additional metrics for healthcare context
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics['specificity'] = tn / (tn + fp)  # True Negative Rate
    metrics['npv'] = tn / (tn + fn)  # Negative Predictive Value
    metrics['fpr'] = fp / (fp + tn)  # False Positive Rate
    metrics['fnr'] = fn / (fn + tp)  # False Negative Rate

    return metrics

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """
    Plot confusion matrix with percentages.

    Parameters:
    y_true (array-like): True labels
    y_pred (array-like): Predicted labels
    title (str): Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum() * 100

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Readmission', 'Readmission'],
                yticklabels=['No Readmission', 'Readmission'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Also save percentage version
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=['No Readmission', 'Readmission'],
                yticklabels=['No Readmission', 'Readmission'])
    plt.title(f"{title} (Percentages)")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix_percent.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve"):
    """
    Plot ROC curve.

    Parameters:
    y_true (array-like): True labels
    y_pred_proba (array-like): Predicted probabilities
    title (str): Plot title
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_precision_recall_curve(y_true, y_pred_proba, title="Precision-Recall Curve"):
    """
    Plot precision-recall curve.

    Parameters:
    y_true (array-like): True labels
    y_pred_proba (array-like): Predicted probabilities
    title (str): Plot title
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2,
             label='Precision-Recall curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

def analyze_prediction_confidence(y_true, y_pred_proba):
    """
    Analyze prediction confidence distribution.

    Parameters:
    y_true (array-like): True labels
    y_pred_proba (array-like): Predicted probabilities
    """
    # Separate probabilities by true class
    proba_class_0 = y_pred_proba[y_true == 0]
    proba_class_1 = y_pred_proba[y_true == 1]

    plt.figure(figsize=(10, 6))
    plt.hist(proba_class_0, alpha=0.7, label='No Readmission', bins=20, density=True)
    plt.hist(proba_class_1, alpha=0.7, label='Readmission', bins=20, density=True)
    plt.xlabel('Predicted Probability of Readmission')
    plt.ylabel('Density')
    plt.title('Prediction Confidence Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/prediction_confidence.png', dpi=300, bbox_inches='tight')
    plt.close()

def simulate_concept_drift_analysis(model, X_test, y_test):
    """
    Simulate concept drift monitoring.

    Parameters:
    model: Trained model
    X_test (array-like): Test features
    y_test (array-like): Test labels
    """
    # Simulate gradual concept drift by adding noise over time
    drift_results = []

    for drift_factor in np.linspace(0, 0.5, 11):
        # Add noise to simulate drift
        X_drifted = X_test + np.random.normal(0, drift_factor, X_test.shape)

        # Evaluate on drifted data
        y_pred_drifted = model.predict(X_drifted)
        accuracy_drifted = accuracy_score(y_test, y_pred_drifted)
        f1_drifted = f1_score(y_test, y_pred_drifted)

        drift_results.append({
            'drift_factor': drift_factor,
            'accuracy': accuracy_drifted,
            'f1_score': f1_drifted
        })

    # Plot drift impact
    drift_df = pd.DataFrame(drift_results)

    plt.figure(figsize=(10, 6))
    plt.plot(drift_df['drift_factor'], drift_df['accuracy'], label='Accuracy', marker='o')
    plt.plot(drift_df['drift_factor'], drift_df['f1_score'], label='F1 Score', marker='s')
    plt.xlabel('Drift Factor (Noise Level)')
    plt.ylabel('Performance Metric')
    plt.title('Model Performance Under Simulated Concept Drift')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/concept_drift_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    return drift_df

def generate_evaluation_report(metrics, classification_rep, drift_analysis):
    """
    Generate a comprehensive evaluation report.

    Parameters:
    metrics (dict): Evaluation metrics
    classification_rep (str): Classification report
    drift_analysis (pd.DataFrame): Concept drift analysis results
    """
    report = f"""
# Patient Readmission Prediction Model Evaluation Report

## Model Performance Metrics

| Metric | Value |
|--------|-------|
| Accuracy | {metrics['accuracy']:.4f} |
| Precision | {metrics['precision']:.4f} |
| Recall | {metrics['recall']:.4f} |
| F1 Score | {metrics['f1_score']:.4f} |
| ROC AUC | {metrics['roc_auc']:.4f} |
| Specificity | {metrics['specificity']:.4f} |
| NPV | {metrics['npv']:.4f} |
| False Positive Rate | {metrics['fpr']:.4f} |
| False Negative Rate | {metrics['fnr']:.4f} |

## Classification Report
```
{classification_rep}
```

## Concept Drift Analysis

The model was tested under simulated concept drift conditions. Performance degradation:
- Initial F1 Score: {drift_analysis['f1_score'].iloc[0]:.4f}
- Final F1 Score (high drift): {drift_analysis['f1_score'].iloc[-1]:.4f}
- Performance drop: {drift_analysis['f1_score'].iloc[0] - drift_analysis['f1_score'].iloc[-1]:.4f}

## Healthcare Context Interpretation

**Clinical Relevance:**
- **High Recall (Sensitivity)**: {metrics['recall']:.1%} of actual readmissions were correctly identified
- **Precision**: {metrics['precision']:.1%} of predicted readmissions were actual readmissions
- **False Negatives**: {metrics['fnr']:.1%} of readmissions were missed (potentially harmful)

**Business Impact:**
- Model could help identify {metrics['recall']:.1%} of patients at risk of readmission
- False positive rate of {metrics['fpr']:.1%} means some patients may receive unnecessary interventions

## Recommendations

1. **Threshold Tuning**: Consider adjusting prediction threshold based on clinical priorities
2. **Monitoring**: Implement regular performance monitoring for concept drift detection
3. **Feature Engineering**: Explore additional clinical features for improved prediction
4. **Ensemble Methods**: Consider model ensembles for improved robustness

## Ethical Considerations

- Ensure model predictions are used to support, not replace, clinical judgment
- Regularly audit for bias in predictions across different patient demographics
- Maintain patient privacy and comply with healthcare regulations (HIPAA)
"""

    with open('models/evaluation_report.md', 'w') as f:
        f.write(report)

    print("Evaluation report saved to models/evaluation_report.md")

if __name__ == "__main__":
    # Load model and data
    model, X_test, y_test = load_model_and_data()

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate comprehensive metrics
    metrics = calculate_advanced_metrics(y_test, y_pred, y_pred_proba)

    # Print metrics
    print("Comprehensive Evaluation Metrics:")
    print("=" * 40)
    for metric, value in metrics.items():
        print(f"{metric.replace('_', ' ').title()}: {value:.4f}")

    # Generate visualizations
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_pred_proba)
    plot_precision_recall_curve(y_test, y_pred_proba)
    analyze_prediction_confidence(y_test, y_pred_proba)

    # Concept drift analysis
    drift_analysis = simulate_concept_drift_analysis(model, X_test, y_test)

    # Generate classification report
    classification_rep = classification_report(y_test, y_pred)

    # Generate comprehensive report
    generate_evaluation_report(metrics, classification_rep, drift_analysis)

    print("\nEvaluation complete. Check the 'models' directory for visualizations and report.")