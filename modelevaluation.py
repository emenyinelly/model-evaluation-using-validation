# Checkpoint 6: Model Evaluation with Train/Test Split and Cross-Validation
# Using Iris dataset

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Set plot style
plt.style.use('seaborn-v0_8')

# ============================
# 1. Load and prepare the data
# ============================
iris = load_iris()

X = iris.data        # Features
y = iris.target      # Target

# Create DataFrame for better understanding
df = pd.DataFrame(data=X, columns=iris.feature_names)
df['species'] = iris.target_names[y]

print("=== Dataset Overview ===")
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Classes: {iris.target_names}")
print("\nClass distribution:")
print(df['species'].value_counts())

# ============================
# 2. Split the data (80% train, 20% test)
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.20, 
    random_state=42,
    stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# ============================
# 3. Train a model
# ============================
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

print("\nKNN model (k=5) trained successfully.")

# ============================
# 4. Evaluate on Test Set
# ============================
y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*50)
print("4. TEST SET EVALUATION")
print("="*50)
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Visualize Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title('Confusion Matrix - Test Set')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# ============================
# 5. Cross-Validation (5-fold)
# ============================
cv_scores = cross_val_score(knn, X, y, cv=5, scoring='accuracy')

print("\n" + "="*50)
print("5. CROSS-VALIDATION (5 folds)")
print("="*50)
print(f"CV Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")
print(f"Min Accuracy: {cv_scores.min():.4f}")
print(f"Max Accuracy: {cv_scores.max():.4f}")

# ============================
# Comparison & Interpretation
# ============================
print("\n" + "="*60)
print("FINAL INTERPRETATION")
print("="*60)
print("• Single Train/Test Split Accuracy  :", f"{accuracy:.4f}")
print("• 5-Fold Cross-Validation Accuracy :", f"{cv_scores.mean():.4f}")
print("\nConclusion:")
print("The model shows very high and stable performance on the Iris dataset.")
print("Cross-validation gives a more reliable estimate of model performance")
print("because it tests the model on multiple different splits of the data.")