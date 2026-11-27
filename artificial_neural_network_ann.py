# 1. Load Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("US_Election_dataset_v1.csv")

print("Dataset shape:", df.shape)
print(df.head())


# 2. Data Cleaning and Preparation

import pandas as pd
import sys

from US_Election import clean_data

df = clean_data("US_Election_dataset_v1.csv")

print("Cleaned dataset shape:", df.shape)
print(df.head())


# 3. Create Target Variable

dem_votes = "2020 Democrat vote raw"
rep_votes = "2020 Republican vote raw"

# Remove tied counties
df = df[df[dem_votes] != df[rep_votes]].copy()

# 0 = Republican, 1 = Democrat
df["winner_2020"] = (
    df[dem_votes] > df[rep_votes]
).astype(int)

print(df[[
    "county",
    "state",
    dem_votes,
    rep_votes,
    "winner_2020"
]].head())


# 4. Select Input Features and Target

# Exclude county names, states, and election results
feature_cols = [
    col for col in df.columns
    if col not in ("county", "state", "winner_2020")
    and not col.startswith("2020 ")
]

X = df[feature_cols].copy()
y = df["winner_2020"]

print("Number of input features:", X.shape[1])
print("Number of counties:", X.shape[0])

print(X.head())


# 5. Train-Test Split and Feature Scaling

print("Number of features:", X.shape[1])
print(X.columns.tolist())
print(X.select_dtypes(exclude="number").columns.tolist())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Standardize features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training data:", X_train_scaled.shape)
print("Testing data:", X_test_scaled.shape)


# 6. Balanced Class Weights

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)


# 7. ANN Model Architecture

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Set random seed
tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

# Build the ANN
model = Sequential([
    tf.keras.Input(shape=(X_train_scaled.shape[1],)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

# Compile the ANN
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()


# 8. ANN Model Training

history = model.fit(
    X_train_scaled,
    y_train,
    epochs=20,
    batch_size=32,
    class_weight=class_weights,
    verbose=1
)


# 9. ANN Model Evaluation

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Evaluate testing data
test_loss, test_accuracy = model.evaluate(
    X_test_scaled, y_test, verbose=0
)

# Predict election outcomes
y_prob = model.predict(X_test_scaled).flatten()
y_pred = (y_prob >= 0.5).astype(int)

# Display test results
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Republican", "Democrat"],
    zero_division=0
))


# 10. Confusion Matrix

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Republican", "Democrat"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title("ANN Confusion Matrix - 2020 Election")
plt.show()


# 11. Permutation Feature Importance

from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
import pandas as pd
import matplotlib.pyplot as plt

# Function to evaluate ANN accuracy
def ann_accuracy(model, X, y):
    predictions = (model.predict(X, verbose=0).flatten() >= 0.5).astype(int)
    return accuracy_score(y, predictions)

# Measure feature importance
results = permutation_importance(
    model,
    X_test_scaled,
    y_test,
    scoring=ann_accuracy,
    n_repeats=30,
    random_state=42
)

# Organize results
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": results.importances_mean
}).sort_values("Importance", ascending=False)

print(importance_df.head(10))


# 12. Feature Importance Visualization

importance_df.head(10).sort_values("Importance").plot(
    x="Feature",
    y="Importance",
    kind="barh",
    legend=False,
    figsize=(10, 6)
)

plt.title("Top 10 Important Features - ANN")
plt.xlabel("Decrease in Accuracy")
plt.tight_layout()
plt.show()

# Function to evaluate ANN accuracy
def ann_accuracy(model, X, y):
    predictions = (model.predict(X, verbose=0).flatten() >= 0.5).astype(int)
    return accuracy_score(y, predictions)

# Measure feature importance
results = permutation_importance(
    model,
    X_test_scaled,
    y_test,
    scoring=ann_accuracy,
    n_repeats=30,
    random_state=42
)

# Organize results
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": results.importances_mean
}).sort_values("Importance", ascending=False)

# Display top 10 features
print(importance_df.head(10))

# Plot top 10 features
importance_df.head(10).sort_values("Importance").plot(
    x="Feature",
    y="Importance",
    kind="barh",
    legend=False,
    figsize=(10, 6)
)

plt.title("Top 10 Important Features - ANN")
plt.xlabel("Decrease in Accuracy")
plt.tight_layout()
plt.show()



"""### ANN Feature Importance Results

- NH-White percentage (0.0362): Most important feature, with an accuracy decrease of 3.62 percentage points.
- NH-Black percentage (0.0308): Second strongest predictor.
- Graduate or professional degree (0.0143): Third strongest predictor.
- Hispanic or Latino percentage (0.0133): Fourth strongest predictor.
- Management, business, science, and arts occupations (0.0110): Fifth strongest predictor.

**Interpretation:**
- Racial demographics accounted for three of the four strongest predictors.
- Graduate or professional education demonstrated significant predictive relevance.
- Mean income and population density also contributed to classification performance.
"""

