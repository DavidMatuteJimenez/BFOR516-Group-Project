
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from US_Election import FILE, clean_data


def main():
    # Load and clean the dataset
    df = clean_data(FILE)

    # Create the target variable
    # 0 = Republican, 1 = Democrat
    dem_votes = "2020 Democrat vote raw"
    rep_votes = "2020 Republican vote raw"

    # Remove tied counties if any exist
    df = df[df[dem_votes] != df[rep_votes]].copy()

    y = (df[dem_votes] > df[rep_votes]).astype(int)

    # Select socioeconomic and demographic features
    # Exclude county, state, and election results
    feature_cols = [
        col for col in df.columns
        if col not in ("county", "state")
        and not col.startswith("2020 ")
    ]

    X = df[feature_cols].copy()

    if X.isna().any().any():
        raise ValueError("Missing values remain in the input features.")

    print("\nLogistic Regression")
    print(f"Total counties: {len(df)}")
    print(f"Input features: {X.shape[1]}")
    print(f"Republican counties: {(y == 0).sum()}")
    print(f"Democratic counties: {(y == 1).sum()}")

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"\nTraining counties: {len(X_train)}")
    print(f"Testing counties: {len(X_test)}")

    # Build Logistic Regression model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    macro_f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\nModel Evaluation")
    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"F1-score:       {f1:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"ROC-AUC:        {roc_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\nConfusion Matrix")
    print("                     Pred Rep   Pred Dem")
    print(f"Actual Republican    {cm[0, 0]:<10} {cm[0, 1]}")
    print(f"Actual Democrat      {cm[1, 0]:<10} {cm[1, 1]}")

    # Examine model coefficients
    coefficients = pd.Series(
        model.named_steps["logistic_regression"].coef_[0],
        index=feature_cols
    ).sort_values()

    print("\nTop 5 Features Associated with Republican Wins")
    print(coefficients.head(5).round(4).to_string())

    print("\nTop 5 Features Associated with Democratic Wins")
    print(
        coefficients.tail(5)
        .sort_values(ascending=False)
        .round(4)
        .to_string()
    )

    # ----------------------------------------
    # Visualization 1: Confusion Matrix
    # ----------------------------------------

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Republican", "Democratic"],
        yticklabels=["Republican", "Democratic"],
        annot_kws={"size": 16},
        linewidths=0.5,
        linecolor="white"
    )

    plt.title(
        "Logistic Regression Confusion Matrix",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()

    # ----------------------------------------
    # Visualization 2: Feature Coefficients
    # ----------------------------------------

    # Select the five most negative and
    # five most positive coefficients
    top_features = pd.concat([
        coefficients.head(5),
        coefficients.tail(5)
    ]).sort_values()

    # Red = Republican association
    # Blue = Democratic association
    colors = [
        "#C44E52" if value < 0 else "#4C72B0"
        for value in top_features
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.barh(
        top_features.index,
        top_features.values,
        color=colors
    )

    # Display coefficient values
    for bar, value in zip(bars, top_features.values):
        ax.text(
            value + (0.04 if value >= 0 else -0.04),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=10
        )

    # Add reference line at zero
    ax.axvline(0, color="black", linewidth=1)

    # Set axis limits with room for coefficient labels
    limit = max(abs(top_features)) + 0.35
    ax.set_xlim(-limit, limit)

    ax.set_title(
        "Logistic Regression - Top Feature Coefficients",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Standardized Coefficient", fontsize=12)

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    # Add legend
    ax.legend(
        handles=[
            Patch(
                color="#C44E52",
                label="Republican Association"
            ),
            Patch(
                color="#4C72B0",
                label="Democratic Association"
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2
    )

    plt.tight_layout()

    # Display both visualizations
    plt.show()


if __name__ == "__main__":
    main()
