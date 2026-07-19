import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


GENRE_NAMES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]


def plot_confusion_matrix(cm, labels, title, ax):
    """
    Plot a confusion matrix as a Seaborn heatmap.

    Args:
        cm (np.ndarray):
            Confusion matrix containing true and predicted class counts.

        labels (list):
            Class names displayed on the x-axis and y-axis.

        title (str):
            Title of the confusion matrix.

        ax:
            Matplotlib Axes object on which the heatmap is rendered.

    Returns:
        None
    """
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")


print("--- Model Evaluation Script ---")

try:
    print("\n[1/5] Loading and preparing test data...")

    features_df = pd.read_csv("features.csv")

    X = features_df.drop("genre_label", axis=1)
    y = features_df["genre_label"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    print("\n[2/5] Loading scikit-learn models and scaler...")

    scaler = joblib.load("scaler.joblib")
    log_reg_model = joblib.load("logistic_regression_model.joblib")
    svm_model = joblib.load("svm_model.joblib")
    rf_model = joblib.load("random_forest_model.joblib")

    print("\n[3/5] Loading Keras CNN model...")

    cnn_model = tf.keras.models.load_model(
        "music_genre_cnn.h5",
        compile=False,
    )

    print("\n[4/5] Preparing test data for model predictions...")

    X_test_scaled = scaler.transform(X_test)
    X_test_cnn = np.expand_dims(
        X_test_scaled,
        axis=-1,
    )

    print("\n[5/5] Generating predictions on the test set...")

    y_pred_log_reg = log_reg_model.predict(X_test_scaled)
    y_pred_svm = svm_model.predict(X_test_scaled)
    y_pred_rf = rf_model.predict(X_test_scaled)

    y_pred_cnn_probs = cnn_model.predict(X_test_cnn)
    y_pred_cnn = np.argmax(
        y_pred_cnn_probs,
        axis=1,
    )

    # Compute confusion matrices using identical test data for all models.
    cm_log_reg = confusion_matrix(
        y_test,
        y_pred_log_reg,
    )
    cm_svm = confusion_matrix(
        y_test,
        y_pred_svm,
    )
    cm_rf = confusion_matrix(
        y_test,
        y_pred_rf,
    )
    cm_cnn = confusion_matrix(
        y_test,
        y_pred_cnn,
    )

    print("\nConfusion matrices computed successfully.")

    # Display all model confusion matrices in a single comparison figure.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 12),
    )

    fig.suptitle(
        "Confusion Matrices for All Models",
        fontsize=20,
    )

    plot_confusion_matrix(
        cm_log_reg,
        GENRE_NAMES,
        "Logistic Regression",
        axes[0, 0],
    )

    plot_confusion_matrix(
        cm_svm,
        GENRE_NAMES,
        "Support Vector Machine",
        axes[0, 1],
    )

    plot_confusion_matrix(
        cm_rf,
        GENRE_NAMES,
        "Random Forest",
        axes[1, 0],
    )

    plot_confusion_matrix(
        cm_cnn,
        GENRE_NAMES,
        "Convolutional Neural Network",
        axes[1, 1],
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.show()

except FileNotFoundError as e:
    print(
        f"\nERROR: A required file was not found: "
        f"{e.filename}"
    )
    print(
        "Please ensure all model files "
        "('scaler.joblib', '*.joblib', 'music_genre_cnn.h5') "
        "and 'features.csv' are in the correct directory."
    )

except Exception as e:
    print(f"An unexpected error occurred: {e}")