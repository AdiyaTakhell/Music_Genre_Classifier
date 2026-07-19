import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CSV_PATH = "features.csv"


try:
    features_df = pd.read_csv(CSV_PATH)
    print("Dataset loaded successfully!")

    X = features_df.drop("genre_label", axis=1)
    y = features_df["genre_label"]

    print("\n--- Label Encoding Verification ---")

    if np.issubdtype(y.dtype, np.integer):
        print("Labels are already numerically encoded. No action needed.")
    else:
        print("Labels are not numerical. Applying LabelEncoder.")

    print("\n--- Splitting Data into Training and Testing Sets ---")

    # Stratification preserves the genre distribution across both datasets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    # Fit the scaler only on training data to prevent test-data leakage.
    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nFeatures have been scaled.")

    print("\n--- Training Logistic Regression Model ---")

    log_reg = LogisticRegression(
        max_iter=1000
    ).fit(
        X_train_scaled,
        y_train,
    )

    print("Logistic Regression model trained successfully!")

    print("\n--- Training Support Vector Machine (SVM) Model ---")

    svm_model = SVC(
        probability=True,
        random_state=42,
    ).fit(
        X_train_scaled,
        y_train,
    )

    print("Support Vector Machine model trained successfully!")

    print("\n--- Training Random Forest Classifier Model ---")

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    ).fit(
        X_train_scaled,
        y_train,
    )

    print("Random Forest Classifier model trained successfully!")

    print("\n--- Evaluating Models on the Test Set ---")

    y_pred_log_reg = log_reg.predict(X_test_scaled)
    accuracy_log_reg = accuracy_score(
        y_test,
        y_pred_log_reg,
    )

    print(
        f"Logistic Regression Accuracy: "
        f"{accuracy_log_reg * 100:.2f}%"
    )

    y_pred_svm = svm_model.predict(X_test_scaled)
    accuracy_svm = accuracy_score(
        y_test,
        y_pred_svm,
    )

    print(
        f"Support Vector Machine Accuracy: "
        f"{accuracy_svm * 100:.2f}%"
    )

    accuracy_rf = rf_model.score(
        X_test_scaled,
        y_test,
    )

    print(
        f"Random Forest Classifier Accuracy: "
        f"{accuracy_rf * 100:.2f}%"
    )

    print("\n--- Saving Models and Scaler to Disk ---")

    joblib.dump(
        scaler,
        "scaler.joblib",
    )
    joblib.dump(
        log_reg,
        "logistic_regression_model.joblib",
    )
    joblib.dump(
        svm_model,
        "svm_model.joblib",
    )
    joblib.dump(
        rf_model,
        "random_forest_model.joblib",
    )

    print("Scaler and models have been successfully saved to disk.")
    print("The following files have been created in your project directory:")
    print("- scaler.joblib")
    print("- logistic_regression_model.joblib")
    print("- svm_model.joblib")
    print("- random_forest_model.joblib")

except FileNotFoundError:
    print(f"Error: The file at '{CSV_PATH}' was not found.")
    print("Please ensure 'features.csv' is in the same directory.")

except Exception as e:
    print(f"An error occurred: {e}")