
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess import load_and_clean_data
from features import extract_features
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import pickle

# ============ FUNCTION 1: Split Data ============
def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test

# ============ FUNCTION 2: Train Logistic Regression ============
def train_logistic_regression(X_train, X_test, y_train, y_test, le):
    print("\n===== LOGISTIC REGRESSION =====")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    return model, accuracy

# ============ FUNCTION 3: Train SVM ============
def train_svm(X_train, X_test, y_train, y_test, le):
    print("\n===== SVM (Support Vector Machine) =====")
    model = SVC(kernel='linear', probability=True)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    return model, accuracy

# ============ FUNCTION 4: Compare and Save Best ============
def save_best_model(lr_model, lr_acc, svm_model, svm_acc):
    print("\n===== MODEL COMPARISON =====")
    print(f"Logistic Regression Accuracy: {lr_acc * 100:.2f}%")
    print(f"SVM Accuracy:                 {svm_acc * 100:.2f}%")

    if svm_acc > lr_acc:
        best_model = svm_model
        print("\nWinner: SVM 🏆 — Saving SVM as best model!")
    else:
        best_model = lr_model
        print("\nWinner: Logistic Regression 🏆 — Saving LR as best model!")

    with open('data/model.pkl', 'wb') as f:
        pickle.dump(best_model, f)

    print("Best model saved to data/model.pkl!")

# ============ RUN ============
if __name__ == "__main__":
    filepath = r"data\Resume.csv\Resume.csv"

    print("Step 1: Loading and cleaning data...")
    df = load_and_clean_data(filepath)

    print("Step 2: Extracting features...")
    X, y, tfidf, le = extract_features(df)

    print("Step 3: Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Step 4: Training Logistic Regression...")
    lr_model, lr_acc = train_logistic_regression(X_train, X_test, y_train, y_test, le)

    print("Step 5: Training SVM ..")
    svm_model, svm_acc = train_svm(X_train, X_test, y_train, y_test, le)

    print("Step 6: Comparing and saving best model...")
    save_best_model(lr_model, lr_acc, svm_model, svm_acc)

    print("\nAll done!")