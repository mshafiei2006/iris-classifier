import argparse
import os

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


def parse_args():
    parser = argparse.ArgumentParser(description="Train an Iris decision-tree classifier.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of test data.")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for splitting and model.")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load data
    iris = load_iris()
    X = iris.data
    y = iris.target

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    # 3. Model training
    model = DecisionTreeClassifier(random_state=args.random_state)
    model.fit(X_train, y_train)

    # 4. Evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Test size: {args.test_size}")
    print(f"Random state: {args.random_state}")
    print(f"Accuracy: {accuracy:.3f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:\n")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # 5. Save confusion-matrix figure
    outputs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = range(len(iris.target_names))
    plt.xticks(tick_marks, iris.target_names, rotation=45)
    plt.yticks(tick_marks, iris.target_names)

    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()

    output_path = os.path.join(outputs_dir, "confusion_matrix.png")
    plt.savefig(output_path)
    print(f"\nSaved confusion matrix figure to: {output_path}")


if __name__ == "__main__":
    main()
