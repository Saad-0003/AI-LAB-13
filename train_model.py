"""Train, compare and export an Iris classifier using disjoint data splits."""
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
FEATURES = [
    {"name": "sepal length (cm)", "key": "sepal_length", "label": "Sepal length", "min": 4.0, "max": 8.0},
    {"name": "sepal width (cm)", "key": "sepal_width", "label": "Sepal width", "min": 2.0, "max": 4.5},
    {"name": "petal length (cm)", "key": "petal_length", "label": "Petal length", "min": 1.0, "max": 7.0},
    {"name": "petal width (cm)", "key": "petal_width", "label": "Petal width", "min": 0.1, "max": 2.5},
]


def main():
    iris = load_iris(as_frame=True)
    names = [f["name"] for f in FEATURES]
    X, y = iris.data[names], iris.target
    labels = {i: str(name) for i, name in enumerate(iris.target_names)}
    # Reserve held-out test rows FIRST, then split remaining rows 75/25.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=SEED, stratify=y_dev
    )
    assert not (set(X_train.index) & set(X_val.index))
    assert not (set(X_train.index) & set(X_test.index))
    assert not (set(X_val.index) & set(X_test.index))
    candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }
    scores = {}
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        scores[name] = float(accuracy_score(y_val, estimator.predict(X_val)))
    # A tie favors the tree for its simpler threshold-based explanations.
    selected = max(scores, key=lambda name: (scores[name], name == "Decision Tree"))
    estimator = candidates[selected]
    # Keep the exact validation-selected fitted estimator; evaluate it once on test.
    predictions = estimator.predict(X_test)
    test_score = float(accuracy_score(y_test, predictions))
    examples = []
    for class_id in (0, 2):
        row_id = y_test[y_test == class_id].index[0]
        values = X_test.loc[row_id].tolist()
        examples.append({
            "row": int(row_id), "values": values, "known": labels[class_id],
            "prediction": labels[int(predictions[X_test.index.get_loc(row_id)])],
        })
    report = {
        "seed": SEED, "metric": "accuracy", "rows": len(X),
        "class_counts": {labels[int(k)]: int(v) for k, v in y.value_counts().sort_index().items()},
        "missing": {k: int(v) for k, v in X.isna().sum().items()},
        "target_missing": int(y.isna().sum()),
        "splits": {name: {"size": len(target), "class_counts": {labels[int(k)]: int(v) for k, v in target.value_counts().sort_index().items()}}
                   for name, target in [("train", y_train), ("validation", y_val), ("test", y_test)]},
        "training_ranges": {name: [float(X_train[name].min()), float(X_train[name].max())] for name in names},
        "validation_scores": scores, "selected": selected, "test_score": test_score,
        "test_correct": int(sum(predictions == y_test.to_numpy())),
        "test_confusion_matrix": confusion_matrix(y_test, predictions, labels=list(labels)).tolist(),
        "misclassifications": [{"row": int(i), "values": X_test.loc[i].tolist(), "actual": labels[int(actual)], "prediction": labels[int(pred)]}
                               for i, actual, pred in zip(X_test.index, y_test, predictions) if actual != pred],
        "examples": examples,
    }
    out = ROOT / "model"
    out.mkdir(exist_ok=True)
    joblib.dump({"model": estimator, "features": FEATURES, "feature_order": names,
                 "labels": labels, "model_name": selected, "report": report}, out / "model.joblib")
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved model/model.joblib and model/evaluation.json")


if __name__ == "__main__":
    main()
