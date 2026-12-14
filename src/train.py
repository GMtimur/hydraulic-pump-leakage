"""Обучение, разделение по группам, оценка и сохранение модели."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from src.download_data import ROOT
from src.preprocessing import FEATURES, LABELS, RATES, SEED, features, groups_from, load_data, split_folds

RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "random_forest.joblib"


def split_data(x, profile):
    groups = groups_from(profile)
    train_pos, test_pos = next(split_folds(x, profile.leak, groups))
    train, test = x.iloc[train_pos], x.iloc[test_pos]
    if not set(groups.loc[train.index]).isdisjoint(groups.loc[test.index]):
        raise ValueError("Разбиение содержит общую группу")
    if not train.merge(test, on=FEATURES).empty:
        raise ValueError("Разбиение содержит одинаковые входы")
    return train, test, groups


def fit(train, y, groups):
    folds = list(split_folds(train, y, groups, n_splits=4))
    methods = [
        ("Dummy", DummyClassifier(strategy="most_frequent"), {}),
        ("Tree", DecisionTreeClassifier(random_state=SEED),
         {"max_depth": [3, 5, 8], "min_samples_leaf": [2, 8]}),
        ("Forest", RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=2),
         {"max_depth": [5, 10, None], "min_samples_leaf": [2, 8]}),
    ]
    models, rows = {}, []
    for name, model, grid in methods:
        cv = GridSearchCV(model, grid, scoring="f1_macro", cv=folds, error_score="raise")
        cv.fit(train, y)
        models[name] = cv.best_estimator_
        r = cv.cv_results_
        for i, params in enumerate(r["params"]):
            rows.append({
                "model": name, "best": cv.best_index_ == i, "params": json.dumps(params),
                "mean": r["mean_test_score"][i], "std": r["std_test_score"][i],
                **{f"fold_{k+1}": r[f"split{k}_test_score"][i] for k in range(len(folds))},
            })
    return models, pd.DataFrame(rows)


def evaluate(models, cv, test, truth):
    predictions = truth.to_frame("actual")
    metrics, per_class = [], []
    for name, model in models.items():
        pred = model.predict(test)
        predictions[name] = pred
        report = classification_report(truth, pred, labels=list(LABELS), output_dict=True, zero_division=0)
        scores = report["macro avg"]
        best = cv[(cv.model == name) & cv.best].iloc[0]
        metrics.append({"model": name, "accuracy": accuracy_score(truth, pred),
                        "precision_macro": scores["precision"], "recall_macro": scores["recall"],
                        "f1_macro": scores["f1-score"], "f1_weighted": report["weighted avg"]["f1-score"],
                        "cv_mean": best["mean"], "cv_std": best["std"]})
        per_class.extend({"model": name, "class_id": c, "class_name": LABELS[c], **report[str(c)]}
                         for c in LABELS)
        matrix = confusion_matrix(truth, pred, labels=list(LABELS))
        pd.DataFrame(matrix, index=list(LABELS), columns=list(LABELS)).to_csv(
            RESULTS / f"confusion_{name}.csv", index_label="actual")
    predictions["probability_max"] = models["Forest"].predict_proba(test).max(axis=1)
    predictions.to_csv(RESULTS / "predictions.csv")
    pd.DataFrame(per_class).to_csv(RESULTS / "per_class.csv", index=False)
    metrics = pd.DataFrame(metrics).set_index("model")
    metrics.to_csv(RESULTS / "metrics.csv")
    return metrics, predictions


def raw_example(signals, cycle):
    data = {}
    for sensor, rate in RATES.items():
        n = rate * 60
        data[sensor] = np.pad(signals[sensor][cycle-1], (0, 6000-n), constant_values=np.nan)
    return pd.DataFrame(data)


def experiment(signals, profile):
    x = features(signals, profile.index)
    stable = profile[profile.unstable == 0]
    train, test, groups = split_data(x.loc[stable.index], stable)
    y = profile.leak
    RESULTS.mkdir(exist_ok=True)
    split = pd.DataFrame({"group": groups_from(profile), "partition": "unstable", "cv_fold": 0})
    split.loc[stable.index, "partition"] = "gap"
    split.loc[train.index, "partition"] = "train"
    split.loc[test.index, "partition"] = "test"
    for fold, (_, val) in enumerate(split_folds(train, y.loc[train.index], groups.loc[train.index], 4), 1):
        split.loc[train.index[val], "cv_fold"] = fold
    split.join(profile).to_csv(RESULTS / "split.csv")
    train.describe().T.to_csv(RESULTS / "train_stats.csv")
    train.corr(method="spearman").to_csv(RESULTS / "spearman.csv")
    models, cv = fit(train, y.loc[train.index], groups.loc[train.index])
    cv.to_csv(RESULTS / "cv.csv", index=False)
    oof = []
    for fold, (a, b) in enumerate(split_folds(train, y.loc[train.index], groups.loc[train.index], 4), 1):
        forest_fold = clone(models["Forest"]).fit(train.iloc[a], y.loc[train.index[a]])
        validation = train.iloc[b]
        oof.append(pd.DataFrame({"fold": fold, "actual": y.loc[validation.index],
                                 "Forest": forest_fold.predict(validation)}, index=validation.index))
    pd.concat(oof).sort_index().to_csv(RESULTS / "cv_predictions.csv")
    metrics, predictions = evaluate(models, cv, test, y.loc[test.index])
    forest = models["Forest"]
    importance = pd.Series(forest.feature_importances_, index=FEATURES, name="importance")
    importance.sort_values(ascending=False).to_csv(RESULTS / "importance.csv", index_label="feature")
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": forest, "features": FEATURES, "rates": RATES,
                 "classes": LABELS, "sklearn": sklearn.__version__, "seed": SEED}, MODEL, compress=3)
    path = ROOT / "examples"
    path.mkdir(exist_ok=True)
    example = raw_example(signals, int(test.index[0]))
    example.to_csv(path / "valid.csv", index=False)
    example.drop(columns="FS1").to_csv(path / "missing_sensor.csv", index=False)
    example.iloc[:5999].to_csv(path / "short.csv", index=False)
    example.assign(PS1=example.PS1.mask(example.index == 17)).to_csv(
        path / "missing_value.csv", index=False)
    return x, metrics, predictions


def main():
    from src.plots import make_plots
    signals, profile = load_data()
    x, metrics, predictions = experiment(signals, profile)
    make_plots(signals, profile, x, metrics)
    print(metrics.round(4))
    print(predictions.head())


if __name__ == "__main__":
    main()
