import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Crop_recommendation.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_FILE = MODELS_DIR / "best_crop_model.joblib"
METRICS_FILE = MODELS_DIR / "evaluation_metrics.json"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def clean_and_filter_iqr(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().drop_duplicates().copy()
    df.columns = [c.strip() for c in df.columns]

    cleaned_chunks = []
    for _, group in df.groupby("label"):
        mask = pd.Series(True, index=group.index)
        for col in FEATURES:
            q1 = group[col].quantile(0.25)
            q3 = group[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 3.0 * iqr
                upper = q3 + 3.0 * iqr
                mask &= group[col].between(lower, upper)
        cleaned_chunks.append(group[mask])

    return pd.concat(cleaned_chunks, ignore_index=True)


def compute_crop_profiles(df: pd.DataFrame) -> dict:
    profiles = {}
    for crop, group in df.groupby("label"):
        profiles[crop] = {}
        for col in FEATURES:
            profiles[crop][col] = {
                "min": round(float(group[col].min()), 2),
                "q25": round(float(group[col].quantile(0.25)), 2),
                "median": round(float(group[col].median()), 2),
                "q75": round(float(group[col].quantile(0.75)), 2),
                "max": round(float(group[col].max()), 2),
            }
    return profiles


def run_training(csv_path: Path = DATA_PATH) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place Crop_recommendation.csv in data/."
        )

    raw_df = pd.read_csv(csv_path)
    required_cols = set(FEATURES + ["label"])
    if not required_cols.issubset(raw_df.columns):
        raise ValueError(f"Dataset must contain columns: {sorted(required_cols)}")

    df = clean_and_filter_iqr(raw_df)
    crop_profiles = compute_crop_profiles(df)

    le = LabelEncoder()
    X = df[FEATURES]
    y = le.fit_transform(df["label"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    xgb_entry = (
        (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", XGBClassifier(eval_metric="mlogloss", random_state=42)),
            ]),
            {"clf__n_estimators": [100, 150], "clf__max_depth": [3, 6], "clf__learning_rate": [0.05, 0.1]},
        )
        if HAS_XGB
        else (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", GradientBoostingClassifier(random_state=42)),
            ]),
            {"clf__n_estimators": [100], "clf__max_depth": [3, 5], "clf__learning_rate": [0.1]},
        )
    )

    model_configs = {
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 7], "clf__weights": ["uniform", "distance"]},
        ),
        "Gaussian Naive Bayes": (
            Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
            {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
        ),
        "Decision Tree": (
            Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=42))]),
            {"clf__max_depth": [None, 10, 15], "clf__criterion": ["gini", "entropy"]},
        ),
        "RBF SVM": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=42))]),
            {"clf__C": [1, 10, 50], "clf__gamma": ["scale", 0.1]},
        ),
        "Random Forest": (
            Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=42))]),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 12, 20]},
        ),
        "XGBoost": xgb_entry,
    }

    results = {}
    best_model = None
    best_name = None
    best_cv_score = -1.0

    for name, (pipe, grid) in model_configs.items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)

        est = search.best_estimator_
        y_pred = est.predict(X_test)
        y_proba = est.predict_proba(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        top3_acc = float(top_k_accuracy_score(y_test, y_proba, k=3))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cv_score = float(search.best_score_)

        results[name] = {
            "cv_accuracy": round(cv_score * 100, 2),
            "test_accuracy": round(acc * 100, 2),
            "top3_accuracy": round(top3_acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "best_params": search.best_params_,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        if cv_score > best_cv_score:
            best_cv_score = cv_score
            best_model = est
            best_name = name

    clf = best_model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_.tolist()
    else:
        rf_ref = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
        importances = rf_ref.feature_importances_.tolist()

    feature_importance_map = {
        feat: round(float(imp) * 100, 2) for feat, imp in zip(FEATURES, importances)
    }

    artifact = {
        "model": best_model,
        "best_model_name": best_name,
        "label_encoder": le,
        "features": FEATURES,
        "crop_profiles": crop_profiles,
        "feature_importance": feature_importance_map,
    }
    joblib.dump(artifact, MODEL_FILE)

    summary = {
        "best_model": best_name,
        "total_records_after_cleaning": int(len(df)),
        "num_classes": int(len(le.classes_)),
        "classes": le.classes_.tolist(),
        "feature_importance": feature_importance_map,
        "correlation_matrix": df[FEATURES].corr().round(3).to_dict(),
        "models": results,
    }
    METRICS_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_training()
    print(f"Training complete! Best Model: {report['best_model']}")
    for m, stats in report["models"].items():
        print(
            f"  {m:22s} | CV: {stats['cv_accuracy']}% | Test: {stats['test_accuracy']}% | Top-3: {stats['top3_accuracy']}% | F1: {stats['f1_score']}%"
        )
