"""Shared, reproducible classification for Thailand Tourism Analytics."""
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

FEATURES = ["Thai_Visitors", "Foreign_Visitors", "Total_Revenue"]
LABELS = ["Low", "Medium", "High"]
MODEL_YEAR = 2025

def compare_models(clean):
    data = clean.loc[clean["Year"].eq(MODEL_YEAR)].copy()
    data["Occupancy_Level"] = pd.cut(data["Occupancy_Rate"], bins=[0,50,70,101],
        labels=LABELS, right=False)
    X, y = data[FEATURES], data["Occupancy_Level"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5,
            random_state=42, class_weight="balanced", n_jobs=1),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42)),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores, matrices, predictions = [], {}, {}
    for name, estimator in models.items():
        cv_scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="f1_macro")
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        pr, rc, f1, _ = precision_recall_fscore_support(y_test, pred, labels=LABELS,
            average="macro", zero_division=0)
        scores.append({"Model":name,"CV Macro F1":cv_scores.mean(),"CV SD":cv_scores.std(),
            "Accuracy":accuracy_score(y_test,pred),"Macro Precision":pr,
            "Macro Recall":rc,"Macro F1":f1})
        matrices[name] = confusion_matrix(y_test,pred,labels=LABELS)
        predictions[name] = pred
    results = pd.DataFrame(scores)
    best_name = str(results.loc[results["CV Macro F1"].idxmax(),"Model"])
    baseline = float(y_test.value_counts(normalize=True).max())
    return {"results":results,"models":models,"best_name":best_name,"matrices":matrices,
        "X_train":X_train,"X_test":X_test,"y_train":y_train,"y_test":y_test,
        "predictions":predictions,"baseline":baseline,"data":data}

def classify(result, thai_visitors, foreign_visitors, total_revenue):
    row = pd.DataFrame([[thai_visitors, foreign_visitors, total_revenue]],columns=FEATURES)
    if row.isna().any().any() or (row < 0).any().any():
        raise ValueError("All inputs must be nonnegative and numeric.")
    return str(result["models"][result["best_name"]].predict(row)[0])
