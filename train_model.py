"""train_model.py — รันก่อน streamlit run app.py"""
import pandas as pd, numpy as np, warnings, joblib, sklearn
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from scipy.stats import randint, uniform

print(f"sklearn {sklearn.__version__} | Loading data...")
df = pd.read_csv("starbucks_customer_ordering_patterns.csv")
df["has_food_item"] = df["has_food_item"].astype(int)

CAT  = ["day_of_week","order_channel","store_location_type","region","customer_age_group","customer_gender","drink_category"]
NUM  = ["cart_size","num_customizations","total_spend","fulfillment_time_min","customer_satisfaction"]
BOOL = ["is_rewards_member","order_ahead"]

X = df[CAT+NUM+BOOL].copy(); X[BOOL] = X[BOOL].astype(int); y = df["has_food_item"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
    ("num", StandardScaler(), NUM), ("bool", "passthrough", BOOL)])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results, best_pipe, best_f1, best_name = {}, None, 0, ""

for name, clf in {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42),
}.items():
    print(f"Training {name}...")
    pipe = Pipeline([("pre", preprocessor), ("clf", clf)])
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    results[name] = {"CV F1": cv_f1.mean(), "CV std": cv_f1.std(),
                     "Test F1": f1, "Acc": accuracy_score(y_test, y_pred),
                     "AUC": roc_auc_score(y_test, pipe.predict_proba(X_test)[:,1])}
    print(f"  F1={f1:.4f} AUC={results[name]['AUC']:.4f}")
    if f1 > best_f1: best_f1, best_pipe, best_name = f1, pipe, name

print("\nTuning Gradient Boosting (RandomizedSearchCV)...")
pipe_tune = Pipeline([("pre", preprocessor), ("clf", GradientBoostingClassifier(random_state=42))])
rs = RandomizedSearchCV(pipe_tune, {
    "clf__n_estimators": randint(100,400), "clf__max_depth": randint(3,9),
    "clf__learning_rate": uniform(0.05,0.15), "clf__subsample": uniform(0.6,0.4),
    "clf__min_samples_split": randint(5,30)
}, n_iter=20, cv=3, scoring="f1", n_jobs=-1, random_state=42, verbose=1)
rs.fit(X_train, y_train)
tuned = rs.best_estimator_
tf1 = f1_score(y_test, tuned.predict(X_test))
tauc = roc_auc_score(y_test, tuned.predict_proba(X_test)[:,1])
results["GB Tuned"] = {"CV F1": rs.best_score_, "CV std": 0,
                       "Test F1": tf1, "Acc": accuracy_score(y_test, tuned.predict(X_test)), "AUC": tauc}
if tf1 > best_f1: best_f1, best_pipe, best_name = tf1, tuned, "GB Tuned"
print(f"GB Tuned: F1={tf1:.4f} AUC={tauc:.4f}")

feat_names = CAT+NUM+BOOL
joblib.dump({"model": best_pipe, "feature_names": feat_names,
    "categorical_cols": CAT, "numeric_cols": NUM, "boolean_cols": BOOL,
    "target_col": "has_food_item", "model_name": best_name,
    "sklearn_version": sklearn.__version__,
    "test_f1": results[best_name]["Test F1"], "test_accuracy": results[best_name]["Acc"],
    "test_auc": results[best_name]["AUC"],
    "feature_importances": dict(zip(feat_names, best_pipe.named_steps["clf"].feature_importances_)),
    "all_results": results, "best_params": rs.best_params_}, "model.pkl")
print(f"\nDone! Best: {best_name}  F1={best_f1:.4f}")
print("Next: streamlit run app.py")
