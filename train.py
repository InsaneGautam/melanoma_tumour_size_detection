import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, make_scorer

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, StackingRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from bayes_opt import BayesianOptimization

# ---------------------------
# Load Data
# ---------------------------
train = pd.read_csv("input/train.csv")
test = pd.read_csv("input/test.csv")

target = train.pop("tumor_size")

# ---------------------------
# Feature Engineering
# ---------------------------
def feature_engineering(df):
    df["penalty-err"] = df["malign_penalty"] - df["err_malign"]
    df["d_size-ratio"] = df["damage_size"] - df["damage_ratio"]
    df["d_ratio-m_ratio"] = df["damage_ratio"] - df["malign_ratio"]
    df["penalty/std"] = df["malign_penalty"] / df["std_dev_malign"]
    df["mass/area"] = df["mass_npea"] / df["exposed_area"]
    df["area/mass"] = df["exposed_area"] / df["mass_npea"]
    df["err/std"] = df["err_malign"] / df["std_dev_malign"]
    df["dsr/ps"] = df["damage_size"] / df["penalty-err"]
    df["std/area"] = df["std_dev_malign"] / df["exposed_area"]
    df["err/area"] = df["err_malign"] / df["exposed_area"]
    df["dr/area"] = (df["damage_ratio"]*100) / df["exposed_area"]
    df["std/err"] = (df["std_dev_malign"]+1)/(df["err_malign"]+1)
    df["penalty/err"] = (df["malign_penalty"]+1)/(df["err_malign"]+1)

    df["exposed_area"] = np.log1p(df["exposed_area"])

    return df

train = feature_engineering(train)
test = feature_engineering(test)

# ---------------------------
# Metric
# ---------------------------
def RMSE(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

rmse = make_scorer(RMSE, greater_is_better=False)

# ---------------------------
# Extra Trees Optimization
# ---------------------------
def etc_cv(n_estimators, min_samples_split, max_features):
    model = ExtraTreesRegressor(
        n_estimators=int(n_estimators),
        min_samples_split=int(min_samples_split),
        max_features=max(min(max_features, 0.999), 1e-3),
        random_state=2,
        n_jobs=-1
    )
    return cross_val_score(model, train, target, cv=5, scoring=rmse).mean()

etc_opt = BayesianOptimization(
    f=etc_cv,
    pbounds={
        "n_estimators": (100, 400),
        "min_samples_split": (2, 25),
        "max_features": (0.1, 0.999)
    },
    random_state=42
)

etc_opt.maximize(init_points=10, n_iter=15)

etc = ExtraTreesRegressor(
    n_estimators=int(etc_opt.max["params"]["n_estimators"]),
    min_samples_split=int(etc_opt.max["params"]["min_samples_split"]),
    max_features=etc_opt.max["params"]["max_features"],
    random_state=2,
    n_jobs=-1
)

# ---------------------------
# Random Forest
# ---------------------------
rf = RandomForestRegressor(
    n_estimators=300,
    random_state=2,
    n_jobs=-1
)

# ---------------------------
# LightGBM
# ---------------------------
lgb = LGBMRegressor(
    n_estimators=450,
    num_leaves=80,
    min_child_samples=13,
    subsample=1.0,
    random_state=2
)

# ---------------------------
# XGBoost
# ---------------------------
xgb = XGBRegressor(
    n_estimators=370,
    max_depth=15,
    gamma=0,
    min_child_weight=10,
    subsample=1.0,
    random_state=2,
    objective="reg:squarederror",
    n_jobs=-1
)

# ---------------------------
# CatBoost
# ---------------------------
cb = CatBoostRegressor(
    iterations=300,
    depth=13,
    verbose=0,
    random_state=2
)

# ---------------------------
# Stacking Model (THE SECRET SAUCE)
# ---------------------------
estimators = [
    ("etc", etc),
    ("rf", rf),
    ("xgb", xgb),
    ("lgb", lgb),
    ("cb", cb)
]

model = StackingRegressor(estimators=estimators, n_jobs=-1)

print("Training Stacking Model...")
model.fit(train, target)

# ---------------------------
# Prediction
# ---------------------------
preds = model.predict(test)

sub = pd.read_csv("input/sample_submission.csv")
sub["tumor_size"] = preds

sub.to_csv("output/submission.csv", index=False)

print("Submission saved to output/submission.csv")