"""Train the price model from house_ready.csv. Run: python train_model.py"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

TARGET = "Sale_Price_Dollars"
df = pd.read_csv("house_ready.csv")

# Missing values that mean "the house does not have one"
for col in ["Fireplace_Quality", "Fence_Quality", "Miscellaneous_Feature"]:
    df[col] = df[col].fillna("None")
df["Neighborhood_Name"] = df["Neighborhood_Name"].fillna("Unknown")
df["Lot_Frontage_Feet"] = df["Lot_Frontage_Feet"].fillna(df["Lot_Frontage_Feet"].median())

features = [c for c in df.columns if c != TARGET]
categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]

# Defaults: median for numbers, most common value for categories
defaults, options, ranges = {}, {}, {}
for c in features:
    if c in categorical or c == "Dwelling_Type":
        options[c] = df[c].value_counts().index.tolist()   # most common first
        defaults[c] = options[c][0]
    else:
        defaults[c] = int(round(df[c].median()))
        ranges[c] = [int(df[c].min()), int(df[c].max())]
# Keep the default house consistent: one fireplace, so it needs a quality
defaults["Fireplace_Count"] = 1
defaults["Fireplace_Quality"] = df.loc[df.Fireplace_Count > 0, "Fireplace_Quality"].mode()[0]

X = pd.get_dummies(df[features], columns=categorical + ["Dwelling_Type"], dtype=int)
y = np.log(df[TARGET])
params = dict(n_estimators=1000, learning_rate=0.02, max_depth=4, min_child_weight=1,
              subsample=0.85, colsample_bytree=0.5, random_state=42)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
pred = np.exp(XGBRegressor(**params).fit(X_tr, y_tr).predict(X_te))
actual = np.exp(y_te)
metrics = {"test_r2": round(float(r2_score(actual, pred)), 4),
           "test_mae_dollars": round(float(mean_absolute_error(actual, pred))),
           "test_median_pct_error": round(float(np.median(np.abs(pred / actual - 1)) * 100), 1)}

XGBRegressor(**params).fit(X, y).save_model("model.json")   # final model uses all rows
with open("model_metadata.json", "w") as f:
    json.dump({"target": TARGET, "target_transform": "natural log", "features": features,
               "one_hot_columns": categorical + ["Dwelling_Type"], "model_columns": list(X.columns),
               "defaults": defaults, "options": options, "ranges": ranges,
               "metrics": metrics, "rows": len(df)}, f, indent=2)
print(metrics)
