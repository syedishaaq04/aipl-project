import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

# Paths
X_path = 'data/processed/X.csv'
y_path = 'data/processed/y.csv'
saved_dir = 'saved_models'
os.makedirs(saved_dir, exist_ok=True)

print('Loading data...')
X = pd.read_csv(X_path)
y = pd.read_csv(y_path).squeeze()

expected_cat = ['Venue','Bat First','Bat Second','Batter','Non Striker','Bowler','Extra Type','Method','Player Out']
categorical_cols = [c for c in expected_cat if c in X.columns]

# Convert boolean to int
if 'Ball Rebowled' in X.columns:
    X['Ball Rebowled'] = X['Ball Rebowled'].astype(int)

# Fill missing and encode
if categorical_cols:
    print('Encoding categorical columns:', categorical_cols)
    X[categorical_cols] = X[categorical_cols].fillna('__MISSING__')
    encoder = ColumnTransformer(
        transformers=[('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols)],
        remainder='passthrough'
    )
    X_enc = encoder.fit_transform(X)
    remainder_cols = [c for c in X.columns if c not in categorical_cols]
    final_cols = categorical_cols + remainder_cols
    X = pd.DataFrame(X_enc, columns=final_cols)
    for c in categorical_cols:
        X[c] = pd.Series(X[c]).astype('Int64')

# Save encoded X (overwrite)
X.to_csv(X_path, index=False)
print('Wrote encoded features to', X_path)

# Prepare y
le = LabelEncoder()
y_enc = le.fit_transform(y)
joblib.dump(le, os.path.join(saved_dir, 'label_encoder.pkl'))
print('Saved label encoder')

# Group-wise split
groups = X['Match ID'] if 'Match ID' in X.columns else None
if groups is None:
    raise RuntimeError('Match ID column required for group split but not found in X')

gss = GroupShuffleSplit(test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y_enc, groups=groups))
X_train = X.iloc[train_idx].drop(columns=['Match ID'])
X_test = X.iloc[test_idx].drop(columns=['Match ID'])
y_train = y_enc[train_idx]
y_test = y_enc[test_idx]

print('Train/test shapes:', X_train.shape, X_test.shape)

# Train Decision Tree
print('Training Decision Tree...')
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
joblib.dump(dt, os.path.join(saved_dir, 'decision_tree.pkl'))
print('Saved Decision Tree')

# Train Random Forest
print('Training Random Forest...')
rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_split=20, min_samples_leaf=10, class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
joblib.dump(rf, os.path.join(saved_dir, 'random_forest.pkl'))
print('Saved Random Forest')

# Train XGBoost if available
try:
    from xgboost import XGBClassifier
    print('Training XGBoost...')
    xgb = XGBClassifier(n_estimators=200, max_depth=12, random_state=42, use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, os.path.join(saved_dir, 'xgboost.pkl'))
    print('Saved XGBoost')
except Exception as e:
    print('XGBoost skipped or failed to train:', e)

print('Pipeline complete.')
