import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder

X = pd.read_csv('data/processed/X.csv')
y = pd.read_csv('data/processed/y.csv').squeeze()
expected_cat = ['Venue','Bat First','Bat Second','Batter','Non Striker','Bowler','Extra Type','Method','Player Out']
categorical_cols = [c for c in expected_cat if c in X.columns]
if 'Ball Rebowled' in X.columns:
    X['Ball Rebowled'] = X['Ball Rebowled'].astype(int)
if categorical_cols:
    X[categorical_cols] = X[categorical_cols].fillna('__MISSING__')
    encoder = ColumnTransformer(
        transformers=[
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols)
        ],
        remainder='passthrough'
    )
    X_enc = encoder.fit_transform(X)
    remainder_cols = [c for c in X.columns if c not in categorical_cols]
    final_cols = categorical_cols + remainder_cols
    X = pd.DataFrame(X_enc, columns=final_cols)
    for c in categorical_cols:
        X[c] = pd.Series(X[c]).astype('Int64')

print('object columns after encoding:', X.select_dtypes(include=['object','category']).columns.tolist())
print('dtypes sample:')
print(X.dtypes.head(40))
X.to_csv('data/processed/X_encoded_test.csv', index=False)
print('Wrote data/processed/X_encoded_test.csv')
