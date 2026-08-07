import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

X = pd.read_csv('data/processed/X_encoded_test.csv')
y = pd.read_csv('data/processed/y.csv').squeeze()
if len(X) != len(y):
    print('Row count mismatch:', len(X), len(y))
else:
    groups = X['Match ID']
    gss = GroupShuffleSplit(test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train = X.iloc[train_idx].drop(columns=['Match ID'])
    X_test = X.iloc[test_idx].drop(columns=['Match ID'])
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    y_train = y_enc[train_idx]
    y_test = y_enc[test_idx]
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    print('Train successful, score:', model.score(X_test, y_test))
