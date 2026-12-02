import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("data.csv", header=None)
X, y = df.iloc[:, :-1], df.iloc[:, -1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_tr, y_tr)

pred = model.predict(X_te)
print("Accuracy:", accuracy_score(y_te, pred))
print(confusion_matrix(y_te, pred))
joblib.dump(model, "sign_model.pkl")