import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib


df = pd.read_csv("citizen_services.csv")


# Create binary target: high delay risk
threshold = 200
df['delay_risk'] = (df['open_requests'] * df['risk_score'] * df['avg_sla_hours']).apply(lambda x: 1 if x > threshold else 0)


X = df[['open_requests','avg_sla_hours','risk_score','impact_score']]
y = df['delay_risk']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)


print("Model accuracy:", model.score(X_test, y_test))
joblib.dump(model, "governance_model.pkl")
