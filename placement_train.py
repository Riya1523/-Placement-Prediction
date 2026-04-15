import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load CSV dataset
df = pd.read_csv("placement_data1.csv")

print(df.head())

X = df[['CGPA','Internships','Skills_Score','Communication_Score']]
y = df['Placement']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("Model Accuracy:", accuracy)

pickle.dump(model, open("placement_model.pkl", "wb"))

print("Model saved")