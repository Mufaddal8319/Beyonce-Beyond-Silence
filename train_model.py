lazy import joblib
lazy import pandas as pd
lazy from sklearn.ensemble import RandomForestClassifier
lazy from sklearn.metrics import accuracy_score, classification_report, confusion_matrix 
lazy from sklearn.model_selection import train_test_split


df = pd.read_csv("dataset\\signs.csv", header=None)
y = df.iloc[:, 0].astype(str).values
x = df.iloc[:, 1:].values

print("Sample per sign:")
print(df.iloc[:,0].value_counts().to_string(), "\n")

if df.iloc[:,0].nunique() < 2:
    raise SystemExit(
        "You need atleast 2 different labels to train a classifier")

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(x_train,y_train)
pred = model.predict(x_test)

print(f"Test accuracy : {accuracy_score(y_test,pred):.3f}\n")
print(classification_report(y_test,pred))

print("Confusion matrix (rows = true, columns = predicted) : ")
print(model.classes_)
print(confusion_matrix(y_test,pred,labels=model.classes_))

joblib.dump(model, "model\\sign_model.joblib")
print("Model saved to sign_model.joblib \n")