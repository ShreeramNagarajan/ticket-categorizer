import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report

df=pd.read_csv("data/tickets.csv")

df["text"]=df["subject"]+" "+df["body"]

X=df["text"]
y=df["category"]

X_train,X_test,y_train,y_test=train_test_split(
X,
y,
test_size=0.2,
random_state=42
)

model=Pipeline([
("tfidf",TfidfVectorizer(stop_words="english")),
("classifier",LogisticRegression(max_iter=1000))
])

model.fit(X_train,y_train)

pred=model.predict(X_test)

print("Accuracy :",accuracy_score(y_test,pred))
print(classification_report(y_test,pred))

joblib.dump(model,"model.pkl")

print("Model Saved Successfully.")