import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Sample dataset
data = {
    'text': [
        'Government launches new education policy',
        'Stock market reaches all time high',
        'New AI technology introduced',
        'Scientists discover new medicine',
        'India wins cricket match',
        'Aliens landed in Pune yesterday',
        'Drinking petrol cures headache',
        'Moon is made of chocolate',
        'Humans can live without water for months',
        'Ghost seen driving car in Mumbai'
    ],

    'label': [
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0
    ]
}
df = pd.DataFrame(data)

X = df['text']
y = df['label']

vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("Model trained successfully!")