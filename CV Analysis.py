import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


nltk.download('stopwords')


data = {
    "cv_text": [
        "I enjoy leading teams and managing projects effectively",
        "I love analyzing data and solving complex problems",
        "Creative thinker with interest in design and innovation",
        "Highly organized and detail oriented person",
        "Enjoy working with people and helping others grow",
        "Strong coding skills and logical thinking"
    ],
    "personality": [
        "Leader",
        "Analytical",
        "Creative",
        "Organized",
        "Social",
        "Technical"
    ]
}

df = pd.DataFrame(data)


def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

df['cleaned'] = df['cv_text'].apply(clean_text)


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned'])

y = df['personality']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


model = LogisticRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))


def predict_personality(cv_text):
    cleaned = clean_text(cv_text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)
    return prediction[0]


new_cv = "I like working with teams and managing tasks efficiently"
print("Predicted Personality:", predict_personality(new_cv))