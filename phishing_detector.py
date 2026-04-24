import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Sample dataset
data = {
    'email': [
        'Win money now click here',
        'Your account is hacked reset password',
        'Meeting schedule for tomorrow',
        'Project update attached',
        'Congratulations you won lottery',
        'Important banking alert verify now'
    ],
    'label': ['phishing', 'phishing', 'safe', 'safe', 'phishing', 'phishing']
}

df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['email'])

y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion matrix
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Test custom input
test_email = input("\nEnter email text: ")
test_vec = vectorizer.transform([test_email])
prediction = model.predict(test_vec)

print("Prediction:", prediction[0])