from flask import Flask, render_template, request, redirect, url_for, session
import os
from dotenv import load_dotenv

load_dotenv()  # Load variables from .env file
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'fallback_secret_key')  # Loaded from .env

# Train model
df = pd.read_csv("spam.csv", encoding='ISO-8859-1')[['v1', 'v2']]
df.columns = ['label', 'text']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('vectorizer', CountVectorizer()),
    ('model', MultinomialNB())
])

pipeline.fit(X_train, y_train)

# Calculate model accuracy
y_pred = pipeline.predict(X_test)
model_accuracy = accuracy_score(y_test, y_pred)


@app.route("/", methods=["GET", "POST"])
def index():
    # Initialize history in session if it doesn't exist
    if 'history' not in session:
        session['history'] = []

    if request.method == "POST":
        text_input = request.form["subject"]
        prediction = pipeline.predict([text_input])
        probabilities = pipeline.predict_proba([text_input])[0]
        
        is_spam = prediction[0] == 1
        result_text = "Spam" if is_spam else "Not Spam"
        # Probabilities are [P(Not Spam), P(Spam)]
        confidence = probabilities[1] if is_spam else probabilities[0]
        
        # Add to history
        new_entry = {
            'text': text_input[:50] + "..." if len(text_input) > 50 else text_input,
            'length': len(text_input),
            'result': result_text,
            'confidence': f"{confidence * 100:.1f}"
        }
        
        history = session['history']
        history.insert(0, new_entry)
        session['history'] = history[:5]  # Keep only last 5

        session['result'] = result_text
        session['confidence'] = f"{confidence * 100:.1f}"
        return redirect(url_for('index'))  # Redirect after POST

    result = session.pop('result', None)  # Only show once
    confidence = session.pop('confidence', None)
    
    history = session.get('history', [])
    session_ham_count = sum(1 for item in history if item['result'] == 'Not Spam')
    session_spam_count = sum(1 for item in history if item['result'] == 'Spam')
    
    # Extract data for the Bar Chart (recent confidence scores)
    recent_confidences = [float(item['confidence']) for item in reversed(history)]
    recent_labels = [f"Msg {len(history)-i}" for i in range(len(history))]
    recent_lengths = [item.get('length', 0) for item in reversed(history)]
    
    return render_template("index.html", result=result, confidence=confidence, accuracy=f"{model_accuracy * 100:.1f}", history=history, session_ham_count=session_ham_count, session_spam_count=session_spam_count, recent_confidences=recent_confidences, recent_labels=recent_labels, recent_lengths=recent_lengths)

@app.route("/clear_history", methods=["POST"])
def clear_history():
    session.pop('history', None)
    return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=True)
