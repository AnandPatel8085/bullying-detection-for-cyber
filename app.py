from datetime import datetime
from flask import Flask, render_template, request, jsonify, session
import pickle
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from model import preprocess, vectorize_text

app = Flask(__name__)
app.secret_key = "cyberbully_secret_2026"

offensive_blocklist = [
    "stupid",
    "idiot",
    "dumb",
    "ugly",
    "hate",
    "loser",
    "trash",
    "moron",
    "jerk",
    "worthless",
    "garbage",
    "idiotic"
]
HINDI_OFFENSIVE = [
    "chudai",
    "madarchod",
    "bhenchod",
    "gandu",
    "chutiya",
    "randi",
    "harami",
    "saala",
    "bsdk",
    "mc",
    "bc"
]
KEYWORD_RULES = {
    "age": [
        "old people", "too old", "senior citizen", "boomer", "die old",
        "just die", "grandpa", "grandma should", "elderly are"
    ],
    "gender": [
        "girls are", "women are", "females are", "girls can't", "women can't",
        "too stupid to", "girls should", "woman should stay", "men are better"
    ],
    "religion": [
        "muslims are", "christians are", "hindus are", "jews are",
        "islam is", "religion is", "all terrorists", "go to hell infidel"
    ],
    "ethnicity": [
        "black people", "white people", "all immigrants", "go back to",
        "your kind", "people like you should"
    ],
    "cyberbullying": [
        "kill yourself", "kys", "you are ugly", "you are fat", "nobody likes you",
        "you are worthless", "you are disgusting", "hate you", "you are dumb",
        "you are stupid", "loser", "you are a loser", "end your life",
        "no one loves you", "you should die", "fat and", "ugly and",
        "go die", "you suck", "piece of garbage", "piece of trash",
        "you are nothing", "pathetic", "waste of space",
        "so dumb", "you are so dumb", "ur so dumb", "so stupid",
        "complete idiot", "total idiot", "such an idiot", "you idiot",
        "i will make your life hell", "your life is over", "everyone will know",
        "i will tell everyone", "i will screenshot this", "i will send this to"
    ],
    "threat": [
        "i will track", "track your location", "i know where you live",
        "i know where you are", "i will find you", "i will follow you",
        "watching you", "i am watching", "i can see you",
        "i will leak", "leak your photos", "leak your mms", "leak your videos",
        "leak your nudes", "share your photos", "share your nudes",
        "post your photos", "post your videos", "send your photos to",
        "i will expose you", "expose your photos", "i will hack",
        "hack your account", "i will dox you", "i will doxx",
        "i have your photos", "i have your videos", "i have screenshots",
        "pay me or", "do this or i will", "or i will expose",
        "i will ruin you", "i will destroy you", "i will hurt you",
        "i will kill you", "gonna kill you", "going to kill you",
        "i will make your life", "you will regret", "you will pay for this",
        "i will come to your", "i know your address", "i know your school",
        "sending people to", "get you beaten", "get you jumped"
    ]
}

SEVERITY_KEYWORDS = {
    "high": [
        "kill yourself", "kys", "end your life", "go die", "you should die",
        "no one loves you", "worthless", "waste of space", "loser",
        "all terrorists", "just die", "you are ugly", "nobody likes you",
        "you are fat", "disgusting", "too stupid to", "girls are too",
        "women are too", "fat and disgusting",
        "i will track", "track your location", "i will leak", "leak your photos",
        "leak your mms", "i will expose", "i will hack", "i will kill",
        "gonna kill", "you will regret", "i know where you live",
        "i know your address", "i will find you",
        "i know where you are", "i will follow you", "watching you",
        "i am watching", "i can see you", "leak your videos", "leak your nudes",
        "share your photos", "share your nudes", "post your photos", "post your videos",
        "send your photos to", "expose your photos", "hack your account",
        "i will dox you", "i will doxx", "i have your photos", "i have your videos",
        "i have screenshots", "pay me or", "do this or i will", "or i will expose",
        "i will ruin you", "i will destroy you", "i will hurt you", "gonna kill you",
        "going to kill you", "i will make your life", "you will pay for this",
        "i will come to your", "i know your school", "sending people to",
        "get you beaten", "get you jumped"
    ],
    "medium": [
        "hate you", "you are dumb", "you are stupid", "nobody likes you",
        "you are ugly", "you are fat", "fat and", "ugly and",
        "too stupid to", "girls are", "women are"
    ]
}
MAX_HISTORY_ITEMS = 10

with open("model2.pkl", "rb") as model_file2:
    trained_lgb_model, vectorizer, tfidf_transformer2, label_encoder = pickle.load(model_file2)

label_mapping = {
    1: "Religion",
    2: "Age",
    3: "Gender",
    4: "Ethnicity",
    5: "Not_cyberbullying"
}

sw = stopwords.words('bengali')
wordnet_lemmatizer = WordNetLemmatizer()


def severity_from_prediction(label: str, confidence: float) -> str:
    if label == "Not_cyberbullying":
        return "None"
    if confidence < 60:
        return "Low"
    if confidence <= 85:
        return "Medium"
    return "High"


def clean_offensive_text(text: str) -> str:
    cleaned = text
    for block in offensive_blocklist:
        pattern = re.compile(rf"\b{re.escape(block)}\b", re.IGNORECASE)
        cleaned = pattern.sub("[*]", cleaned)

    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if not cleaned:
        return "Consider rephrasing your message."
    return f"Consider rephrasing: {cleaned}"


def has_hindi_offense(text: str) -> bool:
    normalized = text.lower()
    for block in HINDI_OFFENSIVE:
        pattern = re.compile(rf"\b{re.escape(block)}\b", re.IGNORECASE)
        if pattern.search(normalized):
            return True
    return False


def keyword_check(text: str):
    text_lower = text.lower()

    detected_label = None
    detected_severity = "Medium"

    # Check severity first
    for word in SEVERITY_KEYWORDS.get("high", []):
        if word in text_lower:
            detected_severity = "High"
            break

    # Ambiguity protection: only treat these keywords as triggers
    # when a personal pronoun or direct reference is present.
    AMBIGUOUS_KEYWORDS = ["so stupid", "so dumb", "idiot", "pathetic"]
    PERSONAL_PRONOUNS = ["you", "ur", "u ", "your", "he is", "she is", "they are"]

    # Check label with added pronoun requirement for ambiguous keywords
    for label, keywords in KEYWORD_RULES.items():
        for kw in keywords:
            if kw in text_lower:
                # If the matched keyword is ambiguous, require a personal pronoun
                if kw in AMBIGUOUS_KEYWORDS:
                    pronoun_found = any(p in text_lower for p in PERSONAL_PRONOUNS)
                    if not pronoun_found:
                        continue
                detected_label = label.lower()
                break
        if detected_label:
            break

    # Special case: threats are ALWAYS high severity
    if detected_label == "threat":
        detected_severity = "High"

    return detected_label, detected_severity


def get_history() -> list:
    return session.get("history", [])


def save_history(entry: dict) -> None:
    history = get_history()
    history.append(entry)
    session["history"] = history[-MAX_HISTORY_ITEMS:]
    session.modified = True


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            payload = request.form

        text_input = (payload.get('text') or '').strip()
        if not text_input:
            return jsonify({"error": "No text provided"}), 400

        # Run keyword override first
        detected_label, detected_severity = keyword_check(text_input)
        if detected_label is not None:
            # Use keyword override
            if detected_label == "threat":
                label = "Threat / Stalking"
                confidence = 97.0
            else:
                label = detected_label.capitalize()
                confidence = 94.0
            severity = detected_severity or "Medium"
            safer_text = clean_offensive_text(text_input) if label != "Not_cyberbullying" else ""
        elif has_hindi_offense(text_input):
            # Hindi blocklist strong override
            label = "Ethnicity"
            confidence = 95.0
            severity = "High"
            safer_text = clean_offensive_text(text_input)
        else:
            cleaned_input = preprocess(text_input)
            input_vectorized = vectorize_text(cleaned_input, vectorizer, tfidf_transformer2)

            probabilities = trained_lgb_model.predict(input_vectorized)
            if probabilities.ndim == 1:
                probabilities = np.expand_dims(probabilities, axis=0)

            predicted_label_index = int(np.argmax(probabilities, axis=1)[0])
            predicted_confidence = float(probabilities[0][predicted_label_index] * 100)
            label_numeric = int(label_encoder.inverse_transform([predicted_label_index])[0])
            label = label_mapping.get(label_numeric, "Unknown")

            # Bug 1 fallback: if model returns near-constant ~85% let's treat uncertain
            if 0.84 < float(np.max(probabilities)) < 0.87:
                confidence = 50.0
            else:
                confidence = round(predicted_confidence, 1)

            safer_text = ""
            if label != "Not_cyberbullying":
                safer_text = clean_offensive_text(text_input)
            severity = severity_from_prediction(label, confidence)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        response_payload = {
            "label": label,
            "confidence": confidence,
            "severity": severity,
            "safer_text": safer_text,
            "timestamp": timestamp,
        }

        save_history({
            "text": text_input,
            "label": label,
            "confidence": confidence,
            "severity": severity,
            "timestamp": timestamp,
        })

        return jsonify(response_payload)
    except Exception:
        return jsonify({"error": "Prediction failed"}), 500


@app.route('/history', methods=['GET'])
def get_prediction_history():
    return jsonify(get_history())


@app.route('/history', methods=['DELETE'])
def clear_prediction_history():
    session.pop("history", None)
    session.modified = True
    return jsonify([])


if __name__ == '__main__':
    app.run(debug=True)
