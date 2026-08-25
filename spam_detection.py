import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

data = {
    "message": [
        "Congratulations! You won a free lottery",
        "Win cash prize now click this link",
        "You have won 10000 rupees",
        "Claim your free gift now",
        "Urgent! You won a special reward",
        "Get free recharge by clicking this link",
        "Congratulations you are a lucky winner",
        "Free offer available claim now",
        "You won a free smartphone",
        "Click now to get your prize",
        "Hello how are you",
        "Are you coming to college today",
        "Please call me when you are free",
        "Your class starts at 10 AM",
        "Can you send me the notes",
        "Happy birthday have a great day",
        "Let's meet tomorrow",
        "Please bring the project file",
        "I will call you later",
        "Good morning have a nice day",
        "Congratulations you won a lottery prize",
        "Free money waiting for you",
        "Claim your reward immediately",
        "You are selected for a cash prize",
        "Click here to win free money",
        "What time is the interview",
        "Please send me the assignment",
        "I am reaching home",
        "Can we talk later",
        "See you tomorrow"
    ],
    "label": [
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "not spam", "not spam", "not spam", "not spam",
        "not spam", "not spam", "not spam", "not spam",
        "not spam", "not spam",
        "spam", "spam", "spam", "spam", "spam",
        "not spam", "not spam", "not spam", "not spam",
        "not spam"
    ]
}

df = pd.DataFrame(data)

messages = df["message"]
labels = df["label"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X, labels)

print("\n========================================")
print("       SPAM DETECTION AI")
print("========================================")

print("\nAI & ML Model trained successfully!")
print("Algorithm: Naive Bayes")
print("NLP Technique: TF-IDF")

while True:

    print("\n----------------------------------------")

    message = input(
        "\nEnter a message to check (or type 'exit'): "
    )

    if message.lower() == "exit":
        print("\nAI: Thank you for using Spam Detection System. 👋")
        break

    if message.strip() == "":
        print("\nAI: Please enter a message.")
        continue

    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)[0]

    probabilities = model.predict_proba(message_vector)[0]
    classes = model.classes_

    probability_dict = dict(
        zip(classes, probabilities)
    )

    spam_probability = (
        probability_dict.get("spam", 0) * 100
    )

    print("\n========================================")

    if prediction == "spam":

        print("🚨 SPAM MESSAGE DETECTED")

        print(
            f"Spam Probability: {spam_probability:.2f}%"
        )

        print(
            "\nAI: Be careful! This message looks suspicious."
        )

    else:

        print("✅ NOT A SPAM MESSAGE")

        print(
            f"Spam Probability: {spam_probability:.2f}%"
        )

        print(
            "\nAI: This message appears to be safe."
        )

    print("========================================")