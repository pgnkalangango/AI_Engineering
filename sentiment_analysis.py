import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        self.messages = [
            {
                'role': 'system',
                'content': 'Classify the sentiment of the following text as positive, negative, or neutral'
            },
            {
                'role': 'user',
                'content': 'I absolutely loved this restaurant!'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: Positive'
            },
            {
                'role': 'user',
                'content': 'the wait time was way too long'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: Negative'
            },
            {
                'role': 'user',
                'content': 'it was an average experience, nothing special'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: Neutral'
            }
        ]

    def sentiment_analysis(self, text):
        labels = ["finance", "health", "sport"]
        result = self.classifier(text, candidate_labels=labels)
        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis(
        'fitness activity is good for our body')
    print(sentiment)


if __name__ == "__main__":
    main()
