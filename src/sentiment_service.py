from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
MAX_INPUT_TOKENS = 512
LABEL_MAP = {
    "negative": "Отрицательный",
    "neutral": "Нейтральный",
    "positive": "Положительный",
}
EMOJI_MAP = {
    "Отрицательный": "🔴",
    "Нейтральный": "🟡",
    "Положительный": "🟢",
}

STOPWORDS_RU = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все", "она",
    "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее", "мне",
    "было", "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну",
    "вдруг", "ли", "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять",
    "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они", "тут", "где", "есть",
    "надо", "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего",
    "раз", "тоже", "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому", "этого",
    "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при", "наконец", "два", "об", "другой",
    "хоть", "после", "над", "больше", "тот", "через", "эти", "нас", "про", "всего", "них", "какая",
    "много", "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед", "иногда",
    "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда", "конечно", "всю", "между",
}

POSITIVE_HINTS = {"супер", "отлично", "классно", "быстро", "удобно", "доволен", "рекомендую"}
NEGATIVE_HINTS = {"ужас", "плохо", "долго", "грубо", "хамство", "сломан", "разочарование"}

Classifier = Callable[..., list[dict[str, float | str]]]
logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    text: str
    cleaned_text: str
    sentiment: str
    emoji: str
    confidence: float
    keywords: list[str]


def clean_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\sёЁ-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_keywords(cleaned_text: str, max_keywords: int = 5) -> list[str]:
    tokens = re.findall(r"[а-яёa-z0-9-]{3,}", cleaned_text)
    filtered = [t for t in tokens if t not in STOPWORDS_RU]
    counts = Counter(filtered)
    return [token for token, _ in counts.most_common(max_keywords)]


@lru_cache(maxsize=1)
def get_classifier() -> Classifier:
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=MODEL_NAME, tokenizer=MODEL_NAME)


def preload_model() -> None:
    get_classifier()


def _fallback_predict(cleaned: str) -> dict[str, float | str]:
    tokens = set(re.findall(r"[а-яёa-z0-9-]{3,}", cleaned))
    pos = len(tokens & POSITIVE_HINTS)
    neg = len(tokens & NEGATIVE_HINTS)
    if pos > neg:
        return {"label": "positive", "score": 0.55}
    if neg > pos:
        return {"label": "negative", "score": 0.55}
    return {"label": "neutral", "score": 0.5}


def _predict(cleaned: str, classifier: Classifier | None = None) -> dict[str, float | str]:
    current_classifier = classifier or get_classifier()
    try:
        return current_classifier(cleaned, truncation=True, max_length=MAX_INPUT_TOKENS)[0]
    except TypeError:
        # Для тестовых/кастомных классификаторов без max_length.
        return current_classifier(cleaned, truncation=True)[0]
    except Exception:
        logger.exception("Classifier failed, using fallback")
        return _fallback_predict(cleaned)


def analyze_sentiment(text: str, classifier: Classifier | None = None) -> SentimentResult:
    cleaned = clean_text(text)
    if not cleaned:
        return SentimentResult(
            text=text,
            cleaned_text=cleaned,
            sentiment="Нейтральный",
            emoji=EMOJI_MAP["Нейтральный"],
            confidence=0.0,
            keywords=[],
        )

    prediction = _predict(cleaned, classifier=classifier)
    label = LABEL_MAP.get(str(prediction["label"]).lower(), "Нейтральный")
    confidence = float(prediction["score"])

    return SentimentResult(
        text=text,
        cleaned_text=cleaned,
        sentiment=label,
        emoji=EMOJI_MAP[label],
        confidence=confidence,
        keywords=extract_keywords(cleaned),
    )


def analyze_many(texts: Iterable[str], classifier: Classifier | None = None) -> list[SentimentResult]:
    return [analyze_sentiment(text, classifier=classifier) for text in texts if text.strip()]
