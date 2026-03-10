from src import sentiment_service


def test_clean_text_removes_links_and_symbols():
    text = " Привет!!! https://example.com Очень КРУТО :) "
    cleaned = sentiment_service.clean_text(text)
    assert cleaned == "привет очень круто"


def test_extract_keywords_basic():
    kws = sentiment_service.extract_keywords("доставка быстрая доставка удобная оплата")
    assert "доставка" in kws


def test_analyze_sentiment_with_mock():
    def fake_classifier(_text, truncation=True, max_length=512):
        return [{"label": "positive", "score": 0.91}]

    result = sentiment_service.analyze_sentiment(
        "Сервис супер, доставка быстрая", classifier=fake_classifier
    )
    assert result.sentiment == "Положительный"
    assert result.confidence == 0.91


def test_analyze_many_uses_batch_api():
    def fake_classifier(_text, truncation=True, max_length=512):
        return [{"label": "neutral", "score": 0.8}]

    results = sentiment_service.analyze_many(
        ["Первый отзыв", "", "Второй отзыв"], classifier=fake_classifier
    )
    assert len(results) == 2
    assert all(item.sentiment == "Нейтральный" for item in results)
