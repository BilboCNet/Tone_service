from __future__ import annotations

import os
from datetime import datetime

os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

import streamlit as st

from src.sentiment_service import analyze_sentiment, preload_model
from src.storage import add_history_record, load_history

preload_model()

st.set_page_config(page_title="Анализ тональности отзывов", page_icon="💬", layout="wide")

st.title("💬 Сервис экспресс-анализа отзывов")
st.caption("Введите текст — сервис определит тональность и ключевые слова для всего содержимого поля.")

main_tab, feed_tab = st.tabs(["Анализ", "Лента"])

with main_tab:
    input_text = st.text_area(
        "Текст отзыва",
        height=180,
        placeholder="Например:\nДоставка была очень быстрой, всё супер!\nМожно вставить абзацы или большой текст — анализ будет выполнен целиком.",
    )

    if st.button("Анализировать", type="primary"):
        if not input_text.strip():
            st.warning("Введите текст для анализа.")
        else:
            result = analyze_sentiment(input_text)
            st.subheader("Результат")
            st.markdown(f"**{result.emoji} {result.sentiment}** · уверенность: `{result.confidence:.2%}`")
            st.write("Исходный текст:")
            st.write(result.text)
            if result.keywords:
                st.write("Ключевые слова:", ", ".join(result.keywords))

            add_history_record(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "text": result.text,
                    "sentiment": result.sentiment,
                    "confidence": round(result.confidence, 4),
                    "keywords": result.keywords,
                }
            )

with feed_tab:
    st.subheader("Последние проверки (до 10)")
    history = load_history()
    if not history:
        st.info("Лента пока пустая.")
    else:
        for item in history:
            st.markdown(
                f"`{item['timestamp']}` — **{item['sentiment']}** ({item['confidence']:.2%})"
            )
            st.write(item["text"])
            if item.get("keywords"):
                st.caption("Ключевые слова: " + ", ".join(item["keywords"]))
            st.divider()
