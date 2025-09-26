import pandas as pd
import re
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Одноразовая загрузка необходимых ресурсов NLTK
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


def clean_text(text):
    """
    Функция для полной очистки текста отзыва.
    """
    # 1. Удаление HTML-тегов
    text = BeautifulSoup(text, "html.parser").get_text()

    # 2. Удаление символов, не являющихся буквами
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # 3. Приведение к нижнему регистру и токенизация
    words = text.lower().split()

    # 4. Удаление стоп-слов
    stop_words = set(stopwords.words("english"))
    words = [w for w in words if not w in stop_words]

    # 5. Лемматизация
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)


def preprocess_data(input_path, output_path):
    """
    Загружает, обрабатывает и сохраняет данные.
    """
    print("Загрузка данных...")
    df = pd.read_csv(input_path)

    print("Очистка текста...")
    df['cleaned_review'] = df['review'].apply(clean_text)

    print("Преобразование меток...")
    df['sentiment'] = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)

    # Сохраняем только нужные колонки
    processed_df = df[['cleaned_review', 'sentiment']]

    print(f"Сохранение обработанных данных в {output_path}...")
    processed_df.to_csv(output_path, index=False)

    print("Предобработка завершена.")
    return processed_df


if __name__ == '__main__':
    from config import RAW_DATA_PATH, PROCESSED_DATA_PATH

    preprocess_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)