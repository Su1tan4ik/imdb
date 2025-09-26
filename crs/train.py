# src/train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping
import pickle

from config import PROCESSED_DATA_PATH, MAX_WORDS, MAX_LEN, EMBEDDING_DIM, MODEL_PATH


def train_model():
    """
    Основная функция для обучения модели.
    """
    print("Загрузка обработанных данных...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    # Убедимся, что нет пропусков
    df.dropna(subset=['cleaned_review'], inplace=True)

    reviews = df['cleaned_review'].values
    labels = df['sentiment'].values

    # 1. Токенизация
    print("Токенизация текста...")
    tokenizer = Tokenizer(num_words=MAX_WORDS)
    tokenizer.fit_on_texts(reviews)
    sequences = tokenizer.texts_to_sequences(reviews)

    # Сохраняем токенизатор
    with open('models/tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # 2. Padding
    print("Приведение последовательностей к одной длине...")
    X = pad_sequences(sequences, maxlen=MAX_LEN)
    y = labels

    # 3. Разделение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Размер обучающей выборки: {X_train.shape}")
    print(f"Размер тестовой выборки: {X_test.shape}")

    # 4. Создание модели
    print("Создание нейросетевой модели...")
    model = Sequential()
    model.add(Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN))
    model.add(SpatialDropout1D(0.2))
    model.add(LSTM(100, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    print(model.summary())

    # 5. Обучение модели
    print("Обучение модели...")
    history = model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=64,
        validation_data=(X_test, y_test),
        callbacks=[EarlyStopping(monitor='val_loss', patience=2, min_delta=0.0001)]
    )

    # 6. Оценка модели
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Точность на тестовых данных: {accuracy * 100:.2f}%")

    # 7. Сохранение модели
    print(f"Сохранение модели в {MODEL_PATH}...")
    model.save(MODEL_PATH)
    print("Модель успешно сохранена.")


if __name__ == '__main__':
    train_model()