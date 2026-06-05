# Movie Recommender System

Локальный проект для исследования рекоммендательных подходов на наборе фильмов (ETL, content-based, collaborative, LightFM, простая GNN) с Web‑интерфейсом на Streamlit и возможностью записи/чтения данных в PostgreSQL.

Ключевые возможности
- ETL обработки исходных CSV (TMDB/MovieLens‑похожие файлы) и сохранение обработанных CSV в `data/processed/`.
- Несколько рекомендательных подходов: content (TF‑IDF / sentence‑transformers), collaborative (sparse CF), hybrid, LightFM (hybrid), простая GNN (PyTorch).
- UI на `streamlit_app.py` с регистрацией/авторизацией пользователей, загрузкой предобученных моделей и выдачей рекомендаций.
- Скрипт предобучения моделей `train_models.py` (LightFM и GNN) и функции сохранения/загрузки моделей в `data/processed/models/`.
- Хендлеры для сохранения пользователей в PostgreSQL (таблица `users`) с аккуратной миграцией/исправлением схемы.

Структура репозитория (ключевые файлы)
- `etl.py` — ETL преобразования и подготовка CSV
- `recsys.py` — основные функции рекомендательных систем, auth, сохранение/загрузка моделей
- `train_models.py` — оффлайн обучение LightFM / GNN и сохранение pack'ов
- `streamlit_app.py` — Streamlit UI
- `data/` — исходные и обработанные данные; `data/processed/models/` — предобученные модели

Данные можно скачать на Kaggle
https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset


Установка (локально, macOS / bash)

1) Создайте виртуальное окружение и активируйте его:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Установите зависимости:

```bash
pip install -r requirements.txt
# или устанoвить конкретные пакеты по необходимости
```

3) Подготовьте базу данных (если будете использовать PostgreSQL). Проект не создаёт базу — укажите рабочую строку подключения в UI или переменной:

Пример строки подключения (SQLAlchemy style):

```
postgresql+psycopg2://<username>:<password>@<host>:<port>/<database>
```

Использование

- Запуск Streamlit UI:

```bash
streamlit run streamlit_app.py
```

- Предобучить модели (если хотите обновить / создать модели заново):

```bash
python3 train_models.py --conn "postgresql+psycopg2://user:pass@localhost:5432/movie_database" --lightfm-epochs 10 --gnn-epochs 5
```

Файлы моделей будут сохранены в `data/processed/models/` (lightfm_pack.pkl, gnn_pack_state.pth + gnn_pack_meta.pkl).

Как работают рекомендации для новых пользователей (cold‑start)
- В текущей реализации персональные модели (CF, LightFM, GNN, персонализированный content) опираются на историю пользователей в `ratings`. Если у пользователя нет истории, эти модели не возвращают рекомендации.
- Для новых пользователей UI даёт fallback:
  - популярность (топ по полю `popularity`) — основной fallback;
  - item‑to‑item (content similarity) — если пользователь сам выберет seed‑фильм;
  - рекомендуется добавить onboarding (выбор 1–3 любимых фильмов/жанров) — это можно быстро реализовать и значительно улучшит cold‑start.

Известные нюансы и советы по отладке
- При импорте `streamlit_app` не через `streamlit run` вы будете видеть предупреждения Streamlit — это нормально. Для работы UI используйте `streamlit run`.
- LightFM в некоторых сборках может печатать предупреждение "compiled without OpenMP support" — это не ошибка, только многопоточность ограничена.
- Миграция таблицы `users`: функция `init_user_table` в `recsys.py` делает best‑effort добавления колонок/sequence/primary key, но перед крупными изменениями базы рекомендую сделать бэкап.

Рекомендации по улучшению cold‑start (быстрые шаги)
- добавить при регистрации форма «Любимые фильмы/жанры» и использовать их как seed для content‑recommendations;
- использовать side‑features в LightFM (user features) и переобучить LightFM с этими признаками; тогда новые пользователи получат рекомендации без истории;
- накапливать быстрые implicit feedback (клики/лайки) и обновлять сессию для немедленной персонализации.
