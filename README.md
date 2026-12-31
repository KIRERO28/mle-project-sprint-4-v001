# Рекомендации музыкальных треков

## Установка на учебной ВМ

```bash
git clone https://github.com/KIRERO28/mle-project-sprint-4-v001.git
cd mle-project-sprint-4-v001
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Проект рассчитан на Linux и Python 3.10. Для ALS нужна системная библиотека OpenMP (`libgomp1` в Ubuntu). Если она отсутствует, установите её через `sudo apt-get install libgomp1`. На учебной ВМ с Ubuntu без доступа к `sudo` загрузите пакет в рабочий каталог и укажите путь к библиотеке в той же оболочке, где будете выполнять ноутбук:

```bash
mkdir -p .run/openmp
(cd .run/openmp && apt-get download libgomp1 && dpkg-deb -x libgomp1_*.deb .)
export LD_LIBRARY_PATH="$PWD/.run/openmp/usr/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Для полного прогона нужен запас диска под исходные файлы, итоговые Parquet и временные таблицы DuckDB.

## Офлайн-расчёт

```bash
mkdir -p data
for file in tracks catalog_names interactions; do
  curl -fL --retry 3 "https://storage.yandexcloud.net/mle-data/ym/${file}.parquet" -o "data/${file}.parquet"
done
```

Укажите имя своего бакета через `RECSYS_S3_BUCKET` и настройте доступ стандартным для AWS SDK способом, например через профиль `AWS_PROFILE` или файл `AWS_SHARED_CREDENTIALS_FILE`. По умолчанию используется Yandex Object Storage. Другой адрес можно задать через `RECSYS_S3_ENDPOINT`. Рабочий каталог для следующих команд — корень репозитория.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 recommendations.ipynb
```

Ноутбук также можно выполнить в JupyterLab. Данные и EDA занимают первые два этапа. Далее строятся топ популярных, персональные рекомендации ALS и похожие треки, а персональные кандидаты ранжируются моделью CatBoostRanker. Метрики Recall@10, Precision@10, Coverage@10 и Novelty@10 считаются на событиях с 16 декабря 2022 года. Определения и результаты показаны в ноутбуке.

В S3 по префиксу `recsys/data/` сохраняются `items.parquet` и `events.parquet`. По префиксу `recsys/recommendations/` сохраняются `top_popular.parquet`, `personal_als.parquet`, `similar.parquet` и `recommendations.parquet`. Локальные копии доступны в одноимённых подкаталогах `artifacts/`. Матрицы и факторы ALS кешируются в `artifacts/work/`. При изменении исходных данных или параметров расчёта запустите ноутбук с чистым рабочим каталогом артефактов.

## Сервис

Если офлайн-расчёт выполнялся в другом каталоге, настройте S3 как для ноутбука и скачайте нужные сервису данные.

```bash
python -c 'from recsys_data import download_recommendations; download_recommendations()'
```

Запустите один процесс сервиса.

```bash
python -m uvicorn recommendations_service:app --host 127.0.0.1 --port 8000
```

`GET /recommendations?user_id=123&limit=10` возвращает упорядоченные идентификаторы треков и их источники. `POST /events` принимает JSON с полями `user_id` и `track_id` и сохраняет прослушивание. `GET /health` проверяет готовность сервиса. При необходимости задайте другой локальный каталог файлов через `RECSYS_RECOMMENDATIONS_DIR`.

Для онлайн-кандидатов берём до трёх последних разных треков из 50 событий пользователя. Похожие треки от нескольких исходных треков объединяем по взвешенным обратным рангам, с большим весом для недавних событий. При наличии кандидатов в каждой тройке позиций одна отводится онлайн-выдаче, две — офлайн. Офлайн-список начинается с персонального ранжирования и при необходимости дополняется популярными треками. Пустой источник подменяется доступным. Повторы и треки из онлайн-истории исключаются. История хранится в памяти процесса и очищается при его перезапуске.

## Проверка сервиса

На свежем экземпляре запущенного сервиса выполните в другом терминале:

```bash
set -o pipefail
python test_service.py --url http://127.0.0.1:8000 | tee test_service.log
```

Скрипт выбирает пользователей по фактическим офлайн-файлам и делает HTTP-запросы. Он проверяет выдачу популярного без персональных рекомендаций, персональную выдачу без онлайн-истории и смешанную выдачу после записи прослушивания. При повторном запуске скрипта перезапустите сервис, чтобы начать с пустой онлайн-истории.
