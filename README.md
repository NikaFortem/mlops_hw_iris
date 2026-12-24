# iris-oip: классификатор ирисов по Open Inference Protocol

Сервис отдаёт модель [Ritual-Net/iris-classification](https://huggingface.co/Ritual-Net/iris-classification)
(ONNX, 12.6 КБ, лицензия BSD-3) по протоколу
[KServe Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol) (REST, порт 8080).

- Модель закреплена по коммиту `273d867c…` и проверяется по SHA256 `2fd989c1…`.
- Из ML-библиотек в образе только `onnx` (плюс `fastapi` и `uvicorn`). Инференс идёт через `onnx.reference.ReferenceEvaluator`.
- Подпись входов и выходов в метаданных берётся из самого ONNX-графа.

## Контракт

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/v2/health/live` | процесс жив |
| GET | `/v2/health/ready` | 200 только после загрузки и прогрева модели |
| GET | `/v2` | метаданные сервера |
| POST | `/v2/repository/index` | список моделей (расширение model repository) |
| GET | `/v2/models/{name}[/versions/{v}]` | метаданные модели: `name`, `versions`, `platform`, `inputs`, `outputs` |
| GET | `/v2/models/{name}[/versions/{v}]/ready` | готовность модели |
| POST | `/v2/models/{name}[/versions/{v}]/infer` | инференс |

Имя модели — `iris`. Вход `input`, FP32, `[1, 4]`: **стандартизованные** признаки цветка
(sepal length, sepal width, petal length, petal width).
Выход `output`, FP32, `[1, 3]`: вероятности классов setosa / versicolor / virginica.

```bash
curl -s -H 'content-type: application/json' -d @examples/request.json \
  localhost:8080/v2/models/iris/infer
```

Ошибки всегда приходят в виде `{"error": "..."}`:

- 400 — неверный JSON, имя, тип, форма, число значений, NaN/Inf, выход за диапазон FP32;
- 404 — неизвестная модель или версия;
- 413 — тело запроса больше 1 МБ;
- 503 — модель ещё не загружена.

## Запуск

```bash
docker run --rm -p 8080:8080 ghcr.io/<owner>/iris-oip:1.0.0
```

Локальная разработка:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
MODEL_PATH=/tmp/iris.onnx FALLBACK_PATH= python -m app.download   # скачать модель с HF
IRIS_MODEL_PATH=/tmp/iris.onnx pytest -q                           # тесты на настоящей модели
MODEL_PATH=/tmp/iris.onnx uvicorn app.main:app --port 8080
```

## CI/CD

Workflow `.github/workflows/ci.yml` делает следующее:

1. Скачивает модель с HF и прогоняет тесты, включая fuzz-тест на 600 случайных запросов.
2. Собирает образ, запускает его и делает smoke-тест: ready, метаданные, инференс, ответ 400 на мусор. Проверяет, что размер меньше 1 ГБ.
3. Публикует образ в GitHub Container Registry для `linux/amd64` и `linux/arm64`:
   - тег `v1.0.0` → образ `ghcr.io/<owner>/iris-oip:1.0.0`;
   - пуш в `main` → образы `dev-<sha>` и `edge`.

## Нагрузочное тестирование

Отчёт лежит в [`loadtest/REPORT.md`](loadtest/REPORT.md), сырые результаты — в `loadtest/results/`.

`loadtest/run.sh` поднимает опубликованный образ с ресурсами как у проверки (`--cpus=4 --memory=16g`).
Затем прогоняет locust при 10, 50, 100 и 200 одновременных пользователях и снимает `docker stats`.
После этого `loadtest/make_report.py` собирает таблицы.

```bash
pip install locust
loadtest/run.sh ghcr.io/nikafortem/iris-oip:1.0.0 1   # как в образе: 1 процесс uvicorn
loadtest/run.sh ghcr.io/nikafortem/iris-oip:1.0.0 4   # для сравнения: 4 процесса
python loadtest/make_report.py
```
