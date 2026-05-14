# MLOps Homework: AI vs Human Generated Images

Реализовано:

- обучение базовой модели на `Train_1`;
- оценка базовой модели на `Test_1`;
- логирование `loss`, `accuracy`, `f1`, `precision`, `recall` в TensorBoard;
- локальное S3-хранилище MinIO через `docker compose`;
- загрузка обученной модели в MinIO/S3;
- дообучение модели на `Train_2`;
- оценка дообученной модели на `Test_2`;
- загрузка новой версии модели в MinIO/S3;
- DVC pipeline для воспроизведения шагов;
- сравнение двух версий модели по метрикам.

## Структура

```text
.
├── train_model.ipynb          # основной notebook
├── src/mlops_pipeline.py      # скрипт для DVC pipeline
├── params.yaml                # параметры обучения, путей и S3
├── dvc.yaml                   # DVC pipeline
├── docker-compose.yml         # MinIO
├── requirements.txt           # зависимости
└── README.md
```

Датасет должен лежать отдельно внутри проекта:

```text
ai-vs-human-generated-dataset-hw/
...
```

## Запуск MinIO/S3

MinIO для выполнения пункта с S3.

```bash
docker compose up -d minio
```

Веб-интерфейс MinIO:

```text
http://localhost:9001
```

Логин и пароль:

```text
minioadmin
minioadmin
```

Python-код загружает модели через S3 API на:

```text
http://localhost:9000
```

После выполнения обучения в MinIO должен появиться bucket:

```text
ai-vs-human-models
```

Внутри него должны быть модели:

```text
models/resnet18_base.pth
models/resnet18_finetuned.pth
```

или при запуске через DVC:

```text
models/resnet18_baseline.pt
models/resnet18_finetuned.pt
```

## notebook

1. Загружает `Train_1` и `Test_1`.
2. Создает модель `ResNet18`.
3. Обучает базовую модель.
4. Считает метрики на `Test_1`.
5. Пишет метрики в TensorBoard.
6. Сохраняет модель в `models/`.
7. Загружает модель в MinIO/S3.
8. Скачивает модель из MinIO/S3.
9. Дообучает модель на `Train_2`.
10. Считает метрики на `Test_2`.
11. Загружает новую модель в MinIO/S3.
12. Создает/обновляет `dvc.yaml`.
13. Сравнивает две версии модели.

## TensorBoard

Notebook пишет логи в:

```text
my_logs/
```

Запуск TensorBoard:

```bash
tensorboard --logdir my_logs
```


В TensorBoard метрики:

```text
train/loss
train/accuracy
train/f1
base/train_loss
base/train_accuracy
base/train_f1
base/test_loss
base/test_accuracy
base/test_f1
base/test_precision
base/test_recall
finetune/train_loss
finetune/train_accuracy
finetune/train_f1
finetune/test_loss
finetune/test_accuracy
finetune/test_f1
finetune/test_precision
finetune/test_recall
```

## DVC pipeline

```bash
git init
dvc init -f
```

Запуск всего pipeline:

```bash
dvc repro
```


граф пайплайна в dvc_dag.txt


## Результаты

После запуска должны появиться:

```text
models/
metrics/
my_logs/
dvc.lock
```

Основные метрики:

```text
metrics/base_metrics.json
metrics/finetune_metrics.json
metrics/comparison.csv
metrics/conclusion.txt
```

При запуске через DVC:

```text
metrics/base_train.json
metrics/base_test.json
metrics/finetune_train.json
metrics/finetune_test.json
metrics/comparison.json
dvc.lock
```