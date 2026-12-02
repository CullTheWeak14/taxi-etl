# taxi-etl

ETL-конвеєр на PySpark для поїздок NYC Green Taxi за січень 2019 (брудна версія датасету курсової роботи з МІДЗ).

## Шари
- **Bronze** — сирі CSV без змін, збережені у Parquet.
- **Silver** — очищені поїздки: два формати дат, прапорець Y/N, відстань «3,2 mi», дублікати, неіснуючі зони, некоректна кількість пасажирів, тривалість і швидкість; довідник зон з виправленими координатами і назвами районів.
- **Gold** — результати восьми аналітичних задач (Parquet + CSV).

## Запуск
```bash
pip install -r requirements.txt
# розпакувати MIDZ_dataset_NYC_green_taxi.zip поруч, щоб була папка midz_data/
python main.py
```
У Google Colab відкрити `notebooks/taxi_etl.ipynb` і виконати комірки по черзі (архів з даними завантажується в першій комірці).

## ML-підсистема (курсова робота)
- `ml/ml_pipeline.py` (і ноутбук `notebooks/kursova_ml.ipynb`) - ознаки, модель прогнозу часу прибуття (ETA), модель прогнозу завантаження зон, виявлення аномалій за залишками прогнозу, порівняння детекторів на бенчмарку NAB, реєстрація моделей у MLflow.
- `ml/dq_checks.py` - перевірки якості даних для шарів Bronze і Silver.
- `pipeline/stages.py` - етапи пакетного конвеєра (`python -m pipeline.stages <етап>`).
- `dags/taxi_pipeline.py` - DAG Apache Airflow: extract_bronze -> transform_silver -> data_quality -> build_features -> retrain_models (щопонеділка) -> inference -> publish_gold.

## Структура
```
src/etl_io.py    SparkSession, читання CSV, запис шарів
src/cleaning.py  очищення поїздок і зон (Silver)
src/tasks.py     задачі 1-8 (Gold), зокрема віконні функції
src/viz.py       графіки
main.py          консольний запуск усього конвеєра
```

## Гілки
`main` ← `develop` ← `feature/extract-load`, `feature/transform-tasks`, `feature/colab-notebook`, `feature/ml-pipeline`
