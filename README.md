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

## Структура
```
src/etl_io.py    SparkSession, читання CSV, запис шарів
src/cleaning.py  очищення поїздок і зон (Silver)
src/tasks.py     задачі 1-8 (Gold), зокрема віконні функції
src/viz.py       графіки
main.py          консольний запуск усього конвеєра
```

## Гілки
`main` ← `develop` ← `feature/extract-load`, `feature/transform-tasks`, `feature/colab-notebook`
