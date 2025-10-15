# KMeans lab (klasters)

Модуль для демонстрации KMeans на синтетических данных
(использует `sklearn.datasets.make_blobs`). Код расположен в
`klasters.py` и организован как небольшой конвейер: генерация данных,
обучение KMeans, вычисление средних по кластерам, попарные относительные
различия, формирование кратких описаний кластеров и экспорт результатов
(CSV, PNG, Markdown).

## Что в репозитории

- `klasters.py` — основной скрипт/модуль с функцией `run_pipeline(...)`
  и CLI через `if __name__ == '__main__'`.
- `requirements.txt` — список зависимостей.

1. Рекомендуется создать виртуальное окружение и установить зависимости:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

1. Запустите скрипт (по умолчанию создаст папку `results`):

```powershell
python klasters.py
```

## CLI: аргументы и примеры

Скрипт поддерживает следующие аргументы командной строки (через
`argparse`):

- `--n-samples` (int, default=300)
  - Количество генерируемых объектов (samples).
- `--n-clusters` (int, default=3)
  - Число кластеров k для KMeans.
- `--n-features` (int, default=2)
  - Число признаков (столбцов). Для визуализации картинки используются
    первые два признака.
- `--centers` (int или iterable, default=3)
  - Либо число центров для `make_blobs`, либо итерабель с координатами
    центров.
- `--random-state` (int, default=42)
  - Seed для воспроизводимости генерации и инициализации KMeans.
- `--out-dir` (str, default='results')
  - Папка для сохранения CSV, графика и отчёта.
- `--hide-axes` (flag)
  - Если указан, оси на сохранённом графике будут скрыты (полезно для
    презентаций).

Примеры запуска:

```powershell
python klasters.py --n-samples 500 --n-clusters 4 --hide-axes
python klasters.py --n-samples 200 --n-clusters 3 --random-state 123
```

## API (коротко)

Можно импортировать `run_pipeline` и запускать из Python:

```python
from klasters import run_pipeline
res = run_pipeline(n_samples=200, n_clusters=3, return_df=True)
print(res['results_csv'])
```

Функция `run_pipeline` возвращает словарь со следующими ключами:

- `results_csv` — путь до CSV с данными и предсказанными метками
- `plot` — путь до PNG с визуализацией
- `log` — путь до Markdown-отчёта
- `means` — DataFrame со средними по `pred_label`
- `diffs` — список попарных различий (или ndarray, см. докстринг)
- `descriptions` — словарь текстовых описаний кластеров
- `baseline_pass` — булево значение простого baseline-проверки
- `kmeans` — обученный объект sklearn.cluster.KMeans

## Формат вывода

- CSV: `results/results.csv` (по умолчанию) — содержит признаки и
  колонку `pred_label`.
- PNG: `results/clusters.png` — scatter plot признаков 1 и 2 с центрами.
- Markdown: `results/log.md` — краткий отчёт, включая таблицы и ссылку
  на картинку.
