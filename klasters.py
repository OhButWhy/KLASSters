
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')

from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.datasets import make_blobs  # noqa: E402


def generate_blobs(
    n_samples: int = 300,
    centers=3,
    n_features: int = 2,
    random_state: Optional[int] = 42,
) -> Tuple[Any, Any, Optional[Any]]:
    """Генерирует синтетические кластеры и возвращает (X, y, centers).

    Параметры:
      n_samples: количество объектов
      centers: количество центров или итерабель с координатами центров
      n_features: число признаков (столбцов)
      random_state: seed для воспроизводимости

        Возвращает:
            X: ndarray признаков, y: метки (true).
            centers (если make_blobs вернул его)
    """
    result = make_blobs(
        n_samples=n_samples,
        centers=centers,
        n_features=n_features,
        random_state=random_state,
    )
    X, y, *rest = result
    return X, y, rest[0] if rest else None


def build_dataframe(X, y) -> pd.DataFrame:
    """Строит pandas.DataFrame из матрицы признаков и меток.

    Имена столбцов: feature_1, feature_2, ...
    Также добавляется столбец 'true_label' с исходными метками, он будет
    по-умолчанию исключён из экспортируемого CSV, чтобы избежать путаницы.
    """
    df = pd.DataFrame(
        X, columns=[f'feature_{i+1}' for i in range(X.shape[1])]
    )
    df['true_label'] = y
    feature_cols = [c for c in df.columns if c.startswith('feature_')]
    df[feature_cols] = df[feature_cols].astype(np.float32, copy=False)
    return df


def fit_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 3,
    random_state: Optional[int] = 42,
    copy_df: bool = False,
) -> Tuple[KMeans, pd.DataFrame]:
    """Обучает KMeans и добавляет предсказанные метки в датафрейм.
    Возвращает кортеж (объект KMeans, обновлённый датафрейм).
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    if copy_df:
        df = df.copy()
    feature_cols = [
        c for c in df.columns if c.startswith('feature_')
    ]
    df['pred_label'] = kmeans.fit_predict(df[feature_cols].values)
    return kmeans, df


def compute_means(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет средние значения признаков по pred_label.

    Возвращаемый DataFrame индексирован по pred_label и содержит
    столбцы feature_1, feature_2, ...
    """
    feat_cols = [
        c for c in df.columns if c.startswith('feature_')
    ]
    return df.groupby('pred_label')[feat_cols].mean()


def compute_pairwise_diffs(
    means: pd.DataFrame,
    *,
    as_array: bool = False,
    batch_size: Optional[int] = None,
) -> Any:
    """Вычисляет попарные относительные различия между средними кластеров.

    Формула (для каждого признака):
      rel = |m_i - m_j| / ((|m_i| + |m_j|) / 2)
    Возвращает список кортежей ((i, j), rel_series), где rel_series — Series
    с относительными различиями по каждому признаку.

    Если параметр as_array=True, функция возвращает кортеж
    (iu, ju, rel_all), где iu и ju — массивы индексов пар (тройугольная
    верхняя матрица), а rel_all — ndarray формы (m, d) с относительными
    различиями для каждой пары и каждого признака.
    """
    cols = list(means.columns)
    arr = means[cols].to_numpy()  # shape (k, d)
    k = arr.shape[0]
    if k < 2:
        return []

    iu, ju = np.triu_indices(k, k=1)

    Ai = arr[iu]  # (m, d)
    Aj = arr[ju]  # (m, d)
    numer = np.abs(Ai - Aj)
    denom = (np.abs(Ai) + np.abs(Aj)) / 2.0

    with np.errstate(divide='ignore', invalid='ignore'):
        rel_all = np.where(denom == 0.0, 0.0, numer / denom)

    if as_array:
        return iu, ju, rel_all

    diffs: List[Tuple[Tuple[int, int], pd.Series]] = []
    m = rel_all.shape[0]
    if batch_size is None:
        for idx in range(m):
            i = int(iu[idx])
            j = int(ju[idx])
            series = pd.Series(rel_all[idx], index=cols)
            diffs.append(((i, j), series))
        return diffs
    start = 0
    while start < m:
        end = min(start + batch_size, m)
        for idx in range(start, end):
            i = int(iu[idx])
            j = int(ju[idx])
            series = pd.Series(rel_all[idx], index=cols)
            diffs.append(((i, j), series))
        start = end
    return diffs


def describe_clusters(
    means: pd.DataFrame,
    high_threshold: float = 1.0,
    low_threshold: float = -1.0,
) -> Dict[Any, str]:
    """Формирует краткие текстовые описания для каждого кластера.
    Возвращает словарь {cluster_index: description}.
    """
    descriptions: Dict[Any, str] = {}
    for idx, row in means.iterrows():
        parts: List[str] = []
        for col in means.columns:
            val = row[col]
            name = col.replace('feature_', 'признак ')
            if val > high_threshold:
                parts.append(f'высокий {name}')
            elif val < low_threshold:
                parts.append(f'низкий (отрицательный) {name}')
            else:
                parts.append(f'умеренный {name}')
        if isinstance(idx, (int, np.integer)):
            key: Any = int(idx)
        else:
            key = str(idx)
        descriptions[key] = '; '.join(parts)
    return descriptions


def save_plot(
    df: pd.DataFrame,
    kmeans: KMeans,
    out_path: str,
    *,
    show_axes: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6, 5),
):
    """Сохраняет PNG с кластеризацией.
    Параметры:
      df: DataFrame с колонками feature_1, feature_2 и pred_label
      kmeans: обученная модель KMeans (для центров)
      out_path: путь для сохранения изображения
            show_axes: если False — оси будут скрыты (полезно для презентаций)
      title: заголовок графика. Если None — формируется автоматически
      figsize: размер фигуры в дюймах
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    scatter = ax.scatter(
        df['feature_1'],
        df['feature_2'],
        c=df['pred_label'],
        cmap='tab10',
        s=20,
        alpha=0.75,
        edgecolors='none',
    )
    centers = kmeans.cluster_centers_
    ax.scatter(centers[:, 0], centers[:, 1], c='black', s=100, marker='X')

    if title is None:
        try:
            n_clusters = int(getattr(kmeans, 'n_clusters', 0))
        except Exception:
            n_clusters = 0
        title = f'KMeans — k={n_clusters} (предсказанные кластеры)'

    ax.set_title(title)
    ax.set_xlabel('признак 1')
    ax.set_ylabel('признак 2')

    legend1 = ax.legend(
        *scatter.legend_elements(), title='предсказанный кластер'
    )
    ax.add_artist(legend1)

    if not show_axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_csv(df: pd.DataFrame, csv_path: str, exclude_true_label: bool = True):
    if exclude_true_label:
        to_save = df.drop(columns=['true_label'], errors='ignore')
    else:
        to_save = df
    to_save.to_csv(csv_path, index=False)


def generate_markdown(
    means_print: pd.DataFrame,
    diffs: List[Tuple[Tuple[int, int], pd.Series]],
    descriptions: Dict[int, str],
    md_path: str,
    image_path: str,
):
    md_dir = os.path.dirname(md_path) or '.'
    try:
        rel_image = os.path.relpath(image_path, start=md_dir)
    except Exception:
        rel_image = image_path
    md_lines: List[str] = []
    md_lines.append('# Отчёт по кластеризации\n')
    md_lines.append(f'![Кластеры]({rel_image})\n')
    md_lines.append(
        '## Средние значения признаков по предсказанным кластерам\n'
    )

    feat_cols = [c for c in means_print.columns if c.startswith('feature_')]
    md_lines.append('| ' + ' | '.join(feat_cols + ['pred_label']) + ' |')
    md_lines.append('|' + '|'.join(['---:'] * (len(feat_cols) + 1)) + '|')
    for _i, row in means_print.iterrows():
        row_vals = ' | '.join(f'{row[c]:.6f}' for c in feat_cols)
        md_lines.append(f'| {row_vals} | {int(row["pred_label"])} |')

    md_lines.append('\n## Попарные относительные различия (доля)\n')
    md_lines.append('| pair | ' + ' | '.join(feat_cols) + ' |')
    md_lines.append('|---|' + '|'.join(['---:'] * len(feat_cols)) + '|')
    for (i, j), rel in diffs:
        vals = ' | '.join(f'{rel[c]:.6f}' for c in feat_cols)
        md_lines.append(f'| {i}-{j} | {vals} |')

    md_lines.append('\n## Описание кластеров\n')
    for idx, text in descriptions.items():
        md_lines.append(f'- Кластер {idx}: {text}')

    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')


def run_pipeline(
    n_samples: int = 300,
    n_clusters: int = 3,
    n_features: int = 2,
    centers=3,
    random_state: Optional[int] = 42,
    results_dir: str = 'results',
    return_df: bool = False,
    show_axes: bool = True,
) -> Dict[str, Any]:
    """Выполняет весь конвейер кластеризации и сохраняет результаты в
    папку, указанную в results_dir.

    Возвращает словарь со путями к созданным файлам и вспомогательными
    объектами (средние по кластерам, попарные различия, описания и т.д.),
    чтобы было удобно импортировать и использовать результаты в другом
    коде.
    """
    if not (isinstance(n_samples, int) and n_samples > 0):
        raise ValueError('n_samples must be a positive integer')
    if not (isinstance(n_features, int) and n_features > 0):
        raise ValueError('n_features must be a positive integer')

    results_dir = os.path.abspath(results_dir)
    os.makedirs(results_dir, exist_ok=True)

    X, y, _centers = generate_blobs(
        n_samples=n_samples, centers=centers, n_features=n_features,
        random_state=random_state,
    )
    df = build_dataframe(X, y)
    kmeans, df = fit_kmeans(
        df, n_clusters=n_clusters, random_state=random_state, copy_df=False
    )
    means = compute_means(df)
    means_print = means.reset_index()
    pred_cols = [col for col in means.columns]
    means_print = means_print[pred_cols + ['pred_label']]

    print('Средние значения признаков в предсказанных кластерах:')
    print(means_print.to_string(index=False))

    diffs = compute_pairwise_diffs(means)
    print('\nПопарные относительные различия (доля):')
    for (i, j), rel in diffs:
        print(f'Кластеры {i} и {j}:')
        for name, val in rel.items():
            print(f'{name:12} {val:.6f}')
        print()

    baseline_pass = any((rel > 0.2).any() for (_p, _), rel in diffs)
    print(
        '\nПроверка baseline (более 20% разницы по любому признаку',
        'между любой парой):',
        baseline_pass,
    )

    descriptions = describe_clusters(means)
    print('\nТекстовые описания кластеров:')
    for idx, text in descriptions.items():
        print(f'Кластер {idx}: {text}')

    csv_path = os.path.join(results_dir, 'results.csv')
    save_csv(df, csv_path, exclude_true_label=True)
    print(f'Сохранены данные в {csv_path}')

    plot_path = os.path.join(results_dir, 'clusters.png')
    title = f'KMeans (n_samples={n_samples}, k={n_clusters})'
    save_plot(df, kmeans, plot_path, show_axes=show_axes, title=title)

    md_path = os.path.join(results_dir, 'log.md')
    generate_markdown(means_print, diffs, descriptions, md_path, plot_path)
    print(f'Отчёт сохранён в {md_path}')
    print(f'График кластеров сохранён в {plot_path}')

    result: Dict[str, Any] = {
        'results_csv': csv_path,
        'plot': plot_path,
        'log': md_path,
        'means': means,
        'diffs': diffs,
        'descriptions': descriptions,
        'baseline_pass': baseline_pass,
        'kmeans': kmeans,
    }
    if return_df:
        result['df'] = df
    return result


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            'Конвейер KMeans для синтетических выборок (make_blobs)'
        )
    )
    parser.add_argument('--n-samples', type=int, default=300)
    parser.add_argument('--n-clusters', type=int, default=3)
    parser.add_argument('--n-features', type=int, default=2)
    parser.add_argument(
        '--centers', default=3,
        help=(
            'Число центров или итерабель с координатами центров '
            '(передаётся в make_blobs)'
        ),
    )
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument(
        '--out-dir',
        default='results',
        help='Каталог для сохранения CSV, графика и отчёта',
    )
    parser.add_argument(
        '--hide-axes', action='store_true',
        help='Скрыть оси на сохранённом графике (полезно для презентаций)'
    )

    args = parser.parse_args()

    run_pipeline(
        n_samples=args.n_samples,
        n_clusters=args.n_clusters,
        n_features=args.n_features,
        centers=args.centers,
        random_state=args.random_state,
        results_dir=args.out_dir,
        show_axes=not args.hide_axes,
    )
