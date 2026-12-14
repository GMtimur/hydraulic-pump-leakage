"""Классификация одного 60-секундного цикла из CSV."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.preprocessing import FEATURES, LABELS, RATES, features
from src.train import MODEL


def read_cycle(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Файл не найден: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        rows = list(reader)
    if not header:
        raise ValueError("CSV пуст")
    if len(set(header)) != len(header) or any(len(row) != len(header) for row in rows):
        raise ValueError("Повтор заголовка или неверное число полей")
    frame = pd.DataFrame(rows, columns=header).replace("", np.nan)
    missing = set(RATES).difference(frame.columns)
    if missing:
        raise ValueError("Отсутствуют каналы: " + ", ".join(sorted(missing)))
    if len(frame.columns) != len(RATES):
        raise ValueError("Требуются только PS1, EPS1, FS1 без повторов")
    if len(frame) != 6000:
        raise ValueError(f"Ожидается 6000 строк, получено {len(frame)}")
    signals = {}
    for name, rate in RATES.items():
        n = rate * 60
        values = pd.to_numeric(frame[name].iloc[:n], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: пропуск, бесконечность или нечисловое значение")
        if frame[name].iloc[n:].notna().any():
            raise ValueError(f"{name}: после отсчёта {n} столбец должен быть пуст")
        signals[name] = values.reshape(1, n)
    return signals


def predict(path, model_path=MODEL):
    x = features(read_cycle(path))
    if not Path(model_path).is_file():
        raise ValueError("Модель отсутствует. Выполните python -m src.train")
    bundle = joblib.load(model_path)
    if (bundle["features"], bundle["rates"], bundle["classes"], bundle["sklearn"]) != (
            FEATURES, RATES, LABELS, sklearn.__version__):
        raise ValueError("Несовместимая схема или версия модели. Повторите обучение.")
    model = bundle["model"]
    result = pd.DataFrame(model.predict_proba(x), columns=model.classes_)
    result.rename(columns=LABELS, inplace=True)
    result.insert(0, "прогноз", LABELS[int(model.predict(x)[0])])
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    try:
        print(predict(parser.parse_args().csv).round(4).to_string(index=False))
    except (ValueError, OSError, EOFError, KeyError, csv.Error) as error:
        parser.exit(2, f"Ошибка: {error}\n")
