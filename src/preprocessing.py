"""Проверка полных циклов, признаки датчиков и групповые разбиения."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.download_data import download

SEED = 42
RATES = {"PS1": 100, "EPS1": 100, "FS1": 10}
UNITS = {"PS1": "бар", "EPS1": "Вт", "FS1": "л/мин"}
LABELS = {0: "Без утечки", 1: "Слабая", 2: "Сильная"}
PROFILE = ["cooler", "valve", "leak", "accumulator", "unstable"]
STATS = ["mean", "std", "mean_0_15", "mean_15_30", "mean_30_45", "mean_45_60"]
FEATURES = [f"{sensor}_{stat}" for sensor in RATES for stat in STATS]


def load_data():
    with ZipFile(download()) as archive:
        paths = {p.rsplit("/", 1)[-1]: p for p in archive.namelist()}
        with archive.open(paths["profile.txt"]) as file:
            profile = pd.DataFrame(np.loadtxt(file, dtype=int), columns=PROFILE)
        signals = {}
        for sensor, rate in RATES.items():
            with archive.open(paths[f"{sensor}.txt"]) as file:
                values = np.loadtxt(file)
            if values.shape != (2205, 60 * rate) or not np.isfinite(values).all():
                raise ValueError(f"{sensor}: нарушена структура исходных измерений")
            signals[sensor] = values
    expected = [{3, 20, 100}, {73, 80, 90, 100}, set(LABELS), {90, 100, 115, 130}, {0, 1}]
    if len(profile) != 2205 or any(set(profile[key]) != levels for key, levels in zip(PROFILE, expected)):
        raise ValueError("Неожиданные значения в profile.txt")
    profile.index = pd.RangeIndex(1, 2206, name="cycle")
    return signals, profile


def features(signals, index=None):
    columns = {}
    for sensor, rate in RATES.items():
        data = np.asarray(signals[sensor], dtype=float)
        if data.ndim != 2 or data.shape[1] != rate * 60 or not np.isfinite(data).all():
            raise ValueError(f"{sensor}: ожидается {rate * 60} конечных отсчётов за цикл")
        if np.max(np.abs(data)) > 1e9:
            raise ValueError(f"{sensor}: значение выходит за защитный диапазон")
        columns[f"{sensor}_mean"] = data.mean(axis=1)
        columns[f"{sensor}_std"] = data.std(axis=1)
        for start in range(0, 60, 15):
            columns[f"{sensor}_mean_{start}_{start+15}"] = data[:, start*rate:(start+15)*rate].mean(axis=1)
    return pd.DataFrame(columns, columns=FEATURES, index=index)


def groups_from(profile):
    """Удерживаем сочетание состояний трёх остальных узлов целиком."""
    return profile.groupby(["cooler", "valve", "accumulator"], sort=True).ngroup().rename("group")


def split_folds(x, y, groups, n_splits=5, gap=1):
    """Исключаем из обучения ближайшие к проверке циклы по порядку архива."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for training, validation in cv.split(x, y, groups):
        cycles = x.index.to_numpy()
        neighbors = np.concatenate([cycles[validation] + d for d in range(-gap, gap + 1)])
        training = training[~np.isin(cycles[training], neighbors)]
        if set(y.iloc[training]) != set(LABELS) or set(y.iloc[validation]) != set(LABELS):
            raise ValueError("Разбиение потеряло один из классов")
        yield training, validation
