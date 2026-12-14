import joblib
import numpy as np
import pandas as pd
import pytest

from src.download_data import ROOT, download
from src.predict import predict, read_cycle
from src.preprocessing import FEATURES, LABELS, RATES, features, load_data, split_folds
from src.train import MODEL, RESULTS, split_data


@pytest.fixture(scope="module")
def data():
    assert download().is_file()
    signals, profile = load_data()
    return signals, profile, features(signals, profile.index)


def test_input_data(data):
    signals, profile, table = data
    assert {key: value.shape for key, value in signals.items()} == {
        key: (2205, 60 * hz) for key, hz in RATES.items()
    }
    assert list(table) == FEATURES
    assert set(table).isdisjoint(profile.columns)
    assert np.isfinite(table).all().all()
    assert profile.leak.value_counts().sort_index().tolist() == [1221, 492, 492]


def test_folds(data):
    _, profile, table = data
    stable = profile[profile.unstable == 0]
    train, test, groups = split_data(table.loc[stable.index], stable)
    assert (len(train), len(test)) == (1137, 279)
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[test.index])
    assert not train.merge(test, on=FEATURES).shape[0]
    for xa, xb in [(train.index, test.index)] + [(train.index[a], train.index[b])
            for a, b in split_folds(train, profile.loc[train.index, "leak"], groups.loc[train.index], 4)]:
        assert set(groups.loc[xa]).isdisjoint(groups.loc[xb])
        for offset in (-1, 0, 1):
            assert set(xa).isdisjoint(xb + offset)


@pytest.mark.parametrize("filename, message", [
    ("missing_sensor.csv", "Отсутствуют каналы"),
    ("short.csv", "6000 строк"),
    ("missing_value.csv", "пропуск"),
    ("absent.csv", "Файл не найден"),
])
def test_bad_files(filename, message):
    with pytest.raises(ValueError, match=message):
        read_cycle(ROOT / "examples" / filename)


def test_feature_values():
    x = features({name: np.ones((1, hz * 60)) for name, hz in RATES.items()}).iloc[0]
    for name in RATES:
        assert x[f"{name}_mean"] == 1
        assert x[f"{name}_std"] == 0


def test_saved_model(data):
    _, profile, x = data
    pred = pd.read_csv(RESULTS / "predictions.csv", index_col="cycle")
    model = joblib.load(MODEL)["model"]
    actual = model.predict(x.loc[pred.index])
    np.testing.assert_array_equal(actual, pred.Forest)
    np.testing.assert_array_equal(profile.loc[pred.index, "leak"], pred.actual)
    result = predict(ROOT / "examples" / "valid.csv")
    assert result.iloc[0, 0] == LABELS[actual[0]]
    assert result.iloc[0, 1:].sum() == pytest.approx(1)


def test_wrong_sampling(tmp_path):
    example = pd.read_csv(ROOT / "examples" / "valid.csv")
    example.loc[600, "FS1"] = 3.0
    file = tmp_path / "extra_sample.csv"
    example.to_csv(file, index=False)
    with pytest.raises(ValueError, match="после отсчёта"):
        read_cycle(file)


def test_extra_column_in_data_line(tmp_path):
    path = tmp_path / "extra.csv"
    path.write_text("PS1,EPS1,FS1\n9,1,2,3\n")
    with pytest.raises(ValueError, match="неверное число полей"):
        read_cycle(path)
