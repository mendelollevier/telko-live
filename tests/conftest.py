"""Gedeelde fixtures: één keer data inlezen en één keer trainen, voor alle tests."""

import pytest

from src.config import laad_config
from src.data import laad_data
from src.train import train


@pytest.fixture(scope="session")
def cfg():
    return laad_config()


@pytest.fixture(scope="session")
def df(cfg):
    return laad_data(cfg["data"]["pad"])


@pytest.fixture(scope="session")
def model_en_auc(df, cfg):
    return train(df, cfg)


@pytest.fixture(scope="session")
def model(model_en_auc):
    return model_en_auc[0]


@pytest.fixture(autouse=True)
def logboek_elders(tmp_path, monkeypatch):
    """Labo 10: tests schrijven hun voorspellingen in een tijdelijke map, niet in logs/.

    Anders telt de driftdetector de testklanten mee als echt verkeer.
    """
    pad = tmp_path / "voorspellingen.jsonl"
    monkeypatch.setenv("LOGBOEK", str(pad))
    return pad
