"""Systeemtest: alles, van csv tot voorspelling, zoals in productie."""

import joblib

from src.config import laad_config
from src.data import laad_data
from src.predict import laad_model, voorspel
from src.schema import INVOER
from src.train import train


def test_van_csv_tot_voorspelling(tmp_path):
    # Arrange: 100 nieuwe klanten, zonder doelkolom
    cfg = laad_config()
    df = laad_data(cfg["data"]["pad"])
    nieuw = df.drop(columns=[cfg["doel"]]).head(100)
    nieuw.to_csv(tmp_path / "nieuw.csv", index=False)

    # Act: trainen, wegschrijven, terugladen, voorspellen
    model, _ = train(df, cfg)
    joblib.dump(model, tmp_path / "model.joblib")
    herladen = laad_model(tmp_path / "model.joblib")
    klanten = laad_data(tmp_path / "nieuw.csv", INVOER)
    kansen = voorspel(herladen, klanten, cfg)

    # Assert: geen exacte waarde, wel wat altijd moet gelden
    assert len(kansen) == 100
    assert 0.05 < kansen.mean() < 0.40
