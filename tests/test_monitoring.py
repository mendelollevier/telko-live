"""Labo 10: het logboek en de driftdetector."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api, drift
from src.drift import aandelen, psi, rapport

KLANT = {
    "maanden_klant": 14,
    "contract": "maand",
    "maandbedrag": 39.5,
    "data_gb": 12.0,
    "klantendienst_contacten": 3,
    "toestel_via_telko": 1,
}


@pytest.fixture
def client(model, monkeypatch):
    monkeypatch.setattr(api, "laad_model", lambda pad: model)
    with TestClient(api.app) as client:
        yield client


def test_elk_verzoek_een_regel_in_het_logboek(client, logboek_elders):
    for _ in range(3):
        client.post("/predict", json=KLANT)
    regels = logboek_elders.read_text(encoding="utf-8").splitlines()
    assert len(regels) == 3


def test_logregel_bevat_input_output_latency_en_versie(client, logboek_elders, monkeypatch):
    monkeypatch.setenv("APP_VERSIE", "1.2")
    antwoord = client.post("/predict", json=KLANT).json()
    regel = json.loads(logboek_elders.read_text(encoding="utf-8"))
    assert regel["kans_op_opzeggen"] == antwoord["kans_op_opzeggen"]
    assert regel["versie"] == "1.2"
    assert regel["latency_ms"] >= 0
    for veld, waarde in KLANT.items():
        assert regel[veld] == waarde


def test_ongeldig_verzoek_komt_niet_in_het_logboek(client, logboek_elders):
    """Wat Pydantic tegenhoudt, bereikte het model nooit. Dan valt er niets te loggen."""
    client.post("/predict", json={**KLANT, "maandbedrag": 3950})
    assert not logboek_elders.exists()


def test_psi_van_een_verdeling_met_zichzelf_is_nul():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    assert psi(p, p) == pytest.approx(0)


def test_psi_is_positief_en_groeit_met_de_verschuiving():
    r = np.array([0.25, 0.25, 0.25, 0.25])
    beetje = np.array([0.20, 0.25, 0.25, 0.30])
    veel = np.array([0.05, 0.10, 0.25, 0.60])
    assert 0 < psi(r, beetje) < psi(r, veel)


def test_psi_overleeft_een_lege_klasse():
    """Zonder EPS geeft een lege klasse log(0), en dus inf of nan."""
    assert np.isfinite(psi(np.array([0.5, 0.5]), np.array([1.0, 0.0])))


def test_zelfde_bron_geeft_geen_drift(df, cfg):
    feats = cfg["features"]["numeriek"] + cfg["features"]["categorisch"]
    a, b = df.iloc[:5000], df.iloc[5000:]
    assert rapport(a, b, feats).max() < 0.10


def test_verschoven_data_geeft_alarm(df, cfg):
    verschoven = df.assign(data_gb=df["data_gb"] * 3)
    uitslag = rapport(df, verschoven, ["data_gb", "maandbedrag"])
    assert uitslag["data_gb"] > cfg["monitoring"]["drempel_psi"]
    assert uitslag["maandbedrag"] < 0.10


def test_nieuwe_categorie_telt_mee():
    r, h = aandelen(pd.Series(["maand"] * 50 + ["1 jaar"] * 50), pd.Series(["prepaid"] * 100))
    assert len(r) == len(h) == 3
    assert psi(r, h) > 1


def test_drift_geeft_exit_code_1_bij_alarm(df, logboek_elders):
    verschoven = df.sample(300, random_state=0).assign(data_gb=lambda d: d["data_gb"] * 3)
    verschoven.to_json(logboek_elders, orient="records", lines=True)
    assert drift.main([]) == 1


def test_drift_zwijgt_bij_te_weinig_verzoeken(df, logboek_elders):
    df.head(10).to_json(logboek_elders, orient="records", lines=True)
    assert drift.main([]) == 0
