"""Test het endpoint zonder een server te starten.

`TestClient` stuurt echte HTTP-verzoeken naar de app, in hetzelfde proces. `with` zorgt dat
de opstartcode loopt, dus dat het model geladen wordt.

Het model komt niet van schijf maar uit de fixture in `conftest.py`: dan hoef je niet eerst
`python -m src.train` te draaien, en kunnen we tellen hoe vaak het geladen wordt.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.predict import voorspel

GELDIG = {
    "maanden_klant": 14,
    "contract": "maand",
    "maandbedrag": 39.5,
    "data_gb": 12.0,
    "klantendienst_contacten": 3,
    "toestel_via_telko": 1,
}


@pytest.fixture
def geladen():
    """Telt hoe vaak de app het model laadt."""
    return []


@pytest.fixture
def client(model, geladen, monkeypatch):
    def nep_laad_model(pad):
        geladen.append(pad)
        return model

    monkeypatch.setattr(api, "laad_model", nep_laad_model)
    with TestClient(api.app) as client:
        yield client


def test_geldig_verzoek_geeft_een_kans(client):
    antwoord = client.post("/predict", json=GELDIG)
    assert antwoord.status_code == 200
    assert 0 <= antwoord.json()["kans_op_opzeggen"] <= 1


def test_zelfde_klant_zelfde_kans_als_in_batch(client, model, cfg):
    """Het endpoint mag niets anders voorspellen dan `voorspel()` op een DataFrame."""
    verwacht = voorspel(model, pd.DataFrame([GELDIG]), cfg)[0]
    antwoord = client.post("/predict", json=GELDIG).json()
    assert antwoord["kans_op_opzeggen"] == pytest.approx(verwacht, abs=1e-4)


@pytest.mark.parametrize(
    "veld, waarde",
    [
        ("maandbedrag", 3950),  # in cent, de eerste stille fout uit labo 5
        ("contract", "prepaid"),  # nooit gezien, de tweede
        ("maanden_klant", -1),
        ("toestel_via_telko", 2),
        ("data_gb", "veel"),
    ],
)
def test_ongeldige_waarde_geeft_422(client, veld, waarde):
    antwoord = client.post("/predict", json={**GELDIG, veld: waarde})
    assert antwoord.status_code == 422
    # De foutmelding zegt welk veld het was. Dat is de helft van het contract.
    assert antwoord.json()["detail"][0]["loc"] == ["body", veld]


def test_ontbrekend_veld_geeft_422(client):
    zonder = {k: v for k, v in GELDIG.items() if k != "contract"}
    assert client.post("/predict", json=zonder).status_code == 422


def test_model_wordt_een_keer_geladen(client, geladen):
    """Stap 3. Tien verzoeken, één keer laden."""
    for _ in range(10):
        client.post("/predict", json=GELDIG)
    assert len(geladen) == 1


def test_health(client):
    # Labo 9: /health zegt nu ook welke versie draait. Zonder APP_VERSIE: "onbekend".
    assert client.get("/health").json() == {
        "status": "ok",
        "model_geladen": True,
        "versie": "onbekend",
    }
