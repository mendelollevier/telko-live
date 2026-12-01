"""Het Telko-model achter een endpoint.

uvicorn src.api:app --reload

Open daarna http://127.0.0.1:8000/docs
"""

import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import logboek
from .config import laad_config
from .predict import laad_model, voorspel

cfg = laad_config()
toestand = {}


@asynccontextmanager
async def levensduur(app: FastAPI):
    """Stap 3: laad het model één keer, bij het opstarten. Niet bij elk verzoek."""
    toestand["model"] = laad_model(cfg["model"]["pad"])
    yield
    toestand.clear()


app = FastAPI(title="Telko-opzegmodel", lifespan=levensduur)


class Klant(BaseModel):
    """Het contract: wat een client moet opsturen.

    Dezelfde regels als `INVOER` in `src/schema.py`. Pandera bewaakt een csv van duizend
    klanten, Pydantic één verzoek. Wat hier niet door komt, krijgt een 422 en bereikt het
    model nooit.
    """

    maandbedrag: float = Field(ge=0, le=20000)
    contract: Literal["maand", "1 jaar", "2 jaar"]
    # In euro per maand. Een bedrag in cent valt hier meteen buiten, zoals in labo 5.
    maandbedrag: float = Field(ge=0, le=200)
    data_gb: float = Field(ge=0)
    klantendienst_contacten: int = Field(ge=0)
    toestel_via_telko: Literal[0, 1]


class Voorspelling(BaseModel):
    """Wat de client terugkrijgt."""

    kans_op_opzeggen: float


@app.get("/health")
def health() -> dict:
    """Leeft de service, is het model geladen, en welke versie draait er?

    Labo 9: de versie komt uit de omgeving, niet uit de code. Op Render zet je
    APP_VERSIE in de instellingen van de service, zoals je een secret zou zetten.
    """
    return {
        "status": "ok",
        "model_geladen": "model" in toestand,
        "versie": os.environ.get("APP_VERSIE", "onbekend"),
    }


@app.post("/predict")
def predict(klant: Klant) -> Voorspelling:
    start = time.perf_counter()
    df = pd.DataFrame([klant.model_dump()])
    kans = round(float(voorspel(toestand["model"], df, cfg)[0]), 4)

    logboek.schrijf(
        invoer=klant.model_dump(),
        kans=kans,
        latency_ms=(time.perf_counter() - start) * 1000,
        versie=os.environ.get("APP_VERSIE", "onbekend"),
    )
    # TODO 1 (labo 10): schrijf deze voorspelling in het logboek, met `logboek.schrijf`.
    #   invoer:     wat de klant opstuurde, als dict (zie de regel met DataFrame hierboven)
    #   kans:       het getal dat je zo meteen terugstuurt
    #   latency_ms: hoe lang dit verzoek al duurt, in milliseconden. `start` staat klaar
    #   versie:     dezelfde als in /health
    return Voorspelling(kans_op_opzeggen=kans)
