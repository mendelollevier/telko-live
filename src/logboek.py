"""Elke voorspelling bijhouden: wat kwam er binnen, wat ging eruit, hoe snel, welke versie.

Eén regel JSON per verzoek, in `logs/voorspellingen.jsonl`. Dat formaat heet JSON Lines:
je kan het aanvullen zonder het hele bestand te herschrijven, en pandas leest het in één
regel terug.

Elke regel gaat ook naar de standaarduitvoer. Op Render is dat de enige plek waar hij
overleeft: een gratis dienst verliest zijn schijf bij elke deploy, herstart en slaap.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import PROJECT

STANDAARD = PROJECT / "logs" / "voorspellingen.jsonl"


def pad() -> Path:
    """Waar het logboek staat. `LOGBOEK` in de omgeving wint, zodat tests elders schrijven."""
    return Path(os.environ.get("LOGBOEK", STANDAARD))


def schrijf(invoer: dict, kans: float, latency_ms: float, versie: str) -> dict:
    """Eén verzoek, één regel. Geeft de regel terug, handig om te testen."""
    regel = {
        "tijd": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versie": versie,
        "latency_ms": round(latency_ms, 2),
        "kans_op_opzeggen": kans,
        **invoer,
    }
    doel = pad()
    doel.parent.mkdir(parents=True, exist_ok=True)
    with doel.open("a", encoding="utf-8") as f:
        f.write(json.dumps(regel, ensure_ascii=False) + "\n")
    print("voorspelling", json.dumps(regel, ensure_ascii=False), flush=True)
    return regel


def lees(bestand: str | Path | None = None) -> pd.DataFrame:
    """Het logboek als DataFrame. Een leeg of ontbrekend logboek geeft een lege tabel."""
    bestand = Path(bestand or pad())
    if not bestand.exists() or bestand.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_json(bestand, lines=True)
