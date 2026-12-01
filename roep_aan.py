"""Roep een endpoint aan, het jouwe of dat van je buur.

python roep_aan.py                           # je eigen, op http://127.0.0.1:8000
python roep_aan.py http://192.168.1.23:8000  # dat van je buur

Pas KLANT aan als je buur een ander contract heeft. Dat is het punt.
"""

import sys
import time

import httpx

KLANT = {
    "maanden_klant": 14,
    "contract": "maand",
    "maandbedrag": 39.5,
    "data_gb": 12.0,
    "klantendienst_contacten": 3,
    "toestel_via_telko": 1,
}


def main(argv: list[str]) -> None:
    basis = argv[0] if argv else "http://127.0.0.1:8000"

    antwoord = httpx.post(f"{basis}/predict", json=KLANT, timeout=5)
    print(antwoord.status_code, antwoord.reason_phrase)
    print(antwoord.json())
    if antwoord.status_code != 200:
        return

    # Hoe lang duurt één verzoek, over het netwerk? Vergelijk met meet.py van de opener.
    with httpx.Client(base_url=basis, timeout=5) as client:
        start = time.perf_counter()
        for _ in range(100):
            client.post("/predict", json=KLANT)
        per_stuk = (time.perf_counter() - start) / 100
    print(f"100 verzoeken, gemiddeld {per_stuk * 1000:.1f} ms per verzoek")


if __name__ == "__main__":
    main(sys.argv[1:])
