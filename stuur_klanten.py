"""Stuur een reeks klanten naar een endpoint, gewoon of bewust verschoven.

python stuur_klanten.py                                  # 200 gewone klanten, lokaal
python stuur_klanten.py --verschoven                     # 200 klanten na de 5G-campagne
python stuur_klanten.py https://telko-jouwnaam.onrender.com --verschoven --aantal 150

Gewone klanten komen rechtstreeks uit de trainingsdata. De verschoven klanten zijn wat Telko
krijgt na een campagne met een 5G-abonnement: nieuwe klanten, maandcontract, veel meer data.
Elke klant is geldig. Pydantic laat ze allemaal door. Dat is het punt.
"""

import sys
import time

import httpx
import pandas as pd

VELDEN = [
    "maanden_klant",
    "contract",
    "maandbedrag",
    "data_gb",
    "klantendienst_contacten",
    "toestel_via_telko",
]


def gewone_klanten(n: int, seed: int = 0) -> pd.DataFrame:
    return pd.read_csv("data/telko_klanten.csv").sample(n, random_state=seed)[VELDEN]


def verschoven_klanten(n: int, seed: int = 1) -> pd.DataFrame:
    df = gewone_klanten(n, seed).copy()
    df["maanden_klant"] = (df["maanden_klant"] % 6).astype(int)  # allemaal nieuw
    df["contract"] = "maand"  # de campagne is een maandformule
    df["data_gb"] = (df["data_gb"] * 4).round(1)  # 5G: vier keer zoveel data
    return df


def main(argv: list[str]) -> None:
    url = next((a for a in argv if a.startswith("http")), "http://127.0.0.1:8000")
    n = int(argv[argv.index("--aantal") + 1]) if "--aantal" in argv else 200
    verschoven = "--verschoven" in argv
    klanten = verschoven_klanten(n) if verschoven else gewone_klanten(n)

    geweigerd, kansen = 0, []
    start = time.perf_counter()
    with httpx.Client(base_url=url, timeout=90) as client:
        for klant in klanten.to_dict(orient="records"):
            antwoord = client.post("/predict", json=klant)
            if antwoord.status_code == 200:
                kansen.append(antwoord.json()["kans_op_opzeggen"])
            else:
                geweigerd += 1
    duur = time.perf_counter() - start

    soort = "verschoven" if verschoven else "gewone"
    print(f"{len(klanten)} {soort} klanten naar {url} in {duur:.1f} s")
    print(f"  geweigerd: {geweigerd}")
    if kansen:
        print(f"  gemiddelde kans op opzeggen: {sum(kansen) / len(kansen):.1%}")


if __name__ == "__main__":
    main(sys.argv[1:])
