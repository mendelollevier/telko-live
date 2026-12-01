"""Is de input van vandaag nog dezelfde als die waarop het model getraind werd?

python -m src.drift                      # het hele logboek tegen de trainingsdata
python -m src.drift --laatste 200        # enkel de laatste 200 verzoeken

Per feature één getal: de populatiestabiliteitsindex (PSI). Vuistregel uit de kredietsector,
waar PSI vandaan komt:

    < 0.10     niets aan de hand
    0.10-0.25  kijk ernaar
    > 0.25     de verdeling is verschoven, het model ziet iets wat het niet kent

Geeft exit code 1 als één feature boven de drempel uit `configs/default.yaml` gaat. Zo kan
een schema of een pipeline erop reageren, net als op een falende test.
"""

import sys

import numpy as np
import pandas as pd

from . import logboek
from .config import alle_features, laad_config
from .data import laad_data

# Een lege klasse geeft log(0). Een heel klein aandeel in de plaats, zoals elke implementatie doet.
EPS = 1e-4


def psi(referentie: np.ndarray, huidig: np.ndarray) -> float:
    """PSI tussen twee verdelingen die al in dezelfde klassen zijn ingedeeld.

    `referentie` en `huidig` zijn aandelen per klasse: ze tellen elk op tot 1.

        PSI = som over de klassen van (huidig - referentie) * ln(huidig / referentie)
    """
    r = np.clip(referentie, EPS, None)
    h = np.clip(huidig, EPS, None)
    # TODO 2 (labo 10): de formule hierboven, in één regel numpy.
    #   r en h zijn arrays: (h - r) en h / r werken per klasse. np.log en np.sum bestaan.
    return 0.0


def aandelen(referentie: pd.Series, huidig: pd.Series, n_klassen: int = 10):
    """Deel beide reeksen in dezelfde klassen in en geef de aandelen per klasse.

    Getallen: tien klassen op de kwantielen van de referentie, zodat elke klasse daar ongeveer
    even vol zit. Wat buiten het bereik van de referentie valt, komt in de buitenste klasse.
    Tekst: één klasse per waarde, ook voor waarden die de referentie nooit zag.
    """
    if pd.api.types.is_numeric_dtype(referentie):
        grenzen = np.unique(np.quantile(referentie, np.linspace(0, 1, n_klassen + 1)))
        grenzen[0], grenzen[-1] = -np.inf, np.inf
        r = pd.cut(referentie, grenzen).value_counts(normalize=True, sort=False)
        h = pd.cut(huidig, grenzen).value_counts(normalize=True, sort=False)
        return r.to_numpy(), h.to_numpy()
    waarden = sorted(set(referentie) | set(huidig))
    r = referentie.value_counts(normalize=True).reindex(waarden, fill_value=0)
    h = huidig.value_counts(normalize=True).reindex(waarden, fill_value=0)
    return r.to_numpy(), h.to_numpy()


def rapport(referentie: pd.DataFrame, huidig: pd.DataFrame, features: list[str]) -> pd.Series:
    """De PSI per feature, de grootste bovenaan."""
    waarden = {f: psi(*aandelen(referentie[f], huidig[f])) for f in features}
    return pd.Series(waarden, name="psi").sort_values(ascending=False)


def main(argv: list[str]) -> int:
    cfg = laad_config()
    drempel = cfg["monitoring"]["drempel_psi"]

    referentie = laad_data(cfg["data"]["pad"])
    huidig = logboek.lees()
    if "--laatste" in argv:
        huidig = huidig.tail(int(argv[argv.index("--laatste") + 1]))
    if len(huidig) < cfg["monitoring"]["minimum_verzoeken"]:
        print(f"Pas {len(huidig)} verzoeken in het logboek. Te weinig om iets te zeggen.")
        return 0

    uitslag = rapport(referentie, huidig, alle_features(cfg))
    print(f"{len(huidig)} verzoeken tegen {len(referentie)} trainingsklanten\n")
    for feature, waarde in uitslag.items():
        teken = "ALARM" if waarde > drempel else ("kijk" if waarde > 0.10 else "ok")
        print(f"  {feature:<26} {waarde:6.3f}   {teken}")

    te_hoog = uitslag[uitslag > drempel]
    if te_hoog.empty:
        print(f"\nGeen drift boven {drempel}.")
        return 0
    print(f"\nDRIFT: {', '.join(te_hoog.index)} boven {drempel}.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
