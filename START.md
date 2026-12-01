# Start van labo 10

Dit is het volledige Telko-project zoals het er bij het begin van labo 10 uitziet: alle
vorige labo's afgewerkt, plus de TODO's van labo 10. Je hebt je map van vorige week dus niet nodig.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.train             # maakt models/model.joblib, AUC 0.739
pytest                          # 6 failed, 28 passed: de TODO's van vandaag
```

`models/` zit niet in de zip, zoals het hoort: het model wordt gebouwd, niet gecommit.
Train het dus eerst. Volg daarna het labo-blad vanaf deel 1.

**Wil je verder met je eigen map?** Zet deze zip er niet zomaar overheen, want dan
overschrijf je je eigen wijzigingen. Vergelijk eerst, en hou je eigen model.
