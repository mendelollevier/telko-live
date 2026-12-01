# Labo 8: het Telko-endpoint van labo 7 in een container.
#
#   python -m src.train               # eerst: maakt models/model.joblib
#   docker build -t telko-api:1.0 .
#   docker run --rm -p 8000:8000 telko-api:1.0
#
# Open daarna http://127.0.0.1:8000/docs

# 1. Basisimage: Python, en verder zo weinig mogelijk.
#    Niet alpine: daar bestaan geen kant-en-klare wheels voor pandas en scikit-learn.
FROM python:3.12-slim

# 2. Alles wat volgt, gebeurt in /app in de container.
WORKDIR /app

# 3. Eerst enkel de dependencies. Deze laag komt uit de cache zolang
#    requirements.txt niet verandert, ook als je code wel verandert.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Dan de code, de configuratie en het model. Vergeet het model niet.
COPY src/ src/
COPY configs/ configs/
COPY models/ models/

# 5. Documentatie: op deze poort luistert de app.
EXPOSE 8000

# 6. Wat er draait als de container start. 0.0.0.0, anders is de app
#    enkel bereikbaar van binnen de container zelf.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
