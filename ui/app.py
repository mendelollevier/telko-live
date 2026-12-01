"""Een klein scherm voor de Telko-API, in zijn eigen container.

Deze app voorspelt zelf niets. Ze stuurt de klant naar de API en toont het antwoord.
Waar de API staat, komt uit de omgevingsvariabele API_URL: in compose.yaml is dat
http://api:8000, de naam van de service. Niet localhost: dat is deze container zelf.
"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.title("Telko: zegt deze klant op?")
st.caption(f"API: {API_URL}")

maanden_klant = st.number_input("Maanden klant", min_value=0, max_value=600, value=14)
contract = st.selectbox("Contract", ["maand", "1 jaar", "2 jaar"])
maandbedrag = st.number_input("Maandbedrag (euro)", min_value=0.0, max_value=200.0, value=39.5)
data_gb = st.number_input("Data per maand (GB)", min_value=0.0, value=12.0)
contacten = st.number_input("Contacten met de klantendienst", min_value=0, value=3)
toestel = st.checkbox("Toestel via Telko", value=True)

if st.button("Voorspel"):
    klant = {
        "maanden_klant": int(maanden_klant),
        "contract": contract,
        "maandbedrag": float(maandbedrag),
        "data_gb": float(data_gb),
        "klantendienst_contacten": int(contacten),
        "toestel_via_telko": int(toestel),
    }
    try:
        antwoord = httpx.post(f"{API_URL}/predict", json=klant, timeout=5)
        antwoord.raise_for_status()
    except httpx.HTTPError as fout:
        st.error(f"De API antwoordt niet: {fout}")
    else:
        kans = antwoord.json()["kans_op_opzeggen"]
        st.metric("Kans op opzeggen", f"{kans:.1%}")
