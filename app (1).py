import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.cluster import DBSCAN

st.set_page_config(page_title="Ege Bölgesi Deprem Analizi", layout="wide")
st.title("Ege Bölgesi Deprem Analizi")

VERI_KAYNAGI_METNI = "AFAD Açık Deprem Verisi (deprem.afad.gov.tr) & Yerel CSV Veri Seti"
st.caption(f"**Veri Kaynağı:** {VERI_KAYNAGI_METNI}")

ANA_CSV = "islenmis_deprem_verileri.csv"
AYLIK_CSV = "aylik_deprem_sayilari.csv"


def tarih_kolonu_bul(df: pd.DataFrame):
    for col in ["time", "date", "tarih", "event_time", "timestamp"]:
        if col in df.columns:
            return col
    return None


@st.cache_data(ttl=900)
def afad_verisi_cek(gun_sayisi: int = 7) -> pd.DataFrame:
    end_dt = pd.Timestamp.utcnow()
    start_dt = end_dt - pd.Timedelta(days=gun_sayisi)
    url = "https://deprem.afad.gov.tr/apiv2/event/filter"
    params = {
        "start": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "end": end_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "minlat": 35.5,
        "maxlat": 41.0,
        "minlon": 25.0,
        "maxlon": 31.0,
        "format": "json",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    raw = resp.json()
    if not isinstance(raw, list) or len(raw) == 0:
        return pd.DataFrame()

    df_afad = pd.DataFrame(raw)
    rename_map = {
        "date": "time",
        "lat": "latitude",
        "lon": "longitude",
        "mag": "magnitude",
        "depth": "depth",
        "location": "location",
    }
    df_afad = df_afad.rename(columns={k: v for k, v in rename_map.items() if k in df_afad.columns})
    for num_col in ["latitude", "longitude", "magnitude", "depth"]:
        if num_col in df_afad.columns:
            df_afad[num_col] = pd.to_numeric(df_afad[num_col], errors="coerce")
    if "time" in df_afad.columns:
        df_afad["time"] = pd.to_datetime(df_afad["time"], errors="coerce")
    return df_afad.dropna(subset=["latitude", "longitude", "magnitude"])


# Verileri yükle
df = pd.read_csv(ANA_CSV)
monthly_counts = pd.read_csv(AYLIK_CSV)

for num_col in ["latitude", "longitude", "magnitude", "depth"]:
    if num_col in df.columns:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

t_col = tarih_kolonu_bul(df)
if t_col:
    df[t_col] = pd.to_datetime(df[t_col], errors="coerce")

# Yan panel: Otomatik / Manuel veri çekme ve büyüklük filtresi
st.sidebar.header("Filtreler ve Veri Güncelleme")
otomatik_cek = st.sidebar.checkbox("AFAD'dan otomatik veri çek (Ege)", value=True)
if st.sidebar.button("Verileri Şimdi Güncelle"):
    st.cache_data.clear()

if otomatik_cek:
    try:
        yeni_afad = afad
