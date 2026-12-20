import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
from sklearn.cluster import DBSCAN
import streamlit as st

st.set_page_config(
    page_title="Ege Bölgesi Deprem Analizi & CBS", layout="wide"
)

TR_KOLONLAR = {
    "time": "Tarih / Saat",
    "date": "Tarih / Saat",
    "tarih": "Tarih / Saat",
    "event_time": "Tarih / Saat",
    "timestamp": "Tarih / Saat",
    "Date": "Tarih / Saat",
    "Tarih": "Tarih / Saat",
    "Oluş Tarihi": "Tarih / Saat",
    "olus_tarihi": "Tarih / Saat",
    "location": "Konum",
    "latitude": "Enlem",
    "longitude": "Boylam",
    "magnitude": "Büyüklük (Mw)",
    "depth": "Derinlik (km)",
    "cluster": "Küme",
}

st.title("Ege Bölgesi Deprem Analizi ve Kümeleme Paneli")
st.caption(
    "Kaynak: AFAD Açık Veri Servisi (deprem.afad.gov.tr, son 7 gün,"
    " TTL=900sn) + Yerel CSV Arşivi"
)


@st.cache_data(ttl=900)
def yerel_verileri_yukle():
  ana_df = pd.read_csv("islenmis_deprem_verileri.csv")
  aylik_df = pd.read_csv("aylik_deprem_sayilari.csv")
  return ana_df, aylik_df


@st.cache_data(ttl=900)
def afad_cek():
  end_dt = pd.Timestamp.utcnow()
  start_dt = end_dt - pd.Timedelta(days=7)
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
  r = requests.get(url, params=params, timeout=12)
  r.raise_for_status()
  d = pd.DataFrame(r.json())
  if d.empty:
    return d
  d = d.rename(
      columns={
          "date": "time",
          "lat": "latitude",
          "lon": "longitude",
          "mag": "magnitude",
      }
  )
  for c in ["latitude", "longitude", "magnitude", "depth"]:
    if c in d.columns:
      d[c] = pd.to_numeric(d[c], errors="coerce")
  if "time" in d.columns:
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
  return d.dropna(subset=["latitude", "longitude", "magnitude"])


try:
  df, monthly_counts = yerel_verileri_yukle()
except Exception as e:
  st.error(f"Yerel CSV dosyaları okunamadı: {e}")
  st.stop()

tarih_adaylari = [
    "time",
    "date",
    "tarih",
    "event_
