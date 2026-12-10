import altair as alt
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import DBSCAN
import streamlit as st

st.set_page_config(page_title="Ege Bölgesi Deprem Analizi", layout="wide")
st.title("Ege Bölgesi Deprem Analizi")
st.caption(
    "**Veri Kaynağı:** AFAD Açık Deprem Verisi (deprem.afad.gov.tr) & Yerel"
    " CSV"
)

df = pd.read_csv("islenmis_deprem_verileri.csv")
monthly_counts = pd.read_csv("aylik_deprem_sayilari.csv")

t_col = next(
    (c for c in ["time", "date", "tarih", "event_time"] if c in df.columns), None
)
if t_col:
  df[t_col] = pd.to_datetime(df[t_col], errors="coerce")


@st.cache_data(ttl=900)
def afad_cek():
  end_dt = pd.Timestamp.utcnow()
  start_dt = end_dt - pd.Timedelta(days=7)
  r = requests.get(
      "https://deprem.afad.gov.tr/apiv2/event/filter",
      params={
          "start": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
          "end": end_dt.strftime("%Y-%m-%dT%H:%M:%S"),
          "minlat": 35.5,
          "maxlat": 41.0,
          "minlon": 25.0,
          "maxlon": 31.0,
          "format": "json",
      },
      timeout=10,
  )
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


st.sidebar.header("Filtreler ve Veri")
if st.sidebar.button("Verileri Güncelle"):
  st.cache_data.clear()

if st.sidebar.checkbox("AFAD'dan otomatik veri çek", value=True):
  try:
    yeni = afad_cek()
    if not yeni.empty:
      birlesik = pd.concat([df, yeni], ignore_index=True)
      dup_cols = [
          c
          for c in ["time", "latitude", "longitude", "magnitude"]
          if c in birlesik.columns
      ]
      if dup_cols:
        birlesik = birlesik.drop_duplicates(subset=dup_cols, keep="last")
      df = birlesik
  except Exception as e:
    st.sidebar.warning("AFAD çekile
     
    
  
 
