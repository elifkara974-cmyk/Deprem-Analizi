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
    "Tarih / Saat": "Tarih / Saat",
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

TARIH_ADAYLARI = [
    "time",
    "date",
    "tarih",
    "event_time",
    "timestamp",
    "Date",
    "Tarih",
    "Oluş Tarihi",
    "olus_tarihi",
]


def guvenli_tarih_serisi(series: pd.Series) -> pd.Series:
  parsed = pd.to_datetime(series, errors="coerce", utc=True)
  return parsed.dt.tz_localize(None)


def tarih_sutunu_hazirla(veri: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
  d = veri.copy()
  adaylar = [c for c in TARIH_ADAYLARI if c in d.columns]
  ek_adaylar = [
      c
      for c in d.columns
      if c not in adaylar
      and any(
          k in c.lower()
          for k in ["tarih", "date", "time", "zaman", "olus", "timestamp"]
      )
  ]
  tum_adaylar = adaylar + ek_adaylar
  if not tum_adaylar:
    return d, None

  birlesik_tarih = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
  for col in tum_adaylar:
    birlesik_tarih = birlesik_tarih.fillna(guvenli_tarih_serisi(d[col]))

  d["time"] = birlesik_tarih
  return d, "time"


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
    d["time"] = guvenli_tarih_serisi(d["time"])
  return d.dropna(subset=["latitude", "longitude", "magnitude"])


try:
  df, monthly_counts = yerel_verileri_yukle()
except Exception as e:
  st.error(f"Yerel CSV dosyaları okunamadı: {e}")
  st.stop()

df, t_col = tarih_sutunu_hazirla(df)

st.sidebar.header("Filtreler ve Veri")
if st.sidebar.button("Önbelleği Temizle ve Yenile"):
  st.cache_data.clear()
  st.rerun()

afad_aktif = st.sidebar.checkbox("AFAD otomatik veri çek (7 gün)", value=True)
if afad_aktif:
  try:
    yeni = afad_cek()
    if not yeni.empty:
      yeni, _ = tarih_sutunu_hazirla(yeni)
      birlesik = pd.concat([df, yeni], ignore_index=True)
      birlesik, t_col = tarih_sutunu_hazirla(birlesik)
      dup_cols = [
          c
          for c in [t_col, "latitude", "longitude", "magnitude"]
          if c and c in birlesik.columns
      ]
      if dup_cols:
        birlesik = birlesik.drop_duplicates(subset=dup_cols, keep="last")
      df = birlesik
  except Exception as e:
    st.sidebar.warning(f"AFAD senkronizasyonu atlandı: {e}")

for c in ["latitude", "longitude", "magnitude", "depth"]:
  if c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="coerce")

mag_series = (
    df["magnitude"].dropna()
    if "magnitude" in df.columns
    else pd.Series(dtype=float)
)
if not mag_series.empty:
  min_val = float(mag_series.min())
  max_val = float(mag_series.max())
  min_mag = st.sidebar.slider(
      "Minimum Büyüklük (Mw)", min_val, max_val, min_val
  )
  filt_df = (
      df[df["magnitude"] >= min_mag]
      .dropna(subset=["latitude", "longitude"])
      .copy()
  )
else:
  filt_df = df.dropna(subset=["latitude", "longitude"]).copy()

eps_km = st.sidebar.slider("DBSCAN Yarıçap (km)", 5, 40, 15)
min_samples = st.sidebar.slider("DBSCAN Min. Nokta", 3, 25, 8)

st.subheader("Aylık Deprem Sayıları")
ay_df = monthly_counts.copy()
ay_col = ay_df.columns[0]
say_col = ay_df.columns
