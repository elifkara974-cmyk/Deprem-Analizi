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
    st.sidebar.warning(f"AFAD çekilemedi: {e}")

min_mag = st.sidebar.slider(
    "Minimum Büyüklük",
    float(df["magnitude"].min()),
    float(df["magnitude"].max()),
    float(df["magnitude"].min()),
)
filt_df = (
    df[df["magnitude"] >= min_mag]
    .dropna(subset=["latitude", "longitude"])
    .copy()
)

st.subheader("Aylık Deprem Sayıları")
st.line_chart(monthly_counts.set_index(monthly_counts.columns[0]), width="stretch")

st.subheader("Deprem Kümeleme Haritası")
buyut = st.checkbox("Haritayı Büyüt ve Detayları Göster", value=False)
yukseklik = 720 if buyut else 420

if len(filt_df) > 0:
  db = DBSCAN(eps=10 / 6371.0, min_samples=10, metric="haversine").fit(
      np.radians(filt_df[["latitude", "longitude"]].values)
  )
  filt_df["cluster"] = db.labels_
  filt_df["boyut"] = np.clip(
      (filt_df["magnitude"].fillna(1.0) ** 2) * 18, 25, 400
  )
  st.map(
      filt_df,
      latitude="latitude",
      longitude="longitude",
      size="boyut",
      height=yukseklik,
      width="stretch",
  )
  if buyut:
    cols = [
        c
        for c in [
            t_col,
            "location",
            "latitude",
            "longitude",
            "magnitude",
            "depth",
            "cluster",
        ]
        if c and c in filt_df.columns
    ]
    st.dataframe(filt_df[cols], width="stretch")

st.subheader("Son Depremler")
adet = st.selectbox("Gösterilecek son deprem sayısı", [10, 20, 50], index=0)
son_df = (
    df.sort_values(by=t_col, ascending=False).head(adet)
    if t_col
    else df.tail(adet).iloc[::-1]
)
g_cols = [
    c
    for c in [t_col, "location", "latitude", "longitude", "magnitude", "depth"]
    if c and c in son_df.columns
]
st.dataframe(
    son_df[g_cols if g_cols else son_df.columns], width="stretch"
)

st.subheader("Yeni Deprem Verisi Ekle")
with st.form("deprem_form"):
  tarih = st.date_input("Tarih")
  enlem = st.number_input("Enlem", format="%.4f")
  boylam = st.number_input("Boylam", format="%.4f")
  buyukluk = st.number_input("Büyüklük", format="%.2f")
  derinlik = st.number_input("Derinlik (km)", format="%.2f")
  if st.form_submit_button("Veriyi Kaydet"):
    kayit = {
        "latitude": enlem,
        "longitude": boylam,
        "magnitude": buyukluk,
        "depth": derinlik,
    }
    kayit[t_col if t_col else "tarih"] = (
        pd.to_datetime(tarih) if t_col else tarih
    )
    pd.concat([df, pd.DataFrame([kayit])], ignore_index=True).to_csv(
        "islenmis_deprem_verileri.csv", index=False
    )
    st.cache_data.clear()
    st.success("Yeni deprem verisi kaydedildi.")
