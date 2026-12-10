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
    st.sidebar.warning("AFAD çekilemedi: " + str(e))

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

with st.expander("Toplu Manuel Veri Yapıştır (5 Satır / İsteğe Bağlı)"):
  st.caption(
      "Her satıra şu sırayla yaz veya yapıştır: tarih, enlem, boylam,"
      " büyüklük, derinlik"
  )
  toplu_metin = st.text_area(
      "Deprem Satırları",
      height=150,
      placeholder=(
          "2026-12-10, 38.4200, 27.1400, 3.2, 11.0\n"
          "2026-12-10, 37.8500, 29.1000, 2.8, 8.5\n"
          "2026-12-10, 39.1200, 26.8500, 4.1, 14.2\n"
          "2026-12-10, 38.1000, 28.4000, 2.5, 9.0\n"
          "2026-12-10, 37.2000, 28.3500, 3.0, 10.4"
      ),
  )
  if st.button("Yapıştırılan Satırları Ekle"):
    eklenen_kayitlar = []
    hatali_satirlar = []
    sira = 0
    for satir in toplu_metin.strip().splitlines():
      if not satir.strip():
        continue
      sira += 1
      parcalar = [
          p.strip() for p in satir.replace(";", ",").split(",") if p.strip()
      ]
      if len(parcalar) < 4:
        hatali_satirlar.append("Satır " + str(sira) + ": eksik alan")
        continue
      try:
        dt_val = pd.to_datetime(parcalar[0], errors="raise")
        lat_val = float(parcalar[1])
        lon_val = float(parcalar[2])
        mag_val = float(parcalar[3])
        depth_val = float(parcalar[4]) if len(parcalar) >= 5 else np.nan

        kayit = {
            "latitude": lat_val,
            "longitude": lon_val,
            "magnitude": mag_val,
            "depth": depth_val,
        }
        kayit[t_col if t_col else "tarih"] = dt_val if t_col else parcalar[0]
        eklenen_kayitlar.append(kayit)
      except Exception:
        hatali_satirlar.append("Satır " + str(sira) + ": biçim hatası")

    if eklenen_kayitlar:
      guncel_df = pd.concat(
          [df, pd.DataFrame(eklenen_kayitlar)], ignore_index=True
      )
      guncel_df.to_csv("islenmis_deprem_verileri.csv", index=False)
      st.cache_data.clear()
      st.success(str(len(eklenen_kayitlar)) + " satır eklendi.")
    else:
      st.warning("Eklenecek geçerli satır bulunamadı.")

    if hatali_satirlar:
      st.error("Atlanan satırlar: " + " | ".join(hatali_satirlar))





