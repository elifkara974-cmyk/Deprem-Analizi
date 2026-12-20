import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
from sklearn.cluster import DBSCAN
import streamlit as st

st.set_page_config(
    page_title="Ege Bölgesi Sismik CBS ve Analiz", layout="wide"
)

st.title("Ege Bölgesi Sismik CBS ve Analitik Paneli")
st.caption(
    "Veri Kaynağı: AFAD Canlı Açık Veri Servisi & Doğrulanmış CBS Arşivi"
)

df = pd.read_csv("islenmis_deprem_verileri.csv")
monthly_counts = pd.read_csv("aylik_deprem_sayilari.csv")

tarih_adaylari = [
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
t_col = next((c for c in tarih_adaylari if c in df.columns), None)
if t_col:
  df[t_col] = pd.to_datetime(df[t_col], errors="coerce")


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
  r = requests.get(url, params=params, timeout=10)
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


st.sidebar.header("CBS Filtreleme Paneli")
if st.sidebar.button("Canlı Veriyi Yenile"):
  st.cache_data.clear()

if st.sidebar.checkbox("AFAD Akışını Senkronize Et", value=True):
  try:
    yeni = afad_cek()
    if not yeni.empty:
      birlesik = pd.concat([df, yeni], ignore_index=True)
      dup_cols = [
          c
          for c in [t_col, "time", "latitude", "longitude", "magnitude"]
          if c and c in birlesik.columns
      ]
      if dup_cols:
        birlesik = birlesik.drop_duplicates(subset=dup_cols, keep="last")
      df = birlesik
  except Exception as e:
    st.sidebar.warning("Akış Uyarısı: " + str(e))

mag_series = (
    df["magnitude"].dropna()
    if "magnitude" in df.columns
    else pd.Series(dtype=float)
)
if not mag_series.empty:
  min_val = float(mag_series.min())
  max_val = float(mag_series.max())
  min_mag = st.sidebar.slider("Minimum Büyüklük (Mw)", min_val, max_val, min_val)
  filt_df = (
      df[df["magnitude"] >= min_mag]
      .dropna(subset=["latitude", "longitude"])
      .copy()
  )
else:
  filt_df = df.dropna(subset=["latitude", "longitude"]).copy()

st.subheader("Aylık Sismik Aktivite İstatistiği")
ay_df = monthly_counts.copy()
ay_col = ay_df.columns[0]
say_col = ay_df.columns[1] if len(ay_df.columns) > 1 else ay_df.columns[0]
ay_df[ay_col] = ay_df[ay_col].astype(str)
ay_df[say_col] = pd.to_numeric(ay_df[say_col], errors="coerce")
ay_df = ay_df.dropna(subset=[say_col]).reset_index(drop=True)

m1, m2, m3 = st.columns(3)
m1.metric("Toplam Sismik Kayıt", str(int(ay_df[say_col].sum())))
if not ay_df.empty:
  zirve = ay_df.loc[ay_df[say_col].idxmax()]
  son = ay_df.iloc[-1]
  m2.metric(
      "En Yoğun Dönem",
      str(zirve[ay_col]) + " (" + str(int(zirve[say_col])) + ")",
  )
  m3.metric("Son Dönem", str(son[ay_col]) + " (" + str(int(son[say_col])) + ")")

adim = max(1, len(ay_df) // 12)
etiketler = ay_df.loc[::adim, ay_col].tolist()
grafik = (
    alt.Chart(ay_df)
    .mark_line(color="#00f2fe", strokeWidth=3)
    .encode(
        x=alt.X(
            ay_col + ":N",
            sort=ay_df[ay_col].tolist(),
            title="Zaman Çizelgesi",
            axis=alt.Axis(
                values=etiketler, labelAngle=-30, labelOverlap=False
            ),
        ),
        y=alt.Y(
            say_col + ":Q", title="Deprem Adedi", scale=alt.Scale(zero=True)
        ),
        tooltip=[
            alt.Tooltip(ay_col + ":N", title="Dönem"),
            alt.Tooltip(say_col + ":Q", title="Kayıt Sayısı"),
        ],
    )
    .properties(height=360)
    .interactive()
)
st.altair_chart(grafik, width="stretch")

st.subheader("Sismik Kümeleme ve Yüksek Detaylı Uzamsal Dağılım")
katman_sec = st.radio(
    "CBS Altlık Haritası",
    ["Detaylı Uydu (Yeryüzü & Sokaklar)", "Vektör Şehir & Yol Haritası"],
    horizontal=True,
)
buyut = st.checkbox("Tam Ekran Analiz Modunu Aç", value=False)
yukseklik = 750 if buyut else 500

if len(filt_df) > 0:
  db = DBSCAN(eps=10 / 6371.0, min_samples=10, metric="haversine").fit(
      np.radians(filt_df[["latitude", "longitude"]].values)
  )
  filt_df["cluster"] = db.labels_

  palet = [
      [239, 68, 68, 220],
      [59, 130, 246, 220],
      [16, 185, 129, 220],
      [245, 158, 11, 220],
      [168, 85, 247, 220],
      [236, 72, 153, 220],
  ]
  filt_df["renk"] = filt_df["cluster"].apply(
      lambda k: [100, 116, 139, 180]
      if k == -1
      else palet[int(k) % len(palet)]
  )
  filt_df["elev"] = np.clip(
      (filt_df["magnitude"].fillna(1.0) ** 2.2) * 600, 1000, 10000
  )
  filt_df["yaricap"] = np.clip(
      filt_df["magnitude"].fillna(1.0) * 1800, 2500, 18000
  )

  if katman_sec == "Detaylı Uydu (Yeryüzü & Sokaklar)":
    # Google Earth benzeri yüksek detaylı uydu katmanı
    tile_layer = pdk.Layer(
        "TileLayer",
        data=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        min_zoom=0,
        max_zoom=19,
        tile_size=256,
    )
    # Sokak & İdari sınır overlay katmanı
    label_layer = pdk.Layer(
        "TileLayer",
        data=(
            "https://services.arcgisonline.com/ArcGIS/rest/services/"
            "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
        ),
        min_zoom=0,
        max_zoom=19,
    )
    scatter = pdk.Layer(
        "ColumnLayer",
        data=filt_df,
        get_position=["longitude", "latitude"],
        get_elevation="elev",
        elevation_scale=1,
        radius="yaricap",
        get_fill_color="renk",
        pickable=True,
        extruded=True,
    )
    layers = [tile_layer, label_layer, scatter]
  else:
    tile_layer = pdk.Layer(
        "TileLayer",
        data=(
            "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
        ),
        min_zoom=0,
        max_zoom=19,
        subdomains="abcd",
    )
    scatter = pdk.Layer(
        "ScatterplotLayer",
        data=filt_df,
        get_position=["longitude", "latitude"],
        get_radius="yaricap",
        get_fill_color="renk",
        pickable=True,
        stroked=True,
        get_line_color=[255, 255, 255, 200],
        line_width_min_pixels=1,
    )
    layers = [tile_layer, scatter]

  view = pdk.ViewState(
      latitude=float(filt_df["latitude"].mean()),
      longitude=float(filt_df["longitude"].mean()),
      zoom=7,
      pitch=40,
      bearing=15,
  )

  tooltip = {
      "html": (
          "<b>CBS Küme:</b> {cluster}<br/><b>Moment Büyüklüğü:</b> {magnitude}"
          " Mw<br/><b>Derinlik:</b> {depth} km"
      ),
      "style": {"backgroundColor": "#0f172a", "color": "#f8fafc"},
  }

  deck = pdk.Deck(
      layers=layers,
      initial_view_state=view,
      tooltip=tooltip,
  )
  st.pydeck_chart(deck, height=yukseklik, width="stretch")

  if buyut:
    st.write("### Sismik Ham Veri Modeli")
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

st.subheader("Son Deprem Sismogram Kayıtları")
adet = st.selectbox("Gösterilecek Kayıt Sayısı", [10, 20, 50], index=0)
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

with st.expander("Toplu Saha Verisi Entegrasyonu (Manuel Girdi)"):
  st.caption(
      "Format: Tarih/Saat (YYYY-AA-GG SS:DD:SS), Enlem, Boylam, Büyüklük,"
      " Derinlik"
  )
  toplu_metin = st.text_area(
      "Saha Veri Girişi",
      height=140,
      placeholder=(
          "2026-12-10 14:20:00, 38.4200, 27.1400, 3.2, 11.0\n2026-12-10"
          " 15:10:00, 37.8500, 29.1000, 2.8, 8.5"
      ),
  )
  if st.button("Veritabanına İşle"):
    eklenen = []
    hatali = []
    sira = 0
    for satir in toplu_metin.strip().splitlines():
      if not satir.strip():
        continue
      sira += 1
      parcalar = [
          p.strip() for p in satir.replace(";", ",").split(",") if p.strip()
      ]
      if len(parcalar) < 4:
        hatali.append("Satır " + str(sira) + ": eksik alan")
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
        eklenen.append(kayit)
      except Exception:
        hatali.append("Satır " + str(sira) + ": biçim hatası")

    if eklenen:
      guncel_df = pd.concat(
          [df, pd.DataFrame(eklenen)], ignore_index=True
      )
      guncel_df.to_csv("islenmis_deprem_verileri.csv", index=False)
      st.cache_data.clear()
      st.success("Sistem İşlendi: " + str(len(eklenen)) + " kayıt eklendi.")
    else:
      st.warning("Eklenecek geçerli saha verisi bulunamadı.")

    if hatali:
      st.error("Doğrulama Hataları: " + " | ".join(hatali))

