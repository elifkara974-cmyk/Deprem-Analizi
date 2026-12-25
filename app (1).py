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
say_col = ay_df.columns[1] if len(ay_df.columns) > 1 else ay_df.columns[0]
ay_df[ay_col] = ay_df[ay_col].astype(str)
ay_df[say_col] = pd.to_numeric(ay_df[say_col], errors="coerce")
ay_df = ay_df.dropna(subset=[say_col]).reset_index(drop=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Toplam Aylık Kayıt", f"{int(ay_df[say_col].sum()):,}")
if not ay_df.empty:
  zirve = ay_df.loc[ay_df[say_col].idxmax()]
  son = ay_df.iloc[-1]
  m2.metric("En Yoğun Ay", f"{zirve[ay_col]} ({int(zirve[say_col])})")
  m3.metric("Son Dönem", f"{son[ay_col]} ({int(son[say_col])})")
m4.metric("Haritadaki Kayıt", f"{len(filt_df):,}")

if not ay_df.empty:
  adim = max(1, len(ay_df) // 12)
  etiketler = ay_df.loc[::adim, ay_col].tolist()
  grafik = (
      alt.Chart(ay_df)
      .mark_line(color="#0ea5e9", strokeWidth=2.5, point=True)
      .encode(
          x=alt.X(
              f"{ay_col}:N",
              sort=ay_df[ay_col].tolist(),
              title="Dönem",
              axis=alt.Axis(
                  values=etiketler, labelAngle=-30, labelOverlap=False
              ),
          ),
          y=alt.Y(
              f"{say_col}:Q",
              title="Deprem Sayısı",
              scale=alt.Scale(zero=True),
          ),
          tooltip=[
              alt.Tooltip(f"{ay_col}:N", title="Dönem"),
              alt.Tooltip(f"{say_col}:Q", title="Deprem Sayısı"),
          ],
      )
      .properties(height=340)
      .interactive()
  )
  st.altair_chart(grafik, use_container_width=True)

st.subheader("DBSCAN Kümeleme Haritası")
c_alt, c_mod, c_boy = st.columns([2, 2, 1])
katman_sec = c_alt.radio(
    "Altlık", ["Uydu (Esri)", "Sokak (Carto)"], horizontal=True
)
cizim_modu = c_mod.radio(
    "Gösterim", ["Nokta (Net)", "3D Sütun"], horizontal=True
)
buyut = c_boy.checkbox("Detay Tablosu", value=False)
yukseklik = 680 if buyut else 460

if filt_df.empty:
  st.warning("Seçili filtreye uyan koordinatlı deprem kaydı bulunamadı.")
else:
  coords = np.radians(filt_df[["latitude", "longitude"]].to_numpy())
  db = DBSCAN(
      eps=eps_km / 6371.0, min_samples=min_samples, metric="haversine"
  ).fit(coords)
  filt_df["cluster"] = db.labels_

  palet = [
      [239, 68, 68, 210],
      [59, 130, 246, 210],
      [16, 185, 129, 210],
      [245, 158, 11, 210],
      [168, 85, 247, 210],
      [236, 72, 153, 210],
  ]
  filt_df["renk"] = filt_df["cluster"].apply(
      lambda k: [148, 163, 184, 150]
      if k == -1
      else palet[int(k) % len(palet)]
  )
  mag_fill = (
      filt_df["magnitude"].fillna(1.5)
      if "magnitude" in filt_df.columns
      else pd.Series(1.5, index=filt_df.index)
  )
  filt_df["yaricap"] = np.clip(mag_fill * 1800, 2500, 18000)
  filt_df["elev"] = np.clip((mag_fill**2) * 600, 1000, 12000)

  map_df = filt_df.copy()
  if t_col and t_col in map_df.columns:
    dt_map = guvenli_tarih_serisi(map_df[t_col])
    map_df["zaman_str"] = dt_map.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("-")
  else:
    map_df["zaman_str"] = "-"
  if "depth" not in map_df.columns:
    map_df["depth"] = np.nan
  map_df["depth_str"] = map_df["depth"].fillna(-1).round(1).astype(str)
  map_df["mag_str"] = mag_fill.round(1).astype(str)

  keep_cols = [
      "latitude",
      "longitude",
      "cluster",
      "renk",
      "yaricap",
      "elev",
      "zaman_str",
      "depth_str",
      "mag_str",
  ]
  if "location" in map_df.columns:
    keep_cols.append("location")
  map_payload = map_df[keep_cols].to_dict(orient="records")

  layers = []
  map_style = "light"
  if katman_sec == "Uydu (Esri)":
    layers.append(
        pdk.Layer(
            "TileLayer",
            data=(
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/tile/{z}/{y}/{x}"
            ),
            min_zoom=0,
            max_zoom=19,
            tile_size=256,
        )
    )
    map_style = None

  if cizim_modu == "3D Sütun":
    layers.append(
        pdk.Layer(
            "ColumnLayer",
            data=map_payload,
            get_position=["longitude", "latitude"],
            get_elevation="elev",
            elevation_scale=1,
            radius="yaricap",
            get_fill_color="renk",
            pickable=True,
            extruded=True,
        )
    )
  else:
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=map_payload,
            get_position=["longitude", "latitude"],
            get_radius="yaricap",
            get_fill_color="renk",
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 220],
            line_width_min_pixels=1,
        )
    )

  view = pdk.ViewState(
      latitude=float(map_df["latitude"].mean()),
      longitude=float(map_df["longitude"].mean()),
      zoom=6.5,
      pitch=35 if cizim_modu == "3D Sütun" else 0,
  )
  tooltip = {
      "html": (
          "<b>Küme:</b> {cluster}<br/><b>Büyüklük:</b> {mag_str}"
          " Mw<br/><b>Derinlik:</b> {depth_str} km<br/><b>Zaman:</b>"
          " {zaman_str}"
      ),
      "style": {"backgroundColor": "#0f172a", "color": "#f8fafc"},
  }
  deck = pdk.Deck(
      layers=layers,
      initial_view_state=view,
      map_style=map_style,
      tooltip=tooltip,
  )
  st.pydeck_chart(deck, height=yukseklik, use_container_width=True)

  kume_say = filt_df[filt_df["cluster"] != -1]["cluster"].nunique()
  gurultu_say = int((filt_df["cluster"] == -1).sum())
  st.caption(
      f"Aktif küme sayısı: {kume_say} | Gürültü (-1) kayıt: {gurultu_say}"
  )

  if buyut:
    detay_df = filt_df.copy()
    if t_col and t_col in detay_df.columns:
      dt_detay = guvenli_tarih_serisi(detay_df[t_col])
      detay_df["Tarih / Saat"] = (
          dt_detay.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("-")
      )
    else:
      detay_df["Tarih / Saat"] = "-"
    cols = [
        c
        for c in [
            "Tarih / Saat",
            "location",
            "latitude",
            "longitude",
            "magnitude",
            "depth",
            "cluster",
        ]
        if c in detay_df.columns
    ]
    goster_detay = detay_df[cols].rename(columns=TR_KOLONLAR)
    st.dataframe(goster_detay, use_container_width=True, hide_index=True)

st.subheader("Son Depremler")
adet = st.selectbox("Gösterilecek kayıt sayısı", [10, 20, 50], index=0)

if t_col and t_col in df.columns:
  dt_sirali = guvenli_tarih_serisi(df[t_col])
  son_df = (
      df.assign(_dt=dt_sirali)
      .sort_values(by="_dt", ascending=False)
      .head(adet)
      .copy()
  )
  son_df["Tarih / Saat"] = (
      son_df["_dt"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("-")
  )
  son_df = son_df.drop(columns=["_dt"])
else:
  son_df = df.tail(adet).iloc[::-1].copy()
  son_df["Tarih / Saat"] = "-"

g_cols = [
    c
    for c in [
        "Tarih / Saat",
        "location",
        "latitude",
        "longitude",
        "magnitude",
        "depth",
    ]
    if c in son_df.columns
]
goster_son = son_df[g_cols].rename(columns=TR_KOLONLAR)
st.dataframe(goster_son, use_container_width=True, hide_index=True)

with st.expander("Toplu Manuel Veri Yapıştır (5 Satır / İsteğe Bağlı)"):
  st.caption("Biçim: tarih, enlem, boylam, büyüklük, derinlik")
  toplu_metin = st.text_area(
      "Deprem Satırları",
      height=130,
      placeholder=(
          "2026-12-10 14:20:00, 38.4200, 27.1400, 3.2, 11.0\n2026-12-10"
          " 15:10:00, 37.8500, 29.1000, 2.8, 8.5"
      ),
  )
  if st.button("Yapıştırılan Satırları Ekle"):
    eklenen, hatali = [], []
    for sira, satir in enumerate(toplu_metin.strip().splitlines(), start=1):
      if not satir.strip():
        continue
      parcalar = [
          p.strip() for p in satir.replace(";", ",").split(",") if p.strip()
      ]
      if len(parcalar) < 4:
        hatali.append(f"Satır {sira}: eksik alan")
        continue
      try:
        dt_val = pd.to_datetime(parcalar[0], errors="raise")
        kayit = {
            "latitude": float(parcalar[1]),
            "longitude": float(parcalar[2]),
            "magnitude": float(parcalar[3]),
            "depth": float(parcalar[4]) if len(parcalar) >= 5 else np.nan,
        }
        kayit[t_col if t_col else "time"] = dt_val
        eklenen.append(kayit)
      except Exception:
        hatali.append(f"Satır {sira}: biçim hatası")
    if eklenen:
      guncel_df = pd.concat([df, pd.DataFrame(eklenen)], ignore_index=True)
      guncel_df.to_csv("islenmis_deprem_verileri.csv", index=False)
      st.cache_data.clear()
      st.success(f"{len(eklenen)} satır eklendi (oturum/yerel CSV).")
    else:
      st.warning("Eklenecek geçerli satır bulunamadı.")
    if hatali:
      st.error("Atlanan satırlar: " + " | ".join(hatali))
