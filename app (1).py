import streamlit as st
import pandas as pd
import numpy as np
import requests
import pydeck as pdk
from sklearn.cluster import DBSCAN

st.set_page_config(page_title="Ege Bölgesi Deprem Analizi", layout="wide")
st.title("Ege Bölgesi Deprem Analizi")
st.caption("Veri Kaynağı: AFAD Açık Deprem Verisi & Yerel CSV")

df = pd.read_csv("islenmis_deprem_verileri.csv")
monthly_counts = pd.read_csv("aylik_deprem_sayilari.csv")

tarih_adaylari = [
    "time", "date", "tarih", "event_time", "timestamp", 
    "Date", "Tarih", "Oluş Tarihi", "olus_tarihi"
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
        "minlat": 35.5, "maxlat": 41.0,
        "minlon": 25.0, "maxlon": 31.0,
        "format": "json"
    }
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    d = pd.DataFrame(r.json())
    if d.empty:
        return d
    d = d.rename(columns={
        "date": "time", "lat": "latitude", 
        "lon": "longitude", "mag": "magnitude"
    })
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
            dup_cols = [c for c in [t_col, "time", "latitude", "longitude", "magnitude"] if c and c in birlesik.columns]
            if dup_cols:
                birlesik = birlesik.drop_duplicates(subset=dup_cols, keep="last")
            df = birlesik
    except Exception as e:
        st.sidebar.warning("Veri çekilemedi: " + str(e))

mag_series = df["magnitude"].dropna() if "magnitude" in df.columns else pd.Series(dtype=float)
if not mag_series.empty:
    min_val = float(mag_series.min())
    max_val = float(mag_series.max())
    min_mag = st.sidebar.slider("Minimum Büyüklük", min_val, max_val, min_val)
    filt_df = df[df["magnitude"] >= min_mag].dropna(subset=["latitude", "longitude"]).copy()
else:
    filt_df = df.dropna(subset=["latitude", "longitude"]).copy()

st.subheader("Aylık Deprem Sayıları")
ay_df = monthly_counts.copy()
ay_col = ay_df.columns[0]
say_col = ay_df.columns[1] if len(ay_df.columns) > 1 else ay_df.columns[0]
ay_df[ay_col] = ay_df[ay_col].astype(str)
ay_df[say_col] = pd.to_numeric(ay_df[say_col], errors="coerce")
ay_df = ay_df.dropna(subset=[say_col]).reset_index(drop=True)

m1, m2, m3 = st.columns(3)
m1.metric("Toplam Kayıt", str(int(ay_df[say_col].sum())))
if not ay_df.empty:
    zirve = ay_df.loc[ay_df[say_col].idxmax()]
    son = ay_df.iloc[-1]
    m2.metric("En Yoğun Ay", str(zirve[ay_col]) + " (" + str(int(zirve[say_col])) + ")")
    m3.metric("Son Dönem", str(son[ay_col]) + " (" + str(int(son[say_col])) + ")")

import altair as alt
adim = max(1, len(ay_df) // 12)
etiketler = ay_df.loc[::adim, ay_col].tolist()
grafik = alt.Chart(ay_df).mark_line(color="#4EA8DE", strokeWidth=2.5).encode(
    x=alt.X(ay_col + ":N", sort=ay_df[ay_col].tolist(), title="Dönem", axis=alt.Axis(values=etiketler, labelAngle=-35, labelOverlap=False)),
    y=alt.Y(say_col + ":Q", title="Deprem Sayısı", scale=alt.Scale(zero=True)),
    tooltip=[alt.Tooltip(ay_col + ":N", title="Dönem"), alt.Tooltip(say_col + ":Q", title="Deprem Sayısı")]
).properties(height=350).interactive()
st.altair_chart(grafik, width="stretch")

st.subheader("Deprem Kümeleme Haritası")
katman_sec = st.radio("Harita Katmanı", ["Uydu (Esri)", "Sokak / Harita (Carto)"], horizontal=True)
buyut = st.checkbox("Haritayı Büyüt ve Detayları Göster", value=False)
yukseklik = 720 if buyut else 450

if len(filt_df) > 0:
    db = DBSCAN(eps=10/6371.0, min_samples=10, metric='haversine').fit(np.radians(filt_df[['latitude', 'longitude']].values))
    filt_df['cluster'] = db.labels_
    filt_df['boyut'] = np.clip((filt_df['magnitude'].fillna(1.0) ** 2) * 18, 25, 400)

    palet = [
        [239, 68, 68, 190], [59, 130, 246, 190], [16, 185, 129, 190],
        [245, 158, 11, 190], [168, 85, 247, 190], [236, 72, 153, 190]
    ]
    filt_df['renk'] = filt_df['cluster'].apply(lambda k: [148, 163, 184, 130] if k == -1 else palet[int(k) % len(palet)])
    filt_df['yaricap'] = np.clip(filt_df['magnitude'].fillna(1.0) * 1200, 1500, 14000)

    if katman_sec == "Uydu (Esri)":
        layer = pdk.Layer(
            "TileLayer",
            data="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            min_zoom=0, max_zoom=19, tile_size=256
        )
        scatter = pdk.Layer(
            "ScatterplotLayer",
            data=filt_df,
            get_position=["longitude", "latitude"],
            get_radius="yaricap",
            get_fill_color="renk",
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 180],
            line_width_min_pixels=1
        )
        layers = [layer, scatter]
        map_style = None
    else:
        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                data=filt_df,
                get_position=["longitude", "latitude"],
                get_radius="yaricap",
                get_fill_color="renk",
                pickable=True
            )
        ]
        map_style = "light"

    view = pdk.ViewState(
        latitude=float(filt_df['latitude'].mean()),
        longitude=float(filt_df['longitude'].mean()),
        zoom=7, pitch=35
    )

    tooltip = {
        "html": "<b>Küme:</b> {cluster}<br/><b>Büyüklük:</b> {magnitude}<br/><b>Derinlik:</b> {depth} km",
        "style": {"backgroundColor": "#111827", "color": "white"}
    }

    deck = pdk.Deck(layers=layers, initial_view_state=view, map_style=map_style, tooltip=tooltip)
    st.pydeck_chart(deck, height=yukseklik, width="stretch")

    if buyut:
        cols = [c for c in [t_col, "location", "latitude", "longitude", "magnitude", "depth", "cluster"] if c and c in filt_df.columns]
        st.dataframe(filt_df[cols], width="stretch")

st.subheader("Son Depremler")
adet = st.selectbox("Gösterilecek son deprem sayısı", [10, 20, 50], index=0)
son_df = df.sort_values(by=t_col, ascending=False).head(adet) if t_col else df.tail(adet).iloc[::-1]
g_cols = [c for c in [t_col, "location", "latitude", "longitude", "magnitude", "depth"] if c and c in son_df.columns]
st.dataframe(son_df[g_cols if g_cols else son_df.columns], width="stretch")

with st.expander("Toplu Manuel Veri Yapıştır (5 Satır / İsteğe Bağlı)"):
    st.caption("Her satıra: tarih, enlem, boylam, büyüklük, derinlik")
    toplu_metin = st.text_area("Deprem Satırları", height=140, placeholder="2026-12-10, 38.4200, 27.1400, 3.2, 11.0\n2026-12-10, 37.8500, 29.1000, 2.8, 8.5\n2026-12-10, 39.1200, 26.8500, 4.1, 14.2\n2026-12-10, 38.1000, 28.4000, 2.5, 9.0\n2026-12-10, 37.2000, 28.3500, 3.0, 10.4")
    if st.button("Yapıştırılan Satırları Ekle"):
        eklenen = []
        hatali = []
        sira = 0
        for satir in toplu_metin.strip().splitlines():
            if not satir.strip():
                continue
            sira += 1
            parcalar = [p.strip() for p in satir.replace(";", ",").split(",") if p.strip()]
            if len(parcalar) < 4:
                hatali.append("Satır " + str(sira) + ": eksik alan")
                continue
            try:
                dt_val = pd.to_datetime(parcalar[0], errors='raise')
                lat_val = float(parcalar[1])
                lon_val = float(parcalar[2])
                mag_val = float(parcalar[3])
                depth_val = float(parcalar[4]) if len(parcalar) >= 5 else np.nan
                kayit = {"latitude": lat_val, "longitude": lon_val, "magnitude": mag_val, "depth": depth_val}
                kayit[t_col if t_col else "tarih"] = dt_val if t_col else parcalar[0]
                eklenen.append(kayit)
            except Exception:
                hatali.append("Satır " + str(sira) + ": biçim hatası")
        
        if eklenen:
            guncel_df = pd.concat([df, pd.DataFrame(eklenen)], ignore_index=True)
            guncel_df.to_csv("islenmis_deprem_verileri.csv", index=False)
            st.cache_data.clear()
            st.success(str(len(eklenen)) + " satır eklendi.")
        else:
            st.warning("Eklenecek geçerli satır bulunamadı.")
            
        if hatali:
            st.error("Atlanan satırlar: " + " | ".join(hatali))
