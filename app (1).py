import streamlit as st
import pandas as pd
import numpy as np
import requests
import altair as alt
from sklearn.cluster import DBSCAN

st.set_page_config(page_title="Ege Bölgesi Deprem Analizi", layout="wide")
st.title("Ege Bölgesi Deprem Analizi")
st.caption("Veri Kaynagi: AFAD Acik Deprem Verisi & Yerel CSV")

df = pd.read_csv("islenmis_deprem_verileri.csv")
monthly_counts = pd.read_csv("aylik_deprem_sayilari.csv")

t_col = None
for c in ["time", "date", "tarih", "event_time"]:
    if c in df.columns:
        t_col = c
        break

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


st.sidebar.header("Filtreler ve Veri")
if st.sidebar.button("Verileri Guncelle"):
    st.cache_data.clear()

if st.sidebar.checkbox("AFAD'dan otomatik veri cek", value=True):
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
        st.sidebar.warning("Veri cekilemedi: " + str(e))

mag_series = (
    df["magnitude"].dropna()
    if "magnitude" in df.columns
    else pd.Series(dtype=float)
)
if not mag_series.empty:
    min_val = float(mag_series.min())
    max_val = float(mag_series.max())
    min_mag = st.sidebar.slider("Minimum Buyukluk", min_val, max_val, min_val)
    filt_df = (
        df[df["magnitude"] >= min_mag]
        .dropna(subset=["latitude", "longitude"])
        .copy()
    )
else:
    filt_df = df.dropna(subset=["latitude", "longitude"]).copy()

st.subheader("Aylik Deprem Sayilari")

ay_df = monthly_counts.copy()
ay_col = ay_df.columns[0]
say_col = ay_df.columns[1] if len(ay_df.columns) > 1 else ay_df.columns[0]
ay_df[ay_col] = ay_df[ay_col].astype(str)
ay_df[say_col] = pd.to_numeric(ay_df[say_col], errors="coerce")
ay_df = ay_df.dropna(subset=[say_col]).reset_index(drop=True)

m1, m2, m3 = st.columns(3)
m1.metric("Toplam Kayit", str(int(ay_df[say_col].sum())))
if not ay_df.empty:
    zirve = ay_df.loc[ay_df[say_col].idxmax()]
    son = ay_df.iloc[-1]
    m2.metric("En Yogun Ay", str(zirve[ay_col]) + " (" + str(int(zirve[say_col])) + ")")
    m3.metric("Son Donem", str(son[ay_col]) + " (" + str(int(son[say_col])) + ")")

adim = max(1, len(ay_df) // 12)
etiketler = ay_df.loc[::adim, ay_col].tolist()

grafik = (
    alt.Chart(ay_df)
    .mark_line(color="#4EA8DE", strokeWidth=2.5)
    .encode(
        x=alt.X(
            ay_col + ":N",
            sort=ay_df[ay_col].tolist(),
            title="Donem",
            axis=alt.Axis(values=etiketler, labelAngle=-35, labelOverlap=False),
        ),
        y=alt.Y(say_col + ":Q", title="Deprem Sayisi", scale=alt.Scale(zero=True)),
        tooltip=[
            alt.Tooltip(ay_col + ":N", title="Donem"),
            alt.Tooltip(say_col + ":Q", title="Deprem Sayisi"),
        ],
    )
    .properties(height=350)
    .interactive()
)
st.altair_chart(grafik, width="stretch")

st.subheader("Deprem Kumeleme Haritasi")
buyut = st.checkbox("Haritayi Buyut ve Detaylari Goster", value=False)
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
adet = st.selectbox("Gosterilecek son deprem sayisi", [10, 20, 50], index=0)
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
st.dataframe(son_df[g_cols if g_cols else son_df.columns], width="stretch")

with st.expander("Toplu Manuel Veri Yapistir (5 Satir / Istege Bagli)"):
    st.caption("Her satira: tarih, enlem, boylam, buyukluk, derinlik")
    toplu_metin = st.text_area(
        "Deprem Satirlari",
        height=140,
        placeholder=(
            "2026-12-10, 38.4200, 27.1400, 3.2, 11.0\n"
            "2026-12-10, 37.8500, 29.1000, 2.8, 8.5\n"
            "2026-12-10, 39.1200, 26.8500, 4.1, 14.2\n"
            "2026-12-10, 38.1000, 28.4000, 2.5, 9.0\n"
            "2026-12-10, 37.2000, 28.3500, 3.0, 10.4"
        ),
    )
    if st.button("Yapistirilan Satirlari Ekle"):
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
                hatali.append("Satir " + str(sira) + ": eksik alan")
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
                hatali.append("Satir " + str(sira) + ": bicim hatasi")

        if eklenen:
            guncel_df = pd.concat([df, pd.DataFrame(eklenen)], ignore_index=True)
            guncel_df.to_csv("islenmis_deprem_verileri.csv", index=False)
            st.cache_data.clear()
            st.success(str(len(eklenen)) + " satir eklendi.")
        else:
            st.warning("Eklenecek gecerli satir bulunamadi.")

        if hatali:
            st.error("Atlanan satirlar: " + " | ".join(hatali))

     
    
  
 
