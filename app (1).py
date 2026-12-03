import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

st.set_page_config(page_title="Ege Bölgesi Deprem Analizi", layout="wide")
st.title("Ege Bölgesi Deprem Analizi")

# Verileri yükle
df = pd.read_csv("islenmis_deprem_verileri.csv")
monthly_counts = pd.read_csv("aylik_deprem_sayilari.csv")

# Yan panel filtresi
min_mag = st.sidebar.slider("Minimum Büyüklük", float(df['magnitude'].min()), float(df['magnitude'].max()), float(df['magnitude'].min()))
filt_df = df[df['magnitude'] >= min_mag].copy()

# Grafik
st.subheader("Aylık Deprem Sayıları")
st.line_chart(monthly_counts.set_index(monthly_counts.columns[0]))

# Harita ve Kümeleme
st.subheader("Deprem Kümeleme Haritası")
coords = filt_df[['latitude', 'longitude']].values
db = DBSCAN(eps=10/6371.0, min_samples=10, metric='haversine').fit(np.radians(coords))
filt_df['cluster'] = db.labels_

st.map(filt_df)
