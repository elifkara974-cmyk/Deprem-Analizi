st.subheader("Deprem Kümeleme Haritası")
katman_sec = st.radio(
    "Harita Katmanı",
    ["Uydu (Esri)", "Sokak / Harita (Carto)"],
    horizontal=True,
)
buyut = st.checkbox("Haritayı Büyüt ve Detayları Göster", value=False)
yukseklik = 720 if buyut else 450

if len(filt_df) > 0:
  db = DBSCAN(eps=10 / 6371.0, min_samples=10, metric="haversine").fit(
      np.radians(filt_df[["latitude", "longitude"]].values)
  )
  filt_df["cluster"] = db.labels_
  filt_df["boyut"] = np.clip(
      (filt_df["magnitude"].fillna(1.0) ** 2) * 18, 25, 400
  )

  palet = [
      [239, 68, 68, 190],
      [59, 130, 246, 190],
      [16, 185, 129, 190],
      [245, 158, 11, 190],
      [168, 85, 247, 190],
      [236, 72, 153, 190],
  ]
  filt_df["renk"] = filt_df["cluster"].apply(
      lambda k: [148, 163, 184, 130] if k == -1 else palet[int(k) % len(palet)]
  )
  filt_df["yaricap"] = np.clip(
      filt_df["magnitude"].fillna(1.0) * 1200, 1500, 14000
  )

  if katman_sec == "Uydu (Esri)":
    layer = pdk.Layer(
        "TileLayer",
        data=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        min_zoom=0,
        max_zoom=19,
        tile_size=256,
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
        line_width_min_pixels=1,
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
            pickable=True,
        )
    ]
    map_style = "light"

  view = pdk.ViewState(
      latitude=float(filt_df["latitude"].mean()),
      longitude=float(filt_df["longitude"].mean()),
      zoom=7,
      pitch=35,
  )

  tooltip = {
      "html": (
          "<b>Küme:</b> {cluster}<br/>"
          "<b>Büyüklük:</b> {magnitude}<br/>"
          "<b>Derinlik:</b> {depth} km"
      ),
      "style": {"backgroundColor": "#111827", "color": "white"},
  }

  deck = pdk.Deck(
      layers=layers,
      initial_view_state=view,
      map_style=map_style,
      tooltip=tooltip,
  )
  st.pydeck_chart(deck, height=yukseklik, width="stretch")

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
