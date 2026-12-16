import folium
import matplotlib as mpl
from folium.plugins import Fullscreen


def build_map(df, out_path, title="Sentinel-1 iceberg detections", zoom=11):
    """df columns: lat, lon, peak, area_m2, strength, neighbors, p, iso, det, excluded."""
    m = folium.Map(location=[float(df.lat.mean()), float(df.lon.mean())], zoom_start=zoom,
                   tiles=None, prefer_canvas=True)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite").add_to(m)
    cmap = mpl.colormaps["plasma"]

    g1 = folium.FeatureGroup(name=f"Detections ({int(df.det.sum())}), colour = strength")
    for r in df[df.det].itertuples():
        crowd = f"in a crowded area ({r.neighbors} neighbours)" if r.neighbors >= 3 else "isolated or sparse"
        popup = (f"<b>Detection</b><br>lat {r.lat:.4f}, lon {r.lon:.4f}<br>contrast: {r.peak:.1f} dB above sea<br>"
                 f"approx. size: {r.area_m2:,.0f} m2<br>strength: {r.strength:.2f} (heuristic)<br>{crowd}")
        folium.CircleMarker([float(r.lat), float(r.lon)], radius=2, weight=0, fill=True,
                            fill_color=mpl.colors.to_hex(cmap(float(r.strength))), fill_opacity=0.85,
                            popup=folium.Popup(popup, max_width=240)).add_to(g1)
    g1.add_to(m)

    g2 = folium.FeatureGroup(name=f"Classifier, isolated targets only ({int(df.iso.sum())}) - EXPERIMENTAL", show=False)
    for r in df[df.iso].itertuples():
        col = "#1f77b4" if r.p >= 0.5 else "#ff7f0e"
        label = "iceberg-like" if r.p >= 0.5 else "ship-like"
        popup = (f"<b>{label}</b><br>P(iceberg) = {r.p:.2f}<br>contrast: {r.peak:.1f} dB<br>"
                 f"lat {r.lat:.4f}, lon {r.lon:.4f}<br><i>Trained on a different region; no ground truth here.</i>")
        folium.CircleMarker([float(r.lat), float(r.lon)], radius=7, color=col, weight=2, fill=False,
                            popup=folium.Popup(popup, max_width=240)).add_to(g2)
    g2.add_to(m)

    g3 = folium.FeatureGroup(name=f"Excluded: large bright regions ({int(df.excluded.sum())})", show=False)
    for r in df[df.excluded].itertuples():
        folium.CircleMarker([float(r.lat), float(r.lon)], radius=2, color="#888888", weight=1,
                            fill=True, fill_opacity=0.5).add_to(g3)
    g3.add_to(m)

    legend = ("<div style=\"position:fixed; bottom:30px; left:30px; z-index:9999; background:white; padding:10px 12px;"
              "border:1px solid #999; border-radius:6px; font-size:12px; line-height:1.5;\">"
              f"<b>{title}</b><br>Filled dots: detections (dark purple = faint, yellow = strong)<br>"
              "Rings (optional layer): classifier, isolated targets only<br><i>Scores are experimental; no ground truth.</i></div>")
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(m)
    Fullscreen().add_to(m)
    m.save(out_path)
    return m
