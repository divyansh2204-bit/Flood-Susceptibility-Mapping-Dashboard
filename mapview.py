"""Folium map: base maps, layer toggles, one opacity slider and a legend that follows the visible layers."""
from html import escape

import folium
from branca.element import MacroElement
from folium.template import Template

import loaders as L

DEFAULT = "rf_oof"
ORDER = ["flood_sar_10m", "flood_label", "rf_oof", "ahp_original", "ahp_corrected", "ahp_classes", "ahp_quintiles",
         "ml_quintiles", "elevation", "slope", "twi", "dist_river", "ndwi", "rainfall", "lulc"]
GHAT_COLOR = "#191919"


def legend_html(m):
    head = f"<b>{escape(m['title'])}</b>"
    if m["kind"] == "continuous":
        body = (f"<div style='height:10px;margin:4px 0 2px;border-radius:2px;"
                f"background:linear-gradient(to right,{','.join(m['palette'])})'></div>"
                f"<div style='display:flex;justify-content:space-between'><span>{m['min']:g}</span>"
                f"<span>{escape(m['units'])}</span><span>{m['max']:g}</span></div>")
    else:
        body = "".join(f"<div><span style='display:inline-block;width:11px;height:11px;margin-right:6px;"
                       f"border:1px solid #999;background:{c['color']}'></span>{escape(c['label'])}</div>"
                       for c in m["classes"])
    note = f"<div style='color:#666;margin-top:2px'>{escape(m['note'])}</div>" if m["note"] else ""
    return f"<div style='margin-bottom:8px'>{head}{body}{note}</div>"


class LayerPanel(MacroElement):
    """Opacity slider and legends, run in the browser so that using them never reloads the map."""

    _template = Template("""
        {% macro script(this, kwargs) %}
        (function () {
            var map = {{ this._parent.get_name() }};
            var items = [{% for o, h in this.items %}[{{ o.get_name() }}, {{ h|tojson }}],{% endfor %}];
            var css = document.createElement("style");
            css.textContent = ".light-tiles { filter: grayscale(1) contrast(.75) brightness(1.18); }";
            document.head.appendChild(css);
            var panel = L.control({position: "bottomleft"});
            panel.onAdd = function () {
                var div = L.DomUtil.create("div", "layer-panel");
                div.style.cssText = "background:#fff;color:#191919;padding:8px 10px;border-radius:6px;width:250px;"
                    + "max-height:300px;overflow:auto;font:12px/1.4 sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.35)";
                div.innerHTML = "<label>Layer opacity <input type='range' min='0' max='100' "
                    + "value='{{ this.opacity }}' style='width:100%'></label><div class='legends'></div>";
                L.DomEvent.disableClickPropagation(div);
                L.DomEvent.disableScrollPropagation(div);
                var slider = div.querySelector("input"), legends = div.querySelector(".legends");
                function apply() {
                    items.forEach(function (i) { i[0].setOpacity(slider.value / 100); });
                }
                function refresh() {
                    var on = items.filter(function (i) { return map.hasLayer(i[0]); });
                    legends.innerHTML = on.map(function (i) { return i[1]; }).join("")
                        || "No layer selected. Use the layers button at the top right.";
                    apply();
                }
                slider.addEventListener("input", apply);
                map.on("overlayadd overlayremove", refresh);
                refresh();
                return div;
            };
            panel.addTo(map);
        })();
        {% endmacro %}
    """)

    def __init__(self, items, opacity):
        super().__init__()
        self._name = "LayerPanel"
        self.items, self.opacity = items, opacity


def build_map(opacity=80):
    metas = L.layers()
    (south, west), (north, east) = metas[DEFAULT]["bounds"]
    m = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=12, tiles=None, control_scale=True)
    # CARTO's Positron tiles now need an API key, so the light map is OpenStreetMap shown in pale grey
    folium.TileLayer("OpenStreetMap", name="Light map (OpenStreetMap in grey)", class_name="light-tiles").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)

    items = []
    for key in ORDER:
        meta = metas[key]
        o = folium.raster_layers.ImageOverlay(str(L.ASSETS / "layers" / f"{key}.png"), bounds=meta["bounds"],
                                              name=meta["title"], opacity=opacity / 100, show=key == DEFAULT,
                                              zIndex=2 if meta["group"] == "Observed flood" else 1)
        o.add_to(m)
        items.append((o, legend_html(meta)))

    folium.GeoJson(L.vector("study_area"), name="Study-area outline", interactive=False,
                   style_function=lambda f: dict(color="#191919", weight=1.5, dashArray="6 4", fill=False)).add_to(m)
    folium.GeoJson(L.vector("narmada"), name="Narmada (OpenStreetMap)", interactive=False,
                   style_function=lambda f: dict(color="#0e3d7e", weight=2)).add_to(m)
    ghats = folium.FeatureGroup("Ghats with buffer circles").add_to(m)
    radii = sorted(L.table("ghat_buffers").buffer_km.unique())
    for f in L.vector("ghats")["features"]:
        lon, lat = f["geometry"]["coordinates"]
        name = f["properties"]["name"]
        for r in radii:
            folium.Circle([lat, lon], radius=float(r) * 1000, color=GHAT_COLOR, weight=1.2, fill=False,
                          interactive=False).add_to(ghats)
        folium.CircleMarker([lat, lon], radius=6, color="#ffffff", weight=2, fill=True, fill_color=GHAT_COLOR,
                            fill_opacity=1, tooltip=name).add_to(ghats)
    folium.LayerControl(collapsed=True).add_to(m)
    LayerPanel(items, opacity).add_to(m)
    m.fit_bounds([[south, west], [north, east]], padding_bottom_right=(0, 280))  # room for the legend
    return m
