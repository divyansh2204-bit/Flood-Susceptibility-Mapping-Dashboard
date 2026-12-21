import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import loaders as L
import mapview

d = L.domain()
st.title("Interactive map")
st.markdown("Open the **layers button** (top right of the map) to switch layers and base maps. The panel at the "
            "bottom left holds the opacity slider and the legends. **Click the coloured strip** to see a cell's values.")


def cell_card(c):
    names = L.method()["esa_names"]
    st.subheader("Selected cell")
    st.caption(f"Centre {c.lat:.5f}° N, {c.lon:.5f}° E")
    a, b, e, f = st.columns(4)
    a.metric("August 2024 label", "Flooded" if c.label == 1 else "Not flooded")
    b.metric("Random forest score", f"{c.rf_oof:.3f}", help="Out-of-fold, relative and uncalibrated")
    e.metric("AHP score (original TWI)", f"{c.ahp_original:.2f}")
    f.metric("AHP score (corrected TWI)", f"{c.ahp_corrected:.2f}")
    rows = [("Land cover", names[str(int(c.lulc))])] + [(t, f"{c[k]:g}") for k, t in L.FACTORS.items()]
    st.dataframe(pd.DataFrame(rows, columns=["Factor", "Value"]), hide_index=True, width="stretch")


@st.fragment
def map_and_card():
    out = st_folium(mapview.build_map(), key="map", height=620, use_container_width=True,
                    returned_objects=["last_clicked"])
    st.caption(f"Raster layers show the analysed domain: the radar-covered strip of {d['km2']:,.1f} km², about "
               f"{d['share_of_study']:.0%} of the {d['study_km2']:,.1f} km² study area (dashed outline). Blank areas "
               "were not analysed, and that does not mean they are safe. The 10 m flood extent is not limited to "
               "analysed cells. Circles around the ghats are "
               + " and ".join(f"{k} km" for k in sorted(L.table("ghat_buffers").buffer_km.unique())) + " buffers.")
    click = (out or {}).get("last_clicked")
    if not click:
        st.info("Click inside the coloured strip to see one cell's values.")
        return
    cell = L.nearest_cell(click["lat"], click["lng"])
    if cell is None:
        st.warning("That point is outside the analysed cells: it is permanent water, has missing inputs, or was not "
                   "covered by the flood map.")
    else:
        cell_card(cell)


map_and_card()
