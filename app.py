"""Flood susceptibility of the Narmada near Jabalpur: interactive dashboard."""
import streamlit as st

st.set_page_config(page_title="Narmada flood susceptibility", page_icon=":material/flood:", layout="wide")
PAGES = [("overview", "Overview", "home"), ("interactive_map", "Interactive map", "map"),
         ("model_comparison", "Model comparison", "analytics"), ("drivers", "What drives flooding", "bar_chart"),
         ("exposure", "Exposure", "location_city"), ("method", "Method, data and limitations", "info")]
nav = st.navigation([st.Page(f"views/{f}.py", title=t, icon=f":material/{i}:", default=f == "overview")
                     for f, t, i in PAGES])
st.sidebar.caption("Historical susceptibility analysis of the August 2024 flood. Not a flood forecast or warning.")
nav.run()
