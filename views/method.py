import pandas as pd
import streamlit as st

import loaders as L

d, m, crop = L.domain(), L.method(), L.table("flood_share_by_land_cover").set_index("name").loc["Cropland"]
st.title("Method, data and limitations")
st.subheader("Method")
w = L.table("shap_vs_ahp_weights")
st.markdown(f"""
1. **Factors.** Seven layers on one grid of about {m['cell_size_m'][0]:.0f} m cells: {', '.join(x if x.isupper() else x.lower() for x in w.label)}.
2. **Flood label.** Flooded land in August 2024 was mapped from a drop in Sentinel-1 radar backscatter (VH) against
   May–June, with permanent water removed. A cell counts as flooded when at least half of it was flooded.
3. **AHP score.** Each factor is scored from 1 to 5 and combined with the weights below.
4. **Machine learning.** Logistic regression, random forest and XGBoost are trained on the raw factor values, using all
   {d['flooded']:,} flooded cells and an equal number of others.
5. **Spatial block cross-validation.** Whole 2 km blocks are held out, so models are tested on land they have not seen.
""")
left, right = st.columns(2)
left.dataframe(w[["label", "ahp_weight"]].set_axis(["Factor", "AHP weight"], axis=1), hide_index=True, width="stretch")
b = [str(x) for x in m["ahp_breaks"]]
right.dataframe(pd.DataFrame({"AHP class": m["class_names"], "Score": [f"below {b[0]}"] + [
    f"{x} to {y}" for x, y in zip(b, b[1:])] + [f"{b[-1]} and above"]}), hide_index=True, width="stretch")

st.subheader("Note on tied AHP scores")
st.markdown(f"AHP with the corrected TWI has a saved AUC of **{L.ahp_auc(L.AHP_FIX):.3f}**. Many cells share the same AHP "
            "score, and rounding noise in the computer arithmetic split some of those ties. With exact ties the AUC is "
            f"**{L.ahp_fix_auc_exact_ties():.3f}**. The conclusions are unchanged.")

st.subheader("Limitations")
st.markdown(f"""
- **Only the radar-covered north is tested.** The analysed domain is {d['km2']:,.1f} km², about
  {d['share_of_study']:.0%} of the study area. Nothing here is validated for the rest.
- **Some flooded cropland may be paddy water.** Cropland holds {crop.flooded_share:.1%} of the flooded cells.
- **Scores are uncalibrated.** Models were trained on equal numbers of flooded and other cells, while only
  {d['flooded_share']:.1%} of the domain was flooded. Use scores to rank places, not as probabilities.
- **One flood.** Results describe the August 2024 dam-release flood and may not carry over to other floods.
- **Labels are from radar, not field survey.** Flooding among buildings is often missed.
- **Coarse inputs.** The AHP land-cover layer has cells of about {m['ahp_land_cover_cell_m'] / 1000:.0f} km (the machine-learning
  models use a much finer one). Rainfall cells are about {m['rainfall_cell_m'] / 1000:.0f} km for both.
- **AHP is tested in a narrow setting.** It rates the whole analysed strip High or Very High, so its AUC only shows how
  well it separates land within that strip.
""")

st.subheader("Data credits")
st.markdown("""
- **Flood extent:** contains modified [Copernicus Sentinel](https://sentinels.copernicus.eu) data (Sentinel-1), 2024
- **NDWI:** contains modified Copernicus Sentinel data (Sentinel-2)
- **Land cover and exposure:** © ESA WorldCover project 2021 / contains modified Copernicus Sentinel data processed by the
  ESA WorldCover consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **River network:** © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL
- **Elevation, slope and wetness index:** SRTM (NASA/USGS)
- **Rainfall:** CHIRPS (Climate Hazards Center, UC Santa Barbara)
- **Permanent water mask:** JRC Global Surface Water (European Commission, Joint Research Centre)
- **Base maps:** © OpenStreetMap contributors
""")
