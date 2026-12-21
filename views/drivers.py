import pandas as pd
import streamlit as st

import charts
import loaders as L

st.title("What drives flooding in the models?")
s = L.table("shap_vs_ahp_weights")
top = s.sort_values("shap_share_Random forest", ascending=False).iloc[0]
st.subheader("Learned importance and AHP weights")
st.markdown(f"SHAP measures how much each factor moves the random forest's score. **{top.label}** matters most to the "
            f"model (share {top['shap_share_Random forest']:.3f}), but AHP gives it a weight of only "
            f"{top.ahp_weight:.2f}.")
st.plotly_chart(charts.grouped_bars(s.label, [
    ("AHP weight", s.ahp_weight, "#4d4d4d", None),
    ("SHAP share, random forest", s["shap_share_Random forest"], charts.COLOR["Random forest"], None),
    ("SHAP share, XGBoost", s.shap_share_XGBoost, charts.COLOR["XGBoost"], None)], "Share of total"),
    width="stretch", key="shap")
with st.expander("Show as a table"):
    st.dataframe(s[["label", "ahp_weight", "shap_share_Random forest", "shap_share_XGBoost", "perm_share"]].round(3)
                 .set_axis(["Factor", "AHP weight", "SHAP, random forest", "SHAP, XGBoost",
                            "Permutation importance, random forest"], axis=1), hide_index=True, width="stretch")
st.caption("SHAP shares come from the final model (in-sample): it is fitted to all sampled cells, because the aim is to "
           "explain the model, not to test it. Importance describes the model, not physical cause.")

st.subheader("The cropland caveat")
lc = L.table("flood_share_by_land_cover")
crop = lc.set_index("name").loc["Cropland"]
st.markdown(f"Cropland is **{crop.domain_share:.1%}** of the area but **{crop.flooded_share:.1%}** of the flooded cells. "
            "The flood image is from August, the rice season, and the comparison image is from May–June. Standing water "
            "in paddy fields may therefore be labelled as flood. This is a possibility, not a proven cause.")
st.plotly_chart(charts.grouped_bars(lc.name, [
    ("Share of analysed area", lc.domain_share, "#b8b8b8", None),
    ("Share of flooded cells", lc.flooded_share, "#257de0", None)], "Share", ".1%", percent=True),
    width="stretch", key="landcover")

st.markdown("**What happens when cropland is taken out?**")
exps = [("All cells", "a_7factors"), ("Cropland removed", "d_no_cropland"),
        ("Tested on non-cropland only", "e_eval_non_cropland"), ("Tested on cropland only", "e2_eval_cropland_only")]
models = [*L.MODELS, L.AHP]
st.plotly_chart(charts.grouped_bars([n for n, _ in exps], [
    (m, [L.cv(m, experiment=e).auc_mean for _, e in exps], charts.COLOR[m],
     [L.cv(m, experiment=e).auc_std for _, e in exps]) for m in models], "AUC (2 km spatial test folds)"),
    width="stretch", key="cropland")
with st.expander("Show as a table"):
    st.dataframe(pd.DataFrame({"Test": [n for n, _ in exps], **{
        m: [f"{L.cv(m, experiment=e).auc_mean:.3f} ± {L.cv(m, experiment=e).auc_std:.3f}" for _, e in exps]
        for m in models}}), hide_index=True, width="stretch")
nc = L.table("shap_no_cropland").sort_values("shap_share_d_no_cropland", ascending=False)
st.markdown(f"Without cropland, AHP does have skill (AUC {L.cv(L.AHP, experiment='d_no_cropland').auc_mean:.3f}). On "
            f"cropland alone it ranks cells the wrong way round ({L.cv(L.AHP, experiment='e2_eval_cropland_only').auc_mean:.3f}). "
            f"The random forest's main factors without cropland are {nc.label.iloc[0].lower()} "
            f"({nc.shap_share_d_no_cropland.iloc[0]:.3f}) and {nc.label.iloc[1].lower()} "
            f"({nc.shap_share_d_no_cropland.iloc[1]:.3f}), the two that AHP weights most.")

st.caption("The factor shares without cropland also come from a model fitted to all its sampled cells (in-sample).")

st.subheader("Topographic wetness index: original and corrected")
t = L.table("twi_old_vs_correct").set_index("scope").loc["domain"]
st.markdown("The wetness index should show where water collects, which needs the upstream area draining into each cell. "
            "The original AHP layer left this out. The corrected index includes it, and is the one the machine-learning "
            "models use.")
a, b, c = st.columns(3)
a.metric("AHP AUC, original TWI", f"{L.ahp_auc(L.AHP):.3f}")
b.metric("AHP AUC, corrected TWI", f"{L.ahp_auc(L.AHP_FIX):.3f}")
c.metric("Rank correlation, original vs corrected", f"{t.spearman_rho:.3f}", help="Spearman, analysed domain")
st.caption("AUC over all analysed cells. The negative correlation means the two versions rank land in broadly opposite "
           "order. The correction helps AHP a little.")
