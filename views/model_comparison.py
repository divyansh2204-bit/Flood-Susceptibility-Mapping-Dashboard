import pandas as pd
import streamlit as st

import charts
import loaders as L

st.title("Model comparison")
models = [*L.MODELS, L.AHP, L.AHP_FIX]
o = L.oof_sample()
st.markdown("Neighbouring cells look alike, so a fair test keeps whole blocks of land out of training. Here the area is "
            f"cut into 2 km blocks shared among {o.fold.nunique()} folds. AHP is not trained; it is scored on the same "
            "test cells.")

st.subheader("Spatial cross-validation")
rows = [L.cv(m) for m in models]
for col, m, r in zip(st.columns(len(models)), models, rows):
    col.metric(m, f"{r.auc_mean:.3f}", help=f"± {r.auc_std:.3f}")
t = pd.DataFrame({"Method": models, **{n: [f"{r[f'{k}_mean']:.3f} ± {r[f'{k}_std']:.3f}" for r in rows]
                                       for n, k in (("AUC", "auc"), ("Accuracy", "accuracy"), ("Precision", "precision"),
                                                    ("Recall", "recall"), ("F1", "f1"))}})
st.dataframe(t, hide_index=True, width="stretch")
st.caption(f"Mean ± standard deviation over folds, on {len(o):,} sampled cells, half of them flooded. Accuracy, "
           "precision, recall and F1 depend on that balance, so AUC is the main measure. For AHP, “flooded” means "
           "class High or above, which is nearly every cell; that is why its recall is close to 1.")

left, right = st.columns(2)
with left:
    st.subheader("ROC curves")
    fig, aucs = charts.roc_curves()
    st.plotly_chart(fig, width="stretch", key="roc")
    st.caption("**Pooled** out-of-fold scores: all folds are ranked together, so these AUCs (in brackets) differ "
               "slightly from the fold means in the table above.")
with right:
    st.subheader("Success-rate curves")
    st.plotly_chart(charts.success_curves(), width="stretch", key="success")
    st.caption("Over all analysed cells, using out-of-fold scores. A steeper start means flooded land is found in a "
               "smaller area.")

st.subheader("Flooded cells found in the top 20% of the area")
top = [L.whole_domain(m) for m in models]
for col, m, r in zip(st.columns(len(models)), models, top):
    col.metric(m, f"{r.flooded_share_in_top20pct_area:.1%}")
st.caption("AUC over all analysed cells: " + ", ".join(f"{m} {r.auc_roc_all_domain_cells:.3f}"
                                                        for m, r in zip(models, top)) + ".")

st.subheader("Why random cross-validation misleads")
schemes = [("spatial_2km", "Spatial, 2 km blocks", "#0f4a96"), ("spatial_5km", "Spatial, 5 km blocks", "#519ced"),
           ("random", "Random", "#b8b8b8")]
st.plotly_chart(charts.grouped_bars(L.MODELS, [
    (n, [L.cv(m, s).auc_mean for m in L.MODELS], c, [L.cv(m, s).auc_std for m in L.MODELS]) for s, n, c in schemes],
    "AUC"), width="stretch", key="cv")
r = L.table("cv_random_vs_spatial_auc")
r = r[(r.experiment == "a_7factors") & (r.model == "Random forest")].iloc[0]
st.markdown(f"With random splits the random forest scores **{r.random:.3f}**, against **{r.spatial_2km:.3f}** with "
            f"2 km blocks: **{r.random_minus_spatial2km:.3f}** too high. Random splits place near-copies of the training "
            "cells in the test set, so they reward memorising locations. The spatial figures are the ones to trust.")
