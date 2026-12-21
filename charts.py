"""Plotly charts. Colour follows the model on every page."""
import numpy as np
import plotly.graph_objects as go

import loaders as L

COLOR = {"Random forest": "#257de0", "XGBoost": "#f47230", "Logistic regression": "#00b894", L.AHP: "#4d4d4d",
         L.AHP_FIX: "#9c9c9c"}
DASH = {L.AHP: "dash", L.AHP_FIX: "dot"}
GRID = "#e6e6e6"


def style(fig, height=380, **kw):
    fig.update_layout(height=height, template="plotly_white", font=dict(color="#191919", size=13),
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22, x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def auc_bars(models, rows):
    """Horizontal bars of mean AUC with one-standard-deviation whiskers."""
    models, rows = models[::-1], rows[::-1]
    mean, sd = [r.auc_mean for r in rows], [r.auc_std for r in rows]
    fig = go.Figure(go.Bar(y=models, x=mean, orientation="h", width=0.5, marker=dict(
        color=[COLOR[m] for m in models], cornerradius=4), error_x=dict(array=sd, color="#666", thickness=1.5),
        customdata=sd, hovertemplate="%{y}: %{x:.3f} ± %{customdata:.3f}<extra></extra>"))
    for m, v, s in zip(models, mean, sd):
        fig.add_annotation(x=v + s, y=m, text=f"{v:.3f}", showarrow=False, xanchor="left", xshift=6)
    fig.add_vline(x=0.5, line=dict(color="#666", dash="dot", width=1), annotation_text="random ranking",
                  annotation_position="top")
    fig.update_xaxes(range=[0, 1.05], title="AUC (mean of spatial test folds, ± 1 SD)")
    return style(fig, 60 + 55 * len(models))


def grouped_bars(categories, series, ytitle, fmt=".3f", height=380, percent=False):
    """series: list of (name, values, colour, errors or None)."""
    fig = go.Figure()
    for name, v, color, err in series:
        fig.add_bar(x=categories, y=v, name=name, marker=dict(color=color, cornerradius=4),
                    error_y=dict(array=err, color="#666", thickness=1.2) if err is not None else None,
                    hovertemplate=f"{name}, %{{x}}: %{{y:{fmt}}}<extra></extra>")
    fig.update_yaxes(title=ytitle, tickformat=".0%" if percent else None, rangemode="tozero")
    return style(fig, height, bargap=0.3, bargroupgap=0.08, barmode="group")


def roc_curves():
    o = L.oof_sample()
    fig, aucs = go.Figure(), {}
    grid = np.linspace(0, 1, 301)
    for m, c in L.OOF_COLUMNS.items():
        fpr, tpr, aucs[m] = L.roc(o.label, o[c])
        fig.add_scatter(x=grid, y=np.interp(grid, fpr, tpr), name=f"{m} ({aucs[m]:.3f})", mode="lines",
                        line=dict(color=COLOR[m], width=2, dash=DASH.get(m)),
                        hovertemplate=m + ": %{y:.2f} at %{x:.2f}<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#bbb", width=1), showlegend=False,
                    hoverinfo="skip")
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.01])
    return style(fig, 460), aucs


def success_curves():
    t = L.table("success_rate_curves_all")
    fig = go.Figure()
    for m in COLOR:
        g = t[t.score == L.whole_domain(m).name]
        g = g.iloc[::5]
        fig.add_scatter(x=g.cum_area_share, y=g.cum_flooded_share, name=m, mode="lines",
                        line=dict(color=COLOR[m], width=2, dash=DASH.get(m)),
                        hovertemplate=m + ": %{y:.0%} of flooded cells in top %{x:.0%} of area<extra></extra>")
    fig.add_vline(x=0.2, line=dict(color="#666", dash="dot", width=1), annotation_text="top 20% of area",
                  annotation_position="top right")
    fig.update_xaxes(title="Share of area, highest scores first", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Share of flooded cells found", tickformat=".0%", range=[0, 1.01])
    return style(fig, 460)
