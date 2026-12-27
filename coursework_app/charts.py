import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _ua_number(value, digits=2):
    text = f"{value:,.{digits}f}".replace(",", "\0").replace(".", ",").replace("\0", " ")
    return text.rstrip("0").rstrip(",") if digits > 0 else text


#  Аналітична модель 

def chart_analytical_metrics(analytics_variants):
    """Порівняння Wq при різній кількості серверів."""
    cs   = [v["c"]  for v in analytics_variants]
    wqs  = [v["wq"] if v.get("stable") else 0 for v in analytics_variants]
    rhos = [v["rho"] for v in analytics_variants]
    texts = [f"{_ua_number(w, 3)} хв" if v.get("stable") else "нестаб."
             for w, v in zip(wqs, analytics_variants)]

    colors = []
    for r in rhos:
        if r >= 0.9:   colors.append("#E74C3C")
        elif r >= 0.7: colors.append("#F39C12")
        else:          colors.append("#27AE60")

    fig = go.Figure(go.Bar(
        x=[f"{c} серв.<br>(ρ={r:.2f})".replace(f"={r:.2f}", f"={r:.2f}".replace(".", ","))
           for c, r in zip(cs, rhos)],
        y=wqs,
        marker_color=colors,
        text=texts,
        textposition="outside",
        showlegend=False,
        hovertemplate="Серверів: %{x}<br>Середнє очікування Wq: %{y:.3f} хв<extra></extra>",
    ))

    for color, label in [
        ("#27AE60", "Стабільна (ρ < 0,7)"),
        ("#F39C12", "Завантажена (0,7 ≤ ρ < 0,9)"),
        ("#E74C3C", "Критична (ρ ≥ 0,9)"),
    ]:
        fig.add_trace(go.Bar(
            x=[None], y=[None],
            marker_color=color,
            name=label,
            showlegend=True,
        ))

    fig.update_layout(
        separators=", ",
        xaxis_title="Кількість серверів c (і коефіцієнт завантаження ρ)",
        yaxis_title="Середній час очікування Wq (хв)",
        template="plotly_white",
        height=360,
        margin=dict(b=20),
        legend=dict(
            x=0.6, y=0.95,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#ccc", borderwidth=1,
            title="Стан системи:",
        ),
    )
    return fig


#  Монте-Карло 

def chart_wait_distribution(sim, analytics):
    """Гістограма часу очікування + CDF."""
    wt  = sim["wait_times"]
    sla = sim["sla"]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Histogram(
        x=wt, nbinsx=50,
        name="Кількість клієнтів (ліва вісь)",
        marker_color="rgba(41,128,185,0.5)",
        hovertemplate="Час очікування: %{x:.3f} хв<br>Кількість клієнтів: %{y}<extra></extra>",
    ), secondary_y=False)

    sorted_wt = np.sort(wt)
    cdf = np.arange(1, len(sorted_wt) + 1) / len(sorted_wt) * 100
    fig.add_trace(go.Scatter(
        x=sorted_wt, y=cdf,
        name="CDF — % клієнтів що чекали менше (права вісь)",
        line=dict(color="#E74C3C", width=2),
        hovertemplate="Час: %{x:.3f} хв<br>%{y:.1f}% клієнтів чекали менше<extra></extra>",
    ), secondary_y=True)

    fig.add_vline(x=sla, line_dash="solid", line_color="#E74C3C", line_width=2,
                  annotation_text=f"SLA-ліміт: {_ua_number(sla)} хв",
                  annotation_position="top right", annotation_font_size=11)
    fig.add_vline(x=sim["p50"], line_dash="dot", line_color="#27AE60", line_width=2,
                  annotation_text=f"Медіана: {_ua_number(sim['p50'])} хв",
                  annotation_position="top right", annotation_font_size=11,
                  annotation_yshift=50)
    fig.add_vline(x=sim["p90"], line_dash="dot", line_color="#F39C12", line_width=2,
                  annotation_text=f"90% заявок: {_ua_number(sim['p90'])} хв",
                  annotation_position="top right", annotation_font_size=11,
                  annotation_yshift=18)
    if analytics["stable"] and analytics["wq"] < sla * 1.5:
        fig.add_vline(x=analytics["wq"], line_dash="dashdot",
                      line_color="#8E44AD", line_width=2,
                      annotation_text=f"Формула: {_ua_number(analytics['wq'])} хв",
                      annotation_position="top right", annotation_font_size=11,
                      annotation_yshift=34)

    fig.update_xaxes(title_text="Час очікування в черзі (хв)")
    fig.update_yaxes(title_text="Кількість клієнтів", secondary_y=False)
    fig.update_yaxes(
        title_text="% клієнтів що чекали менше (CDF)",
        secondary_y=True, range=[0, 105], tickmode="array",
        tickvals=[0, 20, 40, 60, 80, 100], showgrid=False,
    )
    fig.update_layout(
        separators=", ",
        template="plotly_white",
        height=420,
        margin=dict(t=80, b=20),
        legend=dict(
            x=0.5, y=0.99,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#ccc", borderwidth=1,
        ),
    )
    return fig


def chart_convergence_simulation(sim):
    """Збіжність середнього Wq по кількості симуляцій."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sim["conv_steps"], y=sim["conv_means"],
        mode="lines",
        name="Середнє Wq з симуляції",
        line=dict(color="#2980B9", width=2),
        hovertemplate="N=%{x:,}<br>Середнє Wq=%{y:.4f} хв<extra></extra>",
    ))
    fig.add_hline(
        y=sim["mean_wait"],
        line_dash="dash", line_color="#E74C3C", line_width=1.5,
        annotation_text=f"Фінальне значення: {_ua_number(sim['mean_wait'], 4)} хв",
        annotation_font_size=11,
        annotation_position="top right",
    )
    fig.update_layout(
        separators=", ",
        xaxis_title="Кількість змодельованих клієнтів (N)",
        yaxis_title="Середній час очікування Wq (хв)",
        template="plotly_white",
        height=320,
        margin=dict(b=20),
        legend=dict(
            x=0.6, y=0.95,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#ccc", borderwidth=1,
        ),
    )
    return fig


#  Валідація 

def chart_convergence_validation(val):
    """Збіжність Wq симуляції до теоретичного значення."""
    fig = go.Figure()
    fig.add_hline(
        y=val["wq_theory"],
        line_dash="dash", line_color="#E74C3C", line_width=2,
        annotation_text=f"Значення за формулою: {_ua_number(val['wq_theory'], 4)} хв",
        annotation_font_size=11,
        annotation_position="bottom right",
    )
    fig.add_trace(go.Scatter(
        x=val["ns"], y=val["wq_sim"],
        mode="lines+markers",
        name="Середнє Wq з симуляції Монте-Карло",
        line=dict(color="#2980B9", width=2),
        marker=dict(size=8),
        hovertemplate="N=%{x:,} заявок<br>Середнє Wq=%{y:.4f} хв<extra></extra>",
    ))
    fig.update_layout(
        separators=", ",
        xaxis_title="Кількість змодельованих заявок N",
        yaxis_title="Середній час очікування Wq (хв)",
        template="plotly_white",
        height=360,
        margin=dict(b=20),
        legend=dict(
            x=0.02, y=0.05,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#ccc", borderwidth=1,
        ),
    )
    return fig


def chart_error_by_n(val):
    """Relative difference from theory for each simulation sample size."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"{n:,}".replace(",", " ") for n in val["ns"]],
        y=val["errors_pct"],
        marker_color="#2980B9",
        text=[f"{_ua_number(e)}%" for e in val["errors_pct"]],
        textposition="outside",
        textangle=0,
        textfont_size=12,
        cliponaxis=False,
        hovertemplate=(
            "N=%{x}<br>Відносна різниця: %{y:.2f}%"
            "<br>Статистична невизначеність на графіку не показана.<extra></extra>"
        ),
        name="Відносна різниця",
    ))
    fig.update_layout(
        separators=", ",
        xaxis_title="Кількість змодельованих заявок N",
        yaxis_title="Відхилення від теорії (%)",
        xaxis_type="category",
        template="plotly_white",
        height=360,
        margin=dict(b=20),
    )
    return fig
