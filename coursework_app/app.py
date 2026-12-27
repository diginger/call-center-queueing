import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

from data_loader import (
    load_all_months, load_data, quality_summary, interval_summary, group_profile,
    estimate_staffing,
)

from erlang_c import analytical_mmc
from monte_carlo import run_simulation
from validation import run_validation, compare_real_data_models, summarize_real_data_errors
from charts import (
    chart_wait_distribution,
    chart_convergence_simulation,
    chart_analytical_metrics,
    chart_convergence_validation,
    chart_error_by_n,
)

st.set_page_config(page_title="Моделювання СМО", layout="wide")

DATA_DIR = Path(__file__).resolve().parent / "data"

@st.cache_data(show_spinner=False)
def load_selected_dataset(selection):
    if selection == "__ALL__":
        return load_all_months(DATA_DIR)
    if isinstance(selection, (list, tuple)):
        # Files are always read in the same (file-name) order, so that the
        # seeded simulation gives the same result for the same set of months
        # regardless of the order in which they were selected.
        return pd.concat(
            (load_data(DATA_DIR / month) for month in sorted(selection)),
            ignore_index=True,
        )
    return load_data(DATA_DIR / selection)


MONTH_NAMES_UA = {
    "January": "Січень", "February": "Лютий", "March": "Березень",
    "April": "Квітень", "May": "Травень", "June": "Червень",
    "July": "Липень", "August": "Серпень", "September": "Вересень",
    "October": "Жовтень", "November": "Листопад", "December": "Грудень",
}


def _ua_number(value, digits=3):
    """Format numeric values for Ukrainian-language tables (space thousands, comma decimal)."""
    if pd.isna(value):
        return "—"
    number = float(value)
    if number.is_integer():
        return f"{int(number):,}".replace(",", " ")
    formatted = f"{number:,.{digits}f}".replace(",", "\0").replace(".", ",").replace("\0", " ")
    return formatted.rstrip("0").rstrip(",") if digits > 0 else formatted


def _ua_table(frame, digits=3):
    """Return a display-only copy with localized numeric values."""
    display = frame.copy()
    for column in display.select_dtypes(include="number").columns:
        display[column] = display[column].map(lambda value: _ua_number(value, digits))
    return display


def _ua_line_chart(frame, y_title):
    """Draw a compact time-of-day chart with Ukrainian numeric separators."""
    figure = go.Figure()
    for column in frame.columns:
        figure.add_trace(
            go.Scatter(x=frame.index.astype(str), y=frame[column], mode="lines", name=column)
        )
    figure.update_layout(
        height=330,
        margin=dict(l=15, r=15, t=20, b=20),
        separators=", ",
        xaxis_title="Час початку інтервалу",
        yaxis_title=y_title,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(figure, use_container_width=True)

mode = st.radio(
    "Режим роботи",
    ["Ручні параметри", "Реальні дані"],
    horizontal=True,
    label_visibility="collapsed",
)

if mode == "Ручні параметри":

    st.title("Моделювання систем масового обслуговування")
    st.caption("Аналітична модель M/M/c · Метод Монте-Карло · Валідація")
    st.divider()

    st.info(
        "**Що робить ця програма:**  \n"
        "Аналізує роботу системи масового обслуговування — будь-якої системи "
        "де є випадковий потік заявок і сервери що їх обробляють "
        "(наприклад: запити до бази даних, пакети в мережі, виклики до API).  \n\n"
        "**Аналітична модель M/M/c** — розрахунок характеристик за її припущень: "
        "пуассонівський потік, експоненційне обслуговування та фіксована кількість серверів.  \n\n"
        "**Метод Монте-Карло** — імітаційна симуляція: програма програє роботу системи "
        "багато разів з випадковими часами надходження і обслуговування, "
        "і показує розподіл часу очікування та ймовірності ризиків.  \n\n"
        "**Перевірка симуляції** — порівнюємо її результат з аналітичним розрахунком "
        "для тієї самої моделі M/M/c. Це перевіряє реалізацію моделі, а не її відповідність "
        "будь-якому реальному кол-центру."
    )

    st.divider()

    #  Бічна панель 
    st.sidebar.header("Параметри системи")
    st.sidebar.subheader("Характеристики потоку")

    lam = st.sidebar.number_input(
        "λ — інтенсивність потоку (заявок/хв)",
        min_value=0.1, max_value=100.0, value=10.0, step=0.5,
        help=(
            "Скільки заявок надходить до системи в середньому за хвилину.\n\n"
            "Наприклад: λ=10 означає що кожні 6 секунд надходить нова заявка.\n\n"
            "Орієнтири: кол-центр 5–20, база даних 50–500, веб-сервер 100–1000."
        )
    )
    st.sidebar.caption(f"Тобто приблизно 1 заявка кожні {_ua_number(60/lam, 1)} секунд")

    mu = st.sidebar.number_input(
        "μ — швидкість обслуговування (заявок/хв на сервер)",
        min_value=0.1, max_value=100.0, value=4.0, step=0.5,
        help=(
            "Скільки заявок може обробити ОДИН сервер за хвилину.\n\n"
            "Наприклад: μ=4 означає що один сервер витрачає в середньому 15 секунд на заявку."
        )
    )
    st.sidebar.caption(f"Тобто приблизно {_ua_number(60/mu, 1)} секунд на одну заявку")

    c = st.sidebar.number_input(
        "c — кількість серверів",
        min_value=1, max_value=20, value=3, step=1,
        help="Скільки серверів або каналів обробки працюють паралельно."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Стандарт якості (SLA)")

    sla = st.sidebar.number_input(
        "SLA — максимально допустимий час очікування (хв)",
        min_value=0.01, max_value=60.0, value=5.0, step=0.1,
        help=(
            "SLA (Service Level Agreement) — максимальний час очікування клієнта в черзі "
            "який вважається прийнятним.\n\n"
            "Програма покаже який відсоток заявок перевищує цей ліміт.\n\n"
            "Орієнтири: кол-центр 3–5 хв, банк 10–15 хв, веб-сервер 0,01–0,03 хв."
        )
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Параметри симуляції")

    n_iter = st.sidebar.select_slider(
        "N — кількість змодельованих заявок",
        options=[1000, 5000, 10000, 50000],
        value=10000,
        help=(
            "Скільки заявок проходить через систему в одному імітаційному прогоні.\n\n"
            "Більше заявок → менша випадкова похибка, але довше рахується.\n\n"
            "10 000 — це налаштування для демонстрації. Похибка Монте-Карло залежить від "
            "показника та умов системи й не має гарантованого порога 2%."
        )
    )

    fixed_seed = st.sidebar.checkbox(
        "Фіксувати seed",
        value=True,
        help=(
            "Seed — початкове значення генератора випадкових чисел.\n\n"
            "Якщо увімкнено: результати однакові при кожному запуску "
            "(зручно для відтворення результатів).\n\n"
            "Якщо вимкнено: кожен запуск дає трохи інші результати."
        )
    )

    rho = lam / (c * mu)

    if rho >= 1:
        st.sidebar.error(
            f"Система не справляється з навантаженням.\n\n"
            f"ρ = {_ua_number(rho, 3)} — заявки надходять швидше ніж сервери встигають їх обробляти: "
            f"{c} серверів можуть обробити максимум {_ua_number(c*mu, 0)} заявок/хв, "
            f"а надходить {_ua_number(lam, 0)}.\n\n"
            f"Збільшіть кількість серверів або швидкість обслуговування."
        )
    else:
        label = "стабільна" if rho < 0.7 else "завантажена" if rho < 0.9 else "критична"
        st.sidebar.success(f"ρ = {_ua_number(rho, 3)} — система {label}")
        st.sidebar.caption(
            f"ρ — коефіцієнт завантаження: яку частку часу сервери зайняті. "
            f"Рахується як λ/(c·μ) = {lam}/({c}·{mu}) = {_ua_number(rho, 3)}. "
            f"Має бути менше 1."
        )

    # Кнопка запуску 
    st.header("Результати аналізу")

    if rho >= 1:
        st.error(
            f"**Система не справляється з навантаженням**  \n"
            f"Заявки надходять зі швидкістю {lam} /хв, "
            f"а {c} серверів можуть обробити максимум {_ua_number(c*mu, 0)} /хв.  \n\n"
            f"Черга буде постійно зростати і система ніколи не зможе обробити всі заявки. "
            f"Збільшіть кількість серверів або швидкість обслуговування."
        )
    else:
        run_btn = st.button(
            "Запустити моделювання",
            type="primary",

        )

        if "results" not in st.session_state and not run_btn:
            c1, c2, c3 = st.columns(3)
            c1.info("**Крок 1**  \nВведіть λ, μ, c у бічній панелі")
            c2.info("**Крок 2**  \nВстановіть SLA і кількість заявок N")
            c3.info("**Крок 3**  \nНатисніть кнопку запуску")

        if run_btn:
            seed = 42 if fixed_seed else None
            with st.spinner("Виконується моделювання..."):
                analytics = analytical_mmc(lam, mu, c)
                sim       = run_simulation(lam, mu, c, sla, n_iter, seed)
                val       = run_validation(lam, mu, c, sla, n_max=min(n_iter, 10000), seed=seed)

                analytics_variants = []
                for ci in range(1, min(c + 4, 12)):
                    a = analytical_mmc(lam, mu, ci)
                    a["c"] = ci
                    analytics_variants.append(a)

                st.session_state["results"] = {
                    "analytics":          analytics,
                    "sim":                sim,
                    "val":                val,
                    "analytics_variants": analytics_variants,
                    "params": {"lam": lam, "mu": mu, "c": c, "sla": sla, "n_iter": n_iter},
                }

        if "results" in st.session_state:
            r         = st.session_state["results"]
            analytics = r["analytics"]
            sim       = r["sim"]
            val       = r["val"]
            p         = r["params"]
            # Показуємо параметри, з якими справді рахували, а не поточні з панелі.
            sla, n_iter = p["sla"], p["n_iter"]

            status_ua = {"Stable": "Стабільна", "Busy": "Завантажена", "Critical": "Критична"}
            st.subheader(f"Стан системи: {status_ua[analytics['status']]}")

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Завантаженість серверів",
                f"{_ua_number(analytics['rho']*100, 1)}%",
                help="Який відсоток часу сервери зайняті.\nФормула: ρ = λ/(c·μ)\nЯкщо більше 90% — система на межі."
            )
            m2.metric(
                "Середній час очікування в черзі (за формулою)",
                f"{_ua_number(analytics['wq'], 3)} хв",
                help="Скільки в середньому чекає заявка в черзі.\nФормула: Wq = Lq/λ (закон Літтла)\nРозраховано точно за формулою Ерланга."
            )
            m3.metric(
                "Заявок чекали довше SLA-ліміту",
                f"{_ua_number(sim['p_sla_violation']*100, 1)}%",
                help=f"Відсоток заявок що чекали довше {sla} хв.\nРозраховано з симуляції: кількість порушень / N."
            )

            st.divider()

            tab1, tab2, tab3 = st.tabs([
                "1. Розрахунок за формулою",
                "2. Імітація роботи черги",
                "3. Порівняння результатів",
            ])
            st.caption(
                "Послідовність проста: формула дає еталон для ідеалізованої черги; "
                "симуляція програє випадкові надходження та обслуговування; "
                "порівняння показує, наскільки результати симуляції близькі до формули."
            )

            #  ВКЛАДКА 1 
            with tab1:
                st.subheader("Точний математичний розрахунок")
                st.caption(
                    "Наведені значення є точними для математичної моделі M/M/c за її припущень. "
                    "Реальний кол-центр може відрізнятися від цієї моделі."
                )

                a1, a2, a3 = st.columns(3)
                a1.metric(
                    "Завантаженість серверів",
                    f"{_ua_number(analytics['rho'], 4)}",
                    help=(
                        "Яку частку часу сервери зайняті обробкою заявок.\n\n"
                        "Формула: ρ = λ / (c · μ)\n\n"
                        "Наприклад, 0,83 означає що сервери зайняті 83% часу.\n"
                        "Обов'язково має бути менше 1."
                    )
                )
                a2.metric(
                    "Шанс потрапити в чергу",
                    f"{_ua_number(analytics['p_wait']*100, 2)}%",
                    help=(
                        "Ймовірність що заявка не потрапить одразу до вільного сервера "
                        "і буде змушена чекати в черзі.\n\n"
                        "Розраховано за формулою Ерланга-C — головною формулою моделі M/M/c:\n"
                        "C(c, a) = [aᶜ / (c! · (1−ρ))] · P₀"
                    )
                )
                a3.metric(
                    "Середній час очікування в черзі",
                    f"{_ua_number(analytics['wq'], 4)} хв",
                    help="Середній час до початку обслуговування за законом Літтла: Wq = Lq / λ."
                )

                with st.expander("Додаткові показники формули"):
                    b1, b2, b3 = st.columns(3)
                    b1.metric(
                    "Повний час від приходу до виходу",
                    f"{_ua_number(analytics['w'], 4)} хв",
                    help=(
                        "Скільки загалом проводить заявка в системі: "
                        "час очікування + час обслуговування.\n\n"
                        "Формула: W = Wq + 1/μ"
                    )
                )
                    b2.metric(
                    "Скільки заявок одночасно в системі",
                    f"{_ua_number(analytics['l'], 4)}",
                    help=(
                        "Середня кількість заявок в системі в будь-який момент: "
                        "і ті що чекають, і ті що обслуговуються.\n\n"
                        "Формула: L = Lq + a = λ · W (закон Літтла)"
                    )
                )
                    b3.metric(
                    "Шанс що всі сервери вільні",
                    f"{_ua_number(analytics['p0']*100, 2)}%",
                    help=(
                        "Відсоток часу коли в системі немає жодної заявки "
                        "і всі сервери вільні.\n\n"
                        "Формула: P₀ = [Σ aⁿ/n! + aᶜ/(c!·(1−ρ))]⁻¹"
                    )
                )
                    b4, b5, _ = st.columns(3)
                    b4.metric(
                    "Відношення потоку до швидкості обслуговування",
                    f"{_ua_number(analytics['a'], 4)} Ерл",
                    help=(
                        "Технічна змінна для розрахунку формули Ерланга.\n\n"
                        "Формула: a = λ / μ\n\n"
                        "Вимірюється в Ерлангах — одиниця названа на честь "
                        "А.К. Ерланга, засновника теорії черг."
                    )
                )
                    b5.metric(
                    "Середня довжина черги",
                    f"{_ua_number(analytics['lq'], 4)} заявок",
                    help="Середня кількість заявок, які чекають у черзі в будь-який момент."
                )

                st.divider()
                st.markdown("**Як змінюється черга при додаванні серверів:**")
                st.caption(
                    "Графік показує середній час очікування при різній кількості серверів. "
                    "Додавання перших серверів дає найбільший ефект. "
                    "Зелений — стабільна зона (ρ<0,7), жовтий — завантажена (0,7≤ρ<0,9), "
                    "червоний — критична (ρ≥0,9)."
                )
                st.plotly_chart(
                    chart_analytical_metrics(r["analytics_variants"]),

                )

            #  ВКЛАДКА 2 
            with tab2:
                st.subheader("Імітаційна симуляція")
                st.caption(
                    f"Змодельовано {_ua_number(n_iter, 0)} заявок. Графік і три числа нижче "
                    "показують, скільки вони чекали та як часто порушувався заданий SLA."
                )

                s1, s2, s3 = st.columns(3)
                s1.metric(
                    "Середнє очікування",
                    f"{_ua_number(sim['mean_wait'], 3)} хв",
                    help="Середній час очікування всіх змодельованих заявок."
                )
                s2.metric(
                    "Очікування для 9 з 10 заявок (P90)",
                    f"{_ua_number(sim['p90'], 3)} хв",
                    help="90% заявок чекали не довше цього часу."
                )
                s3.metric(
                    f"Чекали довше ліміту SLA ({_ua_number(sla, 1)} хв)",
                    f"{_ua_number(sim['p_sla_violation']*100, 1)}%",
                    help="Частка заявок, які чекали довше заданого граничного часу."
                )

                st.divider()
                st.markdown("**Як розподілився час очікування**")
                st.caption(
                    "Більшість заявок зосереджена біля короткого очікування; довгий хвіст показує рідкісні затримки."
                )
                st.plotly_chart(
                    chart_wait_distribution(sim, analytics),
                    use_container_width=True,
                )

                with st.expander("Додаткові показники й збіжність симуляції"):
                    details = st.columns(4)
                    details[0].metric("Медіана очікування (P50)", f"{_ua_number(sim['p50'], 3)} хв")
                    details[1].metric("Довге очікування (P99)", f"{_ua_number(sim['p99'], 3)} хв")
                    details[2].metric("Без очікування", f"{_ua_number(sim['p_zero_wait']*100, 1)}%")
                    details[3].metric("Понад подвійний SLA", f"{_ua_number(sim['p_overload']*100, 1)}%")
                    st.caption("Графік показує, як коливається середнє очікування в міру надходження нових заявок.")
                    st.plotly_chart(chart_convergence_simulation(sim), use_container_width=True)

            #  ВКЛАДКА 3 
            with tab3:
                st.subheader("Перевірка точності симуляції")
                st.caption(
                    "Аналітична модель M/M/c дає точне значення середнього часу очікування Wq. "
                    "Монте-Карло теж рахує середнє Wq — але зі своїх симуляцій. "
                    "Тут ми порівнюємо ці два значення і дивимося наскільки вони збігаються. "
                    "Різниця між одним запуском симуляції та формулою є випадковою і не має "
                    "універсального порога, який сам по собі доводить коректність."
                )

                if val:
                    v1, v2, v3 = st.columns(3)
                    v1.metric(
                        "Точний середній час очікування за формулою Ерланга",
                        f"{_ua_number(val['wq_theory'], 4)} хв",
                        help=(
                            "Середній час очікування розрахований точно "
                            "за формулою Ерланга-C і законом Літтла.\n\n"
                            "Формула: Wq = Lq/λ, де Lq = C(c,a)·ρ/(1−ρ)"
                        )
                    )
                    v2.metric(
                        "Середній час очікування з симуляції",
                        f"{_ua_number(val['wq_sim'][-1], 4)} хв",
                        help=(
                            f"Середній час очікування отриманий як середнє "
                            f"арифметичне з {_ua_number(val['ns'][-1], 0)} значень симуляції.\n\n"
                            f"Формула: W̄q = (W1 + W2 + ... + WN) / N"
                        )
                    )
                    v3.metric(
                        "Наскільки симуляція відрізняється від теорії",
                        f"{_ua_number(val['final_error'], 2)}%",
                        help=(
                            "Відносне відхилення симуляції від точного теоретичного значення.\n\n"
                            "Формула: ε = |Wq_симуляція − Wq_теорія| / Wq_теорія · 100%\n\n"
                            "Це відхилення одного запуску; його слід тлумачити з урахуванням випадкової похибки."
                        )
                    )
                    ci_low, ci_high = val["ci95"][-1]
                    in_ci = val["theory_in_ci"][-1]
                    ci_text = (
                        f"95% довірчий інтервал середнього Wq з симуляції: "
                        f"[{_ua_number(ci_low, 4)}; {_ua_number(ci_high, 4)}] хв (метод групових середніх, 20 груп). "
                    )
                    if in_ci:
                        st.success(
                            ci_text
                            + f"Теоретичне Wq = {_ua_number(val['wq_theory'], 4)} хв лежить у цьому інтервалі, "
                            "тобто розбіжність пояснюється випадковою похибкою симуляції. "
                            "Це підтримує коректність реалізації M/M/c, але не доводить "
                            "відповідність моделі реальній системі."
                        )
                    else:
                        st.warning(
                            ci_text
                            + f"Теоретичне Wq = {_ua_number(val['wq_theory'], 4)} хв не потрапляє в інтервал. "
                            "Можливі причини: замале N, старт з порожньої системи або "
                            "навантаження, близьке до 1. Спробуйте більше N."
                        )

                    st.markdown("**Як змінюється середнє очікування зі збільшенням кількості заявок**")
                    st.caption("Лінія симуляції коливається навколо точного значення формули; це демонструє випадкову похибку одного запуску.")
                    st.plotly_chart(chart_convergence_validation(val), use_container_width=True)

                    with st.expander("Докладні похибки та довірчі інтервали"):
                        detail_metrics = st.columns(2)
                        detail_metrics[0].metric("Середня абсолютна похибка (MAE)", f"{_ua_number(val['mae'], 4)} хв")
                        detail_metrics[1].metric("Середньоквадратична похибка (RMSE)", f"{_ua_number(val['rmse'], 4)} хв")
                        st.markdown("**Інтервали й відхилення за різної кількості заявок**")
                        st.dataframe(
                            _ua_table(pd.DataFrame({
                                "N, заявок": val["ns"],
                                "Середнє Wq симуляції, хв": val["wq_sim"],
                                "Нижня межа 95%, хв": [ci[0] for ci in val["ci95"]],
                                "Верхня межа 95%, хв": [ci[1] for ci in val["ci95"]],
                                "Відхилення, %": val["errors_pct"],
                                "Теорія в інтервалі": [
                                    "—" if flag is None else ("так" if flag else "ні")
                                    for flag in val["theory_in_ci"]
                                ],
                            }), digits=4),
                            hide_index=True,
                            width="stretch",
                        )
                        st.markdown("**Відносне відхилення за кількістю заявок**")
                        st.plotly_chart(chart_error_by_n(val), use_container_width=True)
                else:
                    st.error("Валідація недоступна — система нестабільна.")
else:
    st.title("Реальні дані кол-центру")
    st.caption(
        "Оберіть місяці й довжину інтервалу, щоб порівняти фактичне очікування та відмови "
        "з прогнозами Erlang-C, Erlang-A і Монте-Карло."
    )

    month_order = list(MONTH_NAMES_UA)
    month_files = sorted(
        DATA_DIR.glob("*.txt"),
        key=lambda file: (
            month_order.index(file.stem) if file.stem in month_order else len(month_order),
            file.stem,
        ),
    )
    if not month_files:
        st.error(f"Не знайдено місячних TXT-файлів у папці: {DATA_DIR}")
    else:
        month_options = [file.name for file in month_files]
        selected_months = st.multiselect(
            "Місяці (можна вибрати кілька)",
            options=month_options,
            default=month_options,
            format_func=lambda value: MONTH_NAMES_UA.get(Path(value).stem, Path(value).stem),
            placeholder="Оберіть один або кілька місяців",
        )
        st.caption("Спочатку вибрані всі місяці. Зніміть непотрібні або залиште кілька потрібних у списку.")
        if not selected_months:
            st.warning("Оберіть хоча б один місяць, щоб переглянути дані.")
            st.stop()

        control1, control2 = st.columns([1, 2])
        with control1:
            interval_minutes = st.selectbox(
                "Довжина інтервалу",
                options=[15, 30, 60],
                index=1,
                format_func=lambda value: f"{value} хвилин",
            )
        with control2:
            st.caption(
                "У наборі немає графіка змін. Для розрахунків використовується лише наближена "
                "оцінка c за журналами дзвінків; її не можна вважати підтвердженою кількістю "
                "операторів на зміні. Нижче показано, як ця невизначеність впливає на висновки."
            )

        with st.spinner("Читаю й обробляю записи..."):
            data = load_selected_dataset(selected_months)

        summary = quality_summary(data)
        staffing = estimate_staffing(data, interval_minutes=interval_minutes)
        interval_data = interval_summary(
            data,
            interval_minutes=interval_minutes,
            c_by_interval=staffing["c_effective"],
        )

        total_calls = summary["primary_scope_rows"]
        abandon_share = (
            summary["primary_queue_abandon_rows"] / total_calls
            if total_calls
            else 0
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Дзвінки у вибраній системі", _ua_number(total_calls, 0))
        m2.metric("Обслуговано", _ua_number(summary["primary_served_rows"], 0))
        m3.metric("Покинули чергу", _ua_number(summary["primary_queue_abandon_rows"], 0))
        m4.metric("Частка відмов у черзі", f"{_ua_number(abandon_share * 100, 1)}%")

        with st.expander("Що входить у вибірку і що означає c"):
            st.info(
                "До основної вибірки входять типи PS, PE, NE, NW і TT для звичайної операторської "
                "групи. Тип IN виключено, оскільки документація описує для інтернет-послуг "
                "окремі операторські місця. Враховано неділю–четвер, 07:00–24:00, "
                "обслуговані дзвінки та дзвінки HANG, які справді потрапили до черги. "
                "PHANTOM виключено за документацією; дзвінки, що завершилися до черги, "
                "не вважаються відмовами від очікування оператора."
            )

            st.warning(
                "У цих даних не записано, скільки операторів були на зміні й доступні для "
                "дзвінків. Тому c — наближене значення з журналів: кількість різних ID, "
                "які обслуговували дзвінки в інтервалі або були зайняті, коли починалося "
                "очікування. Це не підтверджений штатний розклад і не точне c. Документовані "
                "8 операторських місць у розрахунок не підставляються; результати нижче "
                "потрібно читати разом із аналізом чутливості до c."
            )

        with st.expander("Перевірки даних і записи, що потребують уваги"):
            quality_labels = {
                "all_rows": "Усього вихідних рядків",
                "phantom_rows": "PHANTOM, виключено",
                "unknown_type_rows": "Невідомий тип послуги",
                "weekday_open_rows": "Робочі дні й години, усі типи",
                "primary_scope_rows": "Записи основної вибірки",
                "primary_served_rows": "Обслуговано в основній вибірці",
                "primary_queue_abandon_rows": "HANG після входу до черги",
                "primary_prequeue_hang_rows": "HANG до черги, виключено",
                "primary_queue_zero_wait_abandons": "Відмови в черзі з q_time = 0",
                "primary_service_missing_or_invalid": "Обслуговані з некоректною тривалістю",
                "primary_server_no_server": "AGENT із NO_SERVER",
            }
            quality_table = pd.DataFrame(
                {
                    "Перевірка": [quality_labels[key] for key in quality_labels],
                    "Кількість": [summary[key] for key in quality_labels],
                }
            )
            st.dataframe(_ua_table(quality_table, digits=0), hide_index=True, width="stretch")
            st.caption(
                "Вихідні записи не переписуються. Нульове очікування обслугованих дзвінків "
                "зберігається; проблемні рядки позначаються для перевірки й не використовуються "
                "для оцінювання середньої тривалості обслуговування."
            )

        if not interval_data.empty:
            with st.expander("Додаткові графіки й таблиці для докладного аналізу", expanded=False):
                max_rho_row = interval_data.loc[interval_data["rho"].idxmax()]
                unstable_count = int((interval_data["rho"] >= 1).sum())
                k1, k2, k3 = st.columns(3)
                k1.metric("Інтервал із найбільшим розрахунковим навантаженням", max_rho_row["interval"])
                k2.metric("Найбільше розрахункове rho", f"{_ua_number(max_rho_row['rho'], 3)}")
                k3.metric("Інтервали з розрахунковим rho ≥ 1", f"{unstable_count}")

                st.markdown("**Що видно в журналах про операторів**")
                staffing_view = staffing.assign(interval=interval_data["interval"].to_numpy())
                st.bar_chart(
                    staffing_view.set_index("interval")[[
                        "mean_active_agents", "mean_busy_when_queue",
                    ]].rename(columns={
                        "mean_active_agents": "ID операторів, які обслуговували дзвінки",
                        "mean_busy_when_queue": "Зайняті ID у моменти початку очікування",
                    }),
                    stack=False,
                )
                st.caption(
                    "Ці лінії показують лише операторів, чиї дзвінки видно в журналі. Вони не "
                    "показують усіх працівників на зміні або тих, хто був вільний, але не отримав дзвінок."
                )

                st.markdown("**Чутливість розрахунку до кількості операторів**")
                scenario_rows = []
                cases = [("оцінка − 1", -1), ("оцінка з даних", 0), ("оцінка + 1", 1)]
                for label_case, delta in cases:
                    c_case = (interval_data["c"] + delta).clip(lower=1)
                    rho_case = interval_data["rho"] * interval_data["c"] / c_case
                    scenario_rows.append({
                        "c": label_case,
                        "max_rho": rho_case.max(),
                        "intervals_rho_ge_1": int((rho_case >= 1).sum()),
                        "total_intervals": len(rho_case),
                    })
                st.dataframe(
                    _ua_table(pd.DataFrame(scenario_rows).rename(
                        columns={
                            "c": "Операторів",
                            "max_rho": "Максимальне rho",
                            "intervals_rho_ge_1": "Інтервалів із rho ≥ 1",
                            "total_intervals": "Усього інтервалів",
                        }
                    ), digits=3),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Таблиця показує, наскільки висновок про стаціонарність залежить від "
                    "точної кількості операторів, яку дані не фіксують напряму."
                )

                chart1, chart2 = st.columns(2)
                with chart1:
                    st.markdown("**Потік дзвінків за часом доби**")
                    _ua_line_chart(
                        interval_data.set_index("interval")[["lambda_per_min"]].rename(
                            columns={"lambda_per_min": "Інтенсивність, дзвінків за хвилину"}
                        ),
                        "Дзвінків за хвилину",
                    )
                with chart2:
                    st.markdown("**Фактичне середнє очікування за даними**")
                    _ua_line_chart(
                        interval_data.set_index("interval")[["mean_observed_wait_min"]].rename(
                            columns={"mean_observed_wait_min": "Фактичне очікування, хвилини"}
                        ),
                        "Хвилини",
                    )

                chart3, chart4 = st.columns(2)
                with chart3:
                    st.markdown("**Частка відмов серед дзвінків вибраної системи**")
                    abandon_chart = interval_data.set_index("interval")[["abandon_share"]] * 100
                    abandon_chart = abandon_chart.rename(columns={"abandon_share": "Відмови, %"})
                    _ua_line_chart(
                        abandon_chart,
                        "Частка відмов, %",
                    )
                with chart4:
                    st.markdown("**Розрахункове завантаження за вибраного c**")
                    _ua_line_chart(
                        interval_data.set_index("interval")[["rho"]].rename(
                            columns={"rho": "Завантаження системи (ρ)"}
                        ),
                        "Коефіцієнт завантаження ρ",
                    )
                    st.caption("ρ ≥ 1 означає, що формула Erlang-C не має скінченного прогнозу.")

                st.markdown("**Підсумок за інтервалами**")
                interval_labels = {
                    "interval": "Час початку",
                    "calls": "Кількість дзвінків",
                    "served": "Обслуговано",
                    "queue_abandons": "Покинули чергу",
                    "lambda_per_min": "Інтенсивність надходження, дзв./хв",
                    "mean_service_min": "Середній час обслуговування, хв",
                    "mu_per_min": "Інтенсивність обслуговування, 1/хв",
                    "c": "Оціночна кількість операторів",
                    "rho": "Завантаження системи (ρ)",
                    "mean_observed_wait_min": "Середнє очікування всіх, хв",
                    "mean_served_wait_min": "Середнє очікування обслугованих, хв",
                    "abandon_share": "Частка відмов у черзі",
                    "exponential_patience_rate_per_min": "Оціночна інтенсивність відмов, 1/хв",
                    "valid_service_n": "Коректні тривалості обслуговування",
                }
                interval_display = interval_data.rename(columns=interval_labels)
                interval_display["Частка відмов у черзі"] *= 100
                interval_display = interval_display.rename(
                    columns={"Частка відмов у черзі": "Частка відмов у черзі, %"}
                )
                st.dataframe(
                    _ua_table(interval_display, digits=4),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Інтенсивність відмов оцінюється як кількість виходів після входу до черги, "
                    "поділена на сумарний час очікування в черзі. Це параметр експоненційної "
                    "моделі терпіння, а не середнє терпіння без додаткових припущень."
                )

                st.divider()
                st.markdown("**Показники за типом послуги**")
                by_type = group_profile(data, "type_norm")
                type_columns = [
                    "type_norm", "calls", "queue_abandons", "abandon_share",
                    "mean_wait_min", "valid_service_n", "mean_service_min",
                    "service_cv", "service_p90_min", "service_max_min",
                ]
                type_display = by_type[type_columns].rename(
                        columns={
                            "type_norm": "Тип",
                            "calls": "Дзвінки",
                            "queue_abandons": "Відмови в черзі",
                            "abandon_share": "Частка відмов, %",
                            "mean_wait_min": "Середнє очікування, хв",
                            "valid_service_n": "Коректні тривалості",
                            "mean_service_min": "Середнє обслуговування, хв",
                            "service_cv": "Відносний розкид тривалості обслуговування",
                            "service_p90_min": "90-й перцентиль обслуговування, хв",
                            "service_max_min": "Максимум обслуговування, хв",
                        }
                    )
                type_display["Частка відмов, %"] *= 100
                st.dataframe(
                    _ua_table(type_display, digits=3),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "CV дорівнює 1 для експоненційного розподілу. Максимальні тривалості "
                    "показані як спостерігалися; їх не відфільтровано автоматично."
                )

                st.markdown("**Показники за кодом пріоритету**")
                by_priority = group_profile(data, "priority")
                priority_columns = [
                    "priority", "calls", "queue_abandons", "abandon_share",
                    "mean_wait_min", "served_zero_wait_share", "valid_service_n",
                    "mean_service_min",
                ]
                priority_display = by_priority[priority_columns].rename(
                        columns={
                            "priority": "Пріоритет",
                            "calls": "Дзвінки",
                            "queue_abandons": "Відмови в черзі",
                            "abandon_share": "Частка відмов, %",
                            "mean_wait_min": "Середнє очікування, хв",
                            "served_zero_wait_share": "Обслуговано без очікування, %",
                            "valid_service_n": "Коректні тривалості",
                            "mean_service_min": "Середнє обслуговування, хв",
                        }
                    )
                priority_display["Частка відмов, %"] *= 100
                priority_display["Обслуговано без очікування, %"] *= 100
                st.dataframe(
                    _ua_table(priority_display, digits=3),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Код 0 не можна автоматично трактувати як окрему групу клієнтів: "
                    "у документації згадано проблему запису ID для дзвінків без очікування."
                )

            st.divider()
            st.markdown("**Порівняння моделей із фактичними даними**")
            st.caption(
                "Після запуску з’являться похибки трьох моделей і два графіки: очікування та відмови. "
                "Порівняння умовне, бо в даних немає точного числа операторів на зміні; c оцінене за журналами."
            )
            if st.button("Запустити порівняння трьох моделей", key="run_real_validation"):
                with st.spinner("Розраховую моделі за вибраним набором даних..."):
                    comparison = compare_real_data_models(
                        interval_data=interval_data,
                        source_data=data,
                        interval_minutes=int(interval_minutes),
                        n_bootstrap=500,
                    )
                if comparison.empty:
                    st.warning("Для порівняння не вистачило коректних даних хоча б в одному інтервалі.")
                else:
                    errors = summarize_real_data_errors(comparison)
                    model_names = {
                        "mmc": "Erlang-C",
                        "erlang_a": "Erlang-A",
                        "simulation": "Монте-Карло",
                    }
                    summary_rows = []
                    for model, name in model_names.items():
                        result = errors[model]
                        summary_rows.append({
                            "Модель": name,
                            "MAE очікування, хв": result["wait_mae"],
                            "MAE частки відмов, в.п.": result["abandon_mae"] * 100,
                            "Інтервалів у розрахунку": result["intervals"],
                        })
                    st.dataframe(
                        _ua_table(pd.DataFrame(summary_rows), digits=3),
                        hide_index=True,
                        width="stretch",
                    )
                    st.caption(
                        "MAE — середнє абсолютне відхилення від фактичних даних; "
                        "для відмов похибка показана у відсоткових пунктах. Похибки "
                        "усереднюються з вагами за кількістю дзвінків у часових інтервалах."
                    )

                    st.markdown("**Фактичне очікування та дві моделі з відмовами**")
                    _ua_line_chart(
                        comparison.set_index("interval")[[
                            "observed_wait", "erlang_a_wait", "simulation_wait",
                        ]].rename(columns={
                            "observed_wait": "Фактичне",
                            "erlang_a_wait": "Erlang-A",
                            "simulation_wait": "Монте-Карло",
                        }),
                        "Середній час очікування, хвилини",
                    )
                    st.markdown("**Фактична частка відмов та прогнози**")
                    abandon_comparison = comparison.set_index("interval")[[
                            "observed_abandon", "erlang_a_abandon", "simulation_abandon",
                        ]] * 100
                    _ua_line_chart(
                        abandon_comparison.rename(columns={
                            "observed_abandon": "Фактична",
                            "erlang_a_abandon": "Erlang-A",
                            "simulation_abandon": "Монте-Карло",
                        }),
                        "Частка відмов, %",
                    )
                    st.info(
                        "Erlang-C не враховує відмови клієнтів і не дає скінченного стаціонарного "
                        "прогнозу, коли розрахункове навантаження rho ≥ 1. Тому її MAE рахується "
                        "лише на інтервалах, де прогноз існує. Результат цієї вкладки є порівнянням "
                            "на тому самому наборі даних, за яким оцінено параметри. Крім того, c є "
                            "наближеною оцінкою, бо журнали не містять графіка змін; тому похибки не "
                            "можна трактувати як незалежну перевірку точності для відомого штату."
                    )
                    with st.expander("Детальні результати й припущення моделей"):
                        full_table = comparison[[
                            "interval", "calls_observed", "c", "observed_wait", "mmc_wait",
                            "erlang_a_wait", "simulation_wait", "simulation_wait_ci95_low",
                            "simulation_wait_ci95_high", "observed_abandon", "mmc_abandon",
                            "erlang_a_abandon", "simulation_abandon",
                            "simulation_abandon_ci95_low", "simulation_abandon_ci95_high",
                            "mmc_status", "service_samples", "simulation_days", "simulated_calls",
                        ]].copy()
                        for share_column in (
                            "observed_abandon", "mmc_abandon", "erlang_a_abandon",
                            "simulation_abandon", "simulation_abandon_ci95_low",
                            "simulation_abandon_ci95_high",
                        ):
                            full_table[share_column] *= 100
                        full_table["mmc_status"] = full_table["mmc_status"].map({
                            "stable": "Стійка система",
                            "rho ≥ 1": "ρ ≥ 1 — немає скінченного прогнозу",
                        })
                        full_table = full_table.rename(columns={
                            "interval": "Час початку",
                            "calls_observed": "Кількість дзвінків",
                            "c": "Наближена оцінка c за журналами",
                            "observed_wait": "Фактичне очікування, хв",
                            "mmc_wait": "Erlang-C: очікування, хв",
                            "erlang_a_wait": "Erlang-A: очікування, хв",
                            "simulation_wait": "Монте-Карло: очікування, хв",
                            "simulation_wait_ci95_low": "Монте-Карло: нижня межа 95% ДІ, хв",
                            "simulation_wait_ci95_high": "Монте-Карло: верхня межа 95% ДІ, хв",
                            "observed_abandon": "Фактична частка відмов, %",
                            "mmc_abandon": "Erlang-C: частка відмов, %",
                            "erlang_a_abandon": "Erlang-A: частка відмов, %",
                            "simulation_abandon": "Монте-Карло: частка відмов, %",
                            "simulation_abandon_ci95_low": "Монте-Карло: нижня межа відмов 95% ДІ, %",
                            "simulation_abandon_ci95_high": "Монте-Карло: верхня межа відмов 95% ДІ, %",
                            "mmc_status": "Стан Erlang-C",
                            "service_samples": "Тривалостей у вибірці",
                            "simulation_days": "Змодельовано робочих днів",
                            "simulated_calls": "Змодельовано дзвінків",
                        })
                        st.dataframe(_ua_table(full_table, digits=4), hide_index=True, width="stretch")
                        st.caption(
                            "У таблиці по інтервалах наведені фактичні значення, прогнози та "
                            "95% інтервали для випадковості симуляції. Ці довірчі інтервали не "
                            "враховують невизначеність самих реальних даних."
                        )
                        st.markdown(
                            "Erlang-A та Монте-Карло припускають експоненційний час терпіння. "
                            "Монте-Карло додатково використовує емпіричні тривалості обслуговування, "
                            "змінний за інтервалами потік і переносить чергу між інтервалами. "
                            "На початку кожного змодельованого робочого дня черга порожня. "
                            "Параметри оцінені на тих самих даних, з якими виконується порівняння."
                        )
