
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --------------------------------------------------
# НАСТРОЙКИ СТРАНИЦЫ
# --------------------------------------------------

st.set_page_config(
    page_title="PID Aquarium Control",
    page_icon="🐠",
    layout="wide"
)

st.title("🐠 Система автоматического управления температурой аквариума")
st.markdown(
    "Интерактивное моделирование системы стабилизации температуры "
    "воды с помощью ПИД-регулятора."
)

st.divider()

# --------------------------------------------------
# МАТЕМАТИЧЕСКАЯ МОДЕЛЬ
# --------------------------------------------------

ROOM_TEMP = 22.0
INITIAL_TEMP = 24.0
SIMULATION_TIME = 8 * 3600
DT = 5


def simulate(
    setpoint,
    kp,
    ki,
    kd,
    volume,
    heater_power,
    heat_loss,
    replacement_fraction,
    replacement_temp,
    disturbance_enabled,
    controller_mode
):
    """
    Модель тепловых процессов в аквариуме.

    C*dT/dt = P - k*(T - T_room)

    PID:
    u = Kp*e + Ki*integral(e) - Kd*dT/dt
    """

    capacitance = volume * 4180

    time = np.arange(0, SIMULATION_TIME + DT, DT)
    temperature = np.zeros(len(time))
    power = np.zeros(len(time))
    error_values = np.zeros(len(time))

    temperature[0] = INITIAL_TEMP

    integral = 0.0
    previous_temp = INITIAL_TEMP

    disturbance_time = 2 * 3600
    disturbance_done = False

    for i in range(1, len(time)):

        current_temp = temperature[i - 1]

        # Внешнее возмущение: замена части воды
        if (
            disturbance_enabled
            and not disturbance_done
            and time[i] >= disturbance_time
        ):
            current_temp = (
                current_temp * (1 - replacement_fraction)
                + replacement_temp * replacement_fraction
            )
            disturbance_done = True

        # Ошибка регулирования
        error = setpoint - current_temp
        error_values[i] = error

        # Производная температуры
        derivative = (current_temp - previous_temp) / DT

        # PID-регулятор
        proportional = kp * error
        integral_term = ki * integral
        derivative_term = -kd * derivative

        control_unlimited = (
            proportional + integral_term + derivative_term
        )

        # Ограничение мощности нагревателя
        control = np.clip(control_unlimited, 0, heater_power)

        # Защита от интегрального насыщения
        if controller_mode == "Без защиты":
            integral += error * DT

        elif controller_mode == "Условное интегрирование":
            if (
                0 <= control_unlimited <= heater_power
                or (control_unlimited > heater_power and error < 0)
                or (control_unlimited < 0 and error > 0)
            ):
                integral += error * DT

        elif controller_mode == "Back-calculation":
            if ki > 0:
                kaw = 0.02
                integral += (
                    error
                    + kaw * (control - control_unlimited) / ki
                ) * DT
            else:
                integral += error * DT

        # Тепловой баланс аквариума
        heat_loss_power = heat_loss * (current_temp - ROOM_TEMP)

        temperature_change = (
            control - heat_loss_power
        ) / capacitance * DT

        new_temp = current_temp + temperature_change

        temperature[i] = new_temp
        power[i] = control

        previous_temp = current_temp

    return pd.DataFrame({
        "Время, ч": time / 3600,
        "Температура, °C": temperature,
        "Мощность нагревателя, Вт": power,
        "Ошибка, °C": error_values
    })


# --------------------------------------------------
# РАСЧЁТ ПОКАЗАТЕЛЕЙ КАЧЕСТВА
# --------------------------------------------------

def calculate_metrics(data, setpoint):

    temps = data["Температура, °C"].to_numpy()
    times = data["Время, ч"].to_numpy()

    disturbance_index = np.searchsorted(times, 2.0)

    overshoot = max(0, np.max(temps) - setpoint)

    recovery_time = None

    # Время восстановления после замены воды
    for i in range(disturbance_index, len(temps)):
        if np.all(np.abs(temps[i:] - setpoint) <= 0.5):
            recovery_time = times[i] - 2.0
            break

    return {
        "final_temp": temps[-1],
        "overshoot": overshoot,
        "recovery": recovery_time,
        "final_power": data["Мощность нагревателя, Вт"].iloc[-1]
    }


# --------------------------------------------------
# БОКОВАЯ ПАНЕЛЬ С ПАРАМЕТРАМИ
# --------------------------------------------------

st.sidebar.header("⚙️ Параметры системы")

st.sidebar.subheader("Параметры аквариума")

volume = st.sidebar.slider(
    "Объём аквариума, л",
    40, 250, 100, 10
)

initial_temp = INITIAL_TEMP

setpoint = st.sidebar.slider(
    "Заданная температура, °C",
    23.0, 30.0, 26.0, 0.5
)

heater_power = st.sidebar.slider(
    "Максимальная мощность нагревателя, Вт",
    50, 300, 100, 10
)

heat_loss = st.sidebar.slider(
    "Коэффициент теплопотерь",
    2.0, 20.0, 8.0, 0.5
)

st.sidebar.divider()

st.sidebar.subheader("Настройки ПИД-регулятора")

kp = st.sidebar.slider(
    "Коэффициент P (Kp)",
    0.0, 500.0, 100.0, 5.0
)

ki = st.sidebar.slider(
    "Коэффициент I (Ki)",
    0.0, 0.5, 0.08, 0.005
)

kd = st.sidebar.slider(
    "Коэффициент D (Kd)",
    0.0, 10000.0, 1000.0, 100.0
)

st.sidebar.divider()

st.sidebar.subheader("Внешнее возмущение")

disturbance_enabled = st.sidebar.checkbox(
    "Включить замену части воды",
    value=True
)

replacement_fraction = st.sidebar.slider(
    "Доля заменяемой воды",
    0.0, 0.5, 0.2, 0.05
)

replacement_temp = st.sidebar.slider(
    "Температура новой воды, °C",
    5.0, 25.0, 18.0, 0.5
)

st.sidebar.caption(
    "Замена воды происходит на втором часу моделирования."
)

st.sidebar.divider()

st.sidebar.subheader("Защита интегральной составляющей")

controller_mode = st.sidebar.selectbox(
    "Режим регулятора",
    [
        "Условное интегрирование",
        "Без защиты",
        "Back-calculation"
    ]
)

# --------------------------------------------------
# ОСНОВНОЙ РАСЧЁТ
# --------------------------------------------------

data = simulate(
    setpoint,
    kp,
    ki,
    kd,
    volume,
    heater_power,
    heat_loss,
    replacement_fraction,
    replacement_temp,
    disturbance_enabled,
    controller_mode
)

metrics = calculate_metrics(data, setpoint)

# --------------------------------------------------
# ИНФОРМАЦИЯ О СИСТЕМЕ
# --------------------------------------------------

st.subheader("Параметры моделируемой системы")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Объём аквариума", f"{volume} л")
col2.metric("Заданная температура", f"{setpoint:.1f} °C")
col3.metric("Температура помещения", f"{ROOM_TEMP:.1f} °C")
col4.metric("Мощность нагревателя", f"{heater_power} Вт")

st.divider()

# --------------------------------------------------
# ГРАФИК ТЕМПЕРАТУРЫ
# --------------------------------------------------

st.subheader("📈 Изменение температуры воды")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=data["Время, ч"],
    y=data["Температура, °C"],
    mode="lines",
    name="Температура воды",
    line=dict(width=3)
))

fig.add_hline(
    y=setpoint,
    line_dash="dash",
    annotation_text="Заданная температура",
    annotation_position="top left"
)

if disturbance_enabled:
    fig.add_vline(
        x=2,
        line_dash="dot",
        annotation_text="Замена воды",
        annotation_position="top right"
    )

fig.update_layout(
    xaxis_title="Время моделирования, ч",
    yaxis_title="Температура, °C",
    height=450,
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# ГРАФИК МОЩНОСТИ НАГРЕВАТЕЛЯ
# --------------------------------------------------

st.subheader("🔥 Работа нагревателя")

fig_power = go.Figure()

fig_power.add_trace(go.Scatter(
    x=data["Время, ч"],
    y=data["Мощность нагревателя, Вт"],
    mode="lines",
    name="Мощность нагревателя",
    fill="tozeroy"
))

fig_power.update_layout(
    xaxis_title="Время моделирования, ч",
    yaxis_title="Мощность, Вт",
    height=300,
    template="plotly_white"
)

st.plotly_chart(fig_power, use_container_width=True)

# --------------------------------------------------
# ПОКАЗАТЕЛИ КАЧЕСТВА РЕГУЛИРОВАНИЯ
# --------------------------------------------------

st.subheader("📊 Показатели качества регулирования")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Температура в конце",
    f"{metrics['final_temp']:.2f} °C"
)

col2.metric(
    "Максимальное превышение",
    f"{metrics['overshoot']:.2f} °C"
)

if metrics["recovery"] is not None:
    recovery_text = f"{metrics['recovery']:.2f} ч"
else:
    recovery_text = "Не достигнуто"

col3.metric(
    "Время восстановления",
    recovery_text
)

col4.metric(
    "Мощность в конце",
    f"{metrics['final_power']:.1f} Вт"
)

st.divider()

# --------------------------------------------------
# СРАВНЕНИЕ СИСТЕМ С ЗАЩИТОЙ И БЕЗ ЗАЩИТЫ
# --------------------------------------------------

st.subheader("⚖️ Сравнение работы регуляторов")

st.write(
    "Сравним две системы с одинаковыми параметрами: "
    "в одной используется защита от интегрального насыщения, "
    "в другой защита отключена."
)

if st.button("Построить сравнительный график", type="primary"):

    protected_data = simulate(
        setpoint, kp, ki, kd, volume,
        heater_power, heat_loss,
        replacement_fraction, replacement_temp,
        disturbance_enabled,
        "Условное интегрирование"
    )

    unprotected_data = simulate(
        setpoint, kp, ki, kd, volume,
        heater_power, heat_loss,
        replacement_fraction, replacement_temp,
        disturbance_enabled,
        "Без защиты"
    )

    fig_compare = go.Figure()

    fig_compare.add_trace(go.Scatter(
        x=protected_data["Время, ч"],
        y=protected_data["Температура, °C"],
        mode="lines",
        name="С защитой от насыщения",
        line=dict(width=3)
    ))

    fig_compare.add_trace(go.Scatter(
        x=unprotected_data["Время, ч"],
        y=unprotected_data["Температура, °C"],
        mode="lines",
        name="Без защиты",
        line=dict(width=3, dash="dash")
    ))

    fig_compare.add_hline(
        y=setpoint,
        line_dash="dot",
        annotation_text="Заданная температура"
    )

    if disturbance_enabled:
        fig_compare.add_vline(
            x=2,
            line_dash="dot",
            annotation_text="Замена воды"
        )

    fig_compare.update_layout(
        xaxis_title="Время, ч",
        yaxis_title="Температура, °C",
        height=500,
        hovermode="x unified",
        template="plotly_white"
    )

    st.plotly_chart(fig_compare, use_container_width=True)

    protected_metrics = calculate_metrics(
        protected_data, setpoint
    )

    unprotected_metrics = calculate_metrics(
        unprotected_data, setpoint
    )

    comparison = pd.DataFrame({
        "Показатель": [
            "Температура в конце, °C",
            "Максимальное превышение, °C",
            "Мощность в конце, Вт"
        ],
        "С защитой": [
            round(protected_metrics["final_temp"], 2),
            round(protected_metrics["overshoot"], 2),
            round(protected_metrics["final_power"], 2)
        ],
        "Без защиты": [
            round(unprotected_metrics["final_temp"], 2),
            round(unprotected_metrics["overshoot"], 2),
            round(unprotected_metrics["final_power"], 2)
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

# --------------------------------------------------
# ТЕОРЕТИЧЕСКАЯ СПРАВКА
# --------------------------------------------------

st.divider()

with st.expander("📚 Как работает математическая модель?"):

    st.markdown("""
    **1. Тепловой баланс аквариума**

    Изменение температуры воды описывается уравнением:

    `C · dT/dt = P − k · (T − Tкомн)`

    Где:

    - C — теплоёмкость воды в аквариуме;
    - T — текущая температура воды;
    - Tкомн — температура помещения;
    - P — мощность нагревателя;
    - k — коэффициент теплопотерь.

    **2. ПИД-регулятор**

    Управляющее воздействие рассчитывается по формуле:

    `u = Kp · e + Ki · ∫e dt − Kd · dT/dt`

    Где:

    - P — пропорциональная составляющая;
    - I — интегральная составляющая;
    - D — дифференциальная составляющая;
    - e — разность между заданной и текущей температурой.

    **3. Внешнее возмущение**

    На втором часу моделирования происходит частичная замена воды.
    Температура в аквариуме изменяется вследствие смешивания
    оставшейся и новой воды.

    **4. Интегральное насыщение**

    Если регулятор долго требует мощность выше максимальной
    мощности нагревателя, интегральная составляющая продолжает
    накапливать ошибку.

    Это может привести к перегреву после достижения заданной
    температуры. Для предотвращения такого эффекта применяются
    методы anti-windup.
    """)

st.caption(
    "Учебная математическая модель. Реальная система также учитывает "
    "распределение температуры, положение датчика и особенности нагревателя."
)
