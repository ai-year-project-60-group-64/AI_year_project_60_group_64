"""Запуск из корня проекта: python -m streamlit run ML/ML_Mironova/app_new.py."""
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import json
import pickle
import os
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

MODEL_PATH = Path(__file__).with_name("depression_model_new.pkl")


def load_model(path=MODEL_PATH):
    with Path(path).open("rb") as file:
        bundle = pickle.load(file)
    if not bundle.get("use_region_index"):
        raise ValueError("Для сервиса нужна модель с региональным индексом.")
    return bundle


def prepare_answers(answers, bundle):
    """Проверим значения и применим подготовку, обученную в ноутбуке."""
    role = answers.get("Profession")
    if role not in ("Student", "Working"):
        raise ValueError("Выберите род занятий.")
    age = answers.get("Age")
    if age is None or isinstance(age, bool) or not float(age).is_integer():
        raise ValueError("Укажите возраст целым числом.")
    age = int(age)
    if not 18 <= age <= 65:
        raise ValueError("Расчёт доступен для возраста от 18 до 65 лет.")
    if role == "Student" and age > 34:
        raise ValueError("Для учащихся расчёт доступен в возрасте от 18 до 34 лет.")
    region = answers.get("Region")
    if region not in bundle["russia_region_index"]:
        raise ValueError("Выберите регион из доступного списка.")

    row = {column: answers.get(column) for column in bundle["feature_columns"]}
    row["Age"] = age
    inactive = bundle["work_columns"] if role == "Student" else bundle["study_columns"]
    active = bundle["study_columns"] if role == "Student" else bundle["work_columns"]
    for column in inactive:
        row[column] = 0.0
    for column in active + ["Financial Stress"]:
        value = row.get(column)
        if value is None or isinstance(value, bool) or float(value) not in (1, 2, 3, 4, 5):
            raise ValueError("Ответьте на все вопросы со шкалой от 1 до 5.")
        row[column] = float(value)
    hours = row.get("Work/Study Hours")
    if hours is None or isinstance(hours, bool) or not np.isfinite(float(hours)) or not 0 <= float(hours) <= 12:
        raise ValueError("Укажите продолжительность занятий от 0 до 12 часов в день.")
    row["Work/Study Hours"] = float(hours)
    for column, categories in zip(bundle["categorical_columns"], bundle["encoder"].categories_):
        if row.get(column) not in categories:
            raise ValueError("Выберите ответ в каждом поле анкеты.")

    frame = pd.DataFrame([row], columns=bundle["feature_columns"])
    numbers = frame[bundle["numeric_columns"]].fillna(bundle["medians"])
    numbers = bundle["scaler"].transform(numbers)
    categories = bundle["encoder"].transform(frame[bundle["categorical_columns"]])
    index = float(bundle["russia_region_index"][region])
    index_frame = pd.DataFrame({"Region_index": [index]})
    scaled_index = bundle["region_scaler"].transform(index_frame)
    ready = np.hstack([numbers, categories, scaled_index])
    return ready, row, index


def predict_answers(answers, bundle):
    ready, row, index = prepare_answers(answers, bundle)
    positive_column = list(bundle["model"].classes_).index(bundle["positive_class"])
    probability = float(bundle["model"].predict_proba(ready)[0, positive_column])
    low, high = bundle["region_train_range"]
    return {
        "probability": probability,
        "features": row,
        "region": answers["Region"],
        "region_index": index,
        "region_within_train_range": low <= index <= high,
    }


st.set_page_config(page_title="Самочувствие · учебная модель", page_icon="🌿", layout="centered")

st.markdown("""
<style>
:root {color-scheme: light;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:#fff; color:#243748;}
[data-testid="stAppDeployButton"] {display:none;}
.block-container {max-width:1000px; padding-top:4rem; padding-bottom:3rem;}
h1,h2,h3,p,label,[data-testid="stMarkdownContainer"] {color:#243748;}
h1 {font-size:2.35rem !important; letter-spacing:-.045em; font-weight:700 !important;}
h2 {font-size:1.45rem !important; letter-spacing:-.02em;}
[data-testid="stCaptionContainer"] p {color:#617183 !important;}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input {color:#243748 !important; background:#fff !important;}
[data-baseweb="select"]>div {background:#fff !important; color:#243748 !important; border-color:#d6e0e9 !important;}
[data-baseweb="popover"], [role="listbox"], [role="option"] {background:#fff !important; color:#243748 !important;}
[data-baseweb="input"], [data-baseweb="base-input"] {background:#fff !important;}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-color:#e1e8ef; border-radius:18px;}
.stButton>button,.stDownloadButton>button {border-radius:11px; min-height:2.85rem; font-weight:600;}
button[kind="primary"] {background:#365f9d; color:#fff !important; border:1px solid #365f9d;}
button[kind="primary"] p {color:#fff !important;}
button[kind="secondary"],.stDownloadButton>button {background:#fff; color:#243748; border:1px solid #d6e0e9;}
[data-testid="stForm"] {border:0; padding:0;}
.steps {display:flex; gap:12px; margin:22px 0 30px;}
.step {flex:1; padding:12px 14px; border-radius:12px; background:#f2f5f9; color:#617183; font-size:14px;}
.step.active {background:#eaf0fa; color:#365f9d; font-weight:600;}
.eyebrow {font-size:12px; text-transform:uppercase; letter-spacing:.14em; color:#617183; margin-bottom:10px;}
.result-card {padding:28px; border-radius:20px; background:#eef4fc; border:1px solid #dbe6f5; margin:16px 0;}
.result-number {font-size:64px; line-height:1.15; font-weight:700; letter-spacing:-.055em; color:#365f9d;}
.result-label {font-size:16px; color:#36536f; margin-top:8px;}
.footer-note {margin-top:24px; font-size:12px; color:#758394;}
@media (max-width:640px) {.steps {gap:5px;} .step {padding:9px 7px;font-size:12px;} h1 {font-size:1.9rem !important;} .result-number {font-size:52px;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_cached_model(model_path, modified_at, file_size):
    return load_model(model_path)


def get_model():
    model_file = MODEL_PATH.stat()
    return load_cached_model(str(MODEL_PATH), model_file.st_mtime_ns, model_file.st_size)


def region_labels(bundle):
    names = {}
    for region in bundle["russia_region_index"]:
        label = region.replace("Республика Татарстан (Татарстан)", "Республика Татарстан")
        label = label.replace("Республика Адыгея (Адыгея)", "Республика Адыгея")
        label = label.replace("Чувашская Республика - Чувашия", "Чувашская Республика")
        names[label] = region
    return dict(sorted(names.items(), key=lambda item: (item[0] not in ("Москва", "Санкт-Петербург"), item[0])))


def save_response(result, response_id):
    """Сохраним только разрешённые поля. ФИО в функцию не передаётся."""
    path = Path(os.environ.get("DEPRESSION_RESPONSES_PATH", Path(__file__).parent / "service_data" / "answers.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**result["features"], "Region": result["region"], "Region_index": result["region_index"]}
    with sqlite3.connect(path, timeout=10) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, answers_json TEXT NOT NULL, probability REAL NOT NULL, consent_version TEXT NOT NULL)")
        connection.execute(
            "INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?, ?)",
            (response_id, datetime.now(timezone.utc).isoformat(), json.dumps(record, ensure_ascii=False), result["probability"], "1")
        )


def reset_questionnaire():
    for key in list(st.session_state):
        del st.session_state[key]
    st.session_state.step = 1


def answer_summary(profile, answers):
    role = profile["role"]
    return {
        "Возраст": f"{profile['age']} лет",
        "Занятость": role,
        "Пол": profile["gender"],
        "Регион": profile["region_label"],
        "Образование": answers["education"],
        "Учебная нагрузка" if role == "Учусь" else "Рабочая нагрузка": pressure_labels[answers["pressure"]],
        "Удовлетворённость учёбой" if role == "Учусь" else "Удовлетворённость работой": satisfaction_labels[answers["satisfaction"]],
        "Часов учёбы в день" if role == "Учусь" else "Часов работы в день": str(answers["hours"]),
        "Сон": answers["sleep"],
        "Питание": answers["diet"],
        "Финансовое напряжение": financial_labels[answers["financial"]],
        "Мысли о самоубийстве когда-либо": answers["thoughts"],
        "Семейная история психических расстройств": answers["family"],
    }


def report_html(profile, answers, result):
    full_name = " ".join(profile[key] for key in ("last_name", "first_name", "patronymic") if profile[key])
    rows = "".join(f"<tr><td>{escape(key)}</td><td>{escape(value)}</td></tr>" for key, value in answer_summary(profile, answers).items())
    probability = f"{result['probability'] * 100:.1f}".replace(".", ",")
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Результат анкеты</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#243748;background:white;max-width:800px;margin:48px auto;padding:0 24px}}h1{{font-size:30px}}.result{{background:#eef4fc;border-radius:18px;padding:24px;margin:24px 0}}strong{{font-size:46px;color:#365f9d}}table{{width:100%;border-collapse:collapse}}td{{padding:10px;border-bottom:1px solid #e3e9ef;vertical-align:top}}td:first-child{{width:55%;color:#617183}}.note{{font-size:14px;color:#617183}}@media print{{body{{margin:0}}}}</style>
<h1>Результат учебной модели</h1><p>{escape(full_name)}</p><p class="note">{datetime.now(ZoneInfo('Europe/Moscow')).strftime('%d.%m.%Y %H:%M')}</p>
<div class="result"><strong>{probability}%</strong><p>Оценка вероятности метки депрессии в рамках учебной модели.</p></div>
<p>Результат не является диагнозом. Модель обучена на анкетном датасете. Качество на российских анкетах ещё не измерялось.</p>
<h2>Ответы анкеты</h2><table>{rows}</table><p class="note">Регион учитывается через относительный экономический индекс. ФИО не используется моделью.</p></html>'''


try:
    bundle = get_model()
except (OSError, ValueError, KeyError, EOFError):
    st.error("Не удалось загрузить модель. Проверьте наличие depression_model_new.pkl рядом с app_new.py.")
    st.stop()

regions = region_labels(bundle)
pressure_labels = {1: "Почти не беспокоит", 2: "Немного", 3: "Умеренно", 4: "Сильно", 5: "Очень сильно"}
financial_labels = {1: "Почти не беспокоят", 2: "Немного", 3: "Умеренно", 4: "Сильно", 5: "Очень сильно"}
gender = st.session_state.get("profile", {}).get("gender")
ending = "довольна" if gender == "Женский" else "доволен"
satisfaction_labels = {1: f"Совсем не {ending}", 2: f"Скорее не{ending}", 3: f"Отчасти {ending}", 4: ending.capitalize(), 5: f"Полностью {ending}"}
sleep_options = {"Меньше 5 часов": "Less than 5 hours", "5–6 часов": "5-6 hours", "7–8 часов": "7-8 hours", "Больше 8 часов": "More than 8 hours", "Другой режим": "Others"}
diet_options = {"В основном сбалансированно": "Healthy", "По-разному": "Moderate", "Чаще несбалансированно": "Unhealthy", "Другой вариант": "Others"}
education_options = ["Среднее общее", "Бакалавриат/специалитет", "Магистратура", "Ординатура", "Учёная степень", "Другое"]

if "step" not in st.session_state:
    st.session_state.step = 1
step = st.session_state.step
st.title("Анкетирование")
st.caption("Ответьте на вопросы и получите оценку учебной модели. Обычно это занимает несколько минут.")
st.markdown('<div class="steps">' + ''.join(f'<div class="step {"active" if step == i else ""}">{i}. {label}</div>' for i, label in enumerate(["О вас", "Анкета", "Результат"], 1)) + '</div>', unsafe_allow_html=True)


def option_index(options, value):
    values = list(options)
    return values.index(value) if value in values else None



def collect_answers():
    return {name: st.session_state.get("q_" + name) for name in (
        "education", "pressure", "satisfaction", "hours", "sleep", "diet", "financial", "thoughts", "family"
    )}


def profile_next():
    old = st.session_state.get("profile", {})
    last = st.session_state.get("last_name", "").strip()
    first = st.session_state.get("first_name", "").strip()
    role = st.session_state.get("role")
    age = st.session_state.get("age")
    sex = st.session_state.get("gender")
    region = st.session_state.get("region")
    errors = []
    if not last: errors.append("Введите фамилию.")
    if not first: errors.append("Введите имя.")
    if role is None: errors.append("Выберите род занятий.")
    if age is None: errors.append("Введите возраст.")
    if role == "Учусь" and age is not None and age > 34: errors.append("Для учащихся доступен диапазон от 18 до 34 лет.")
    if sex is None: errors.append("Выберите пол.")
    if region is None: errors.append("Выберите регион проживания.")
    st.session_state.errors = errors
    if errors:
        return
    if old.get("role") != role:
        st.session_state.answers = {}
    st.session_state.profile = {
        "last_name": last, "first_name": first,
        "patronymic": st.session_state.get("patronymic", "").strip(),
        "role": role, "age": int(age), "gender": sex,
        "region_label": region, "region": regions[region],
        "consent": st.session_state.get("consent", False)
    }
    st.session_state.step = 2


def answers_back():
    st.session_state.answers = collect_answers()
    st.session_state.errors = []
    st.session_state.step = 1


def calculate_result():
    profile = st.session_state.profile
    answers = collect_answers()
    st.session_state.answers = answers
    required = {"education": "Выберите образовательную ступень.", "pressure": "Оцените нагрузку.", "satisfaction": "Оцените удовлетворённость.", "hours": "Укажите количество часов занятий.", "sleep": "Укажите продолжительность сна.", "diet": "Выберите вариант питания.", "financial": "Оцените финансовое напряжение.", "thoughts": "Ответьте на вопрос о мыслях о самоубийстве.", "family": "Ответьте на вопрос о семейной истории."}
    st.session_state.errors = [message for key, message in required.items() if answers[key] is None]
    if st.session_state.errors:
        return
    studying = profile["role"] == "Учусь"
    payload = {
        "Age": profile["age"], "Profession": "Student" if studying else "Working",
        "Gender": "Female" if profile["gender"] == "Женский" else "Male",
        "Region": profile["region"], "Education": answers["education"],
        "Academic Pressure": answers["pressure"] if studying else 0,
        "Work Pressure": 0 if studying else answers["pressure"],
        "Study Satisfaction": answers["satisfaction"] if studying else 0,
        "Job Satisfaction": 0 if studying else answers["satisfaction"],
        "Work/Study Hours": answers["hours"], "Financial Stress": answers["financial"],
        "Sleep Duration": sleep_options[answers["sleep"]], "Dietary Habits": diet_options[answers["diet"]],
        "Have you ever had suicidal thoughts ?": "Yes" if answers["thoughts"] == "Да" else "No",
        "Family History of Mental Illness": "Yes" if answers["family"] == "Да" else "No"
    }
    try:
        result = predict_answers(payload, get_model())
    except ValueError as error:
        st.session_state.errors = [str(error)]
        return
    result["saved"] = False
    if profile["consent"]:
        try:
            save_response(result, str(uuid4()))
            result["saved"] = True
        except (OSError, sqlite3.Error):
            result["save_failed"] = True
    st.session_state.result = result
    st.session_state.step = 3


def edit_answers():
    st.session_state.errors = []
    st.session_state.step = 2


if step == 1:
    profile = st.session_state.get("profile", {})
    st.subheader("Давайте познакомимся")
    st.caption("ФИО нужно только для обращения и вашего отчёта. В данные для анализа оно не попадёт.")
    with st.container(border=True):
        a, b, c = st.columns(3)
        last = a.text_input("Фамилия", value=profile.get("last_name", ""), max_chars=100, key="last_name")
        first = b.text_input("Имя", value=profile.get("first_name", ""), max_chars=100, key="first_name")
        patronymic = c.text_input("Отчество", value=profile.get("patronymic", ""), max_chars=100, placeholder="Если есть", key="patronymic")
        a, b = st.columns(2)
        role = a.selectbox("Чем вы сейчас занимаетесь?", ["Учусь", "Работаю"], index=option_index(["Учусь", "Работаю"], profile.get("role")), placeholder="Выберите занятие", key="role")
        age = b.number_input("Возраст", min_value=18, max_value=65, value=profile.get("age"), step=1, placeholder="От 18 до 65 лет", key="age")
        if role == "Учусь":
            st.caption("Для учащихся расчёт доступен в возрасте от 18 до 34 лет.")
            if age is not None and age > 34:
                st.warning("В обучающих данных представлены учащиеся 18–34 лет. Для вашего возраста данных недостаточно, поэтому расчёт для учащихся пока недоступен.")
        elif role == "Работаю":
            st.caption("Для работающих расчёт доступен в возрасте от 18 до 65 лет.")
        a, b = st.columns([1, 2])
        sex = a.selectbox("Пол", ["Женский", "Мужской"], index=option_index(["Женский", "Мужской"], profile.get("gender")), placeholder="Выберите пол", key="gender")
        region = b.selectbox("В каком регионе вы сейчас живёте?", list(regions), index=option_index(regions, profile.get("region_label")), placeholder="Начните вводить название региона", key="region")
    consent = st.checkbox("Я согласен(на) на сохранение ответов анкеты без ФИО для дальнейшего анализа и совершенствования учебной модели.", value=profile.get("consent", False), key="consent")
    st.caption("Согласие добровольное. Получить результат можно и без сохранения ответов.")
    st.button("Перейти к вопросам", type="primary", width="stretch", on_click=profile_next)
    for error in st.session_state.get("errors", []):
        st.error(error)

elif step == 2:
    profile = st.session_state.profile
    previous = st.session_state.get("answers", {})
    studying = profile["role"] == "Учусь"
    activity = "учёбой" if studying else "работой"
    st.subheader("Как проходит ваш обычный день?")
    st.caption("Ориентируйтесь на свой привычный режим и ощущения.")
    with st.form("questionnaire"):
        with st.container(border=True):
            education = st.selectbox("Укажите образовательную ступень", education_options, index=option_index(education_options, previous.get("education")), placeholder="Выберите ступень", key="q_education", help="Для учащихся выберите текущую программу, для работающих — полученный уровень образования.")
            pressure = st.selectbox(f"Насколько вас беспокоит {'учебная' if studying else 'рабочая'} нагрузка?", list(pressure_labels), index=option_index(pressure_labels, previous.get("pressure")), format_func=lambda x: f"{x} · {pressure_labels[x]}", placeholder="Выберите ответ", key="q_pressure")
            satisfaction = st.selectbox(f"Насколько вы довольны {activity}?", list(satisfaction_labels), index=option_index(satisfaction_labels, previous.get("satisfaction")), format_func=lambda x: f"{x} · {satisfaction_labels[x]}", placeholder="Выберите ответ", key="q_satisfaction")
            hours = st.number_input(f"Сколько часов в день обычно занимает {'учёба' if studying else 'работа'}?", min_value=0, max_value=12, value=previous.get("hours"), step=1, placeholder="От 0 до 12 часов", key="q_hours")
        with st.container(border=True):
            sleep = st.selectbox("Сколько вы обычно спите за ночь?", list(sleep_options), index=option_index(sleep_options, previous.get("sleep")), placeholder="Выберите продолжительность сна", key="q_sleep")
            diet = st.selectbox("Как вы обычно питаетесь?", list(diet_options), index=option_index(diet_options, previous.get("diet")), placeholder="Выберите вариант", key="q_diet")
            financial = st.selectbox("Насколько вас беспокоят расходы, долги или нехватка денег?", list(financial_labels), index=option_index(financial_labels, previous.get("financial")), format_func=lambda x: f"{x} · {financial_labels[x]}", placeholder="Выберите ответ", key="q_financial")
        with st.container(border=True):
            thoughts = st.selectbox("Возникали ли у вас когда-либо мысли о самоубийстве?", ["Нет", "Да"], index=option_index(["Нет", "Да"], previous.get("thoughts")), placeholder="Выберите ответ", key="q_thoughts")
            family = st.selectbox("Известны ли вам случаи психических расстройств у близких родственников?", ["Нет", "Да"], index=option_index(["Нет", "Да"], previous.get("family")), placeholder="Выберите ответ", key="q_family")
        back, submit = st.columns([1, 2])
        back.form_submit_button("Назад", width="stretch", on_click=answers_back)
        submit.form_submit_button("Получить результат", type="primary", width="stretch", on_click=calculate_result)
    for error in st.session_state.get("errors", []):
        st.error(error)

else:
    profile = st.session_state.profile
    answers = st.session_state.answers
    result = st.session_state.result
    st.subheader("Ваш результат")
    st.write(f"{profile['first_name']}, учебная модель рассчитала следующую вероятность.")
    value = f"{result['probability'] * 100:.1f}".replace(".", ",")
    st.markdown(f'<div class="result-card"><div class="result-number">{value}%</div><div class="result-label">Оценка вероятности депрессии по ответам анкеты</div></div>', unsafe_allow_html=True)
    st.info("Это результат учебной модели, а не диагноз. Он не подтверждает и не исключает депрессию. Качество модели на российских анкетах ещё не измерялось.")
    if not result["region_within_train_range"]:
        st.caption("Экономический показатель Москвы немного выходит за диапазон обучающих значений. Поэтому результат требует дополнительной осторожности при интерпретации.")
    st.download_button("Скачать отчёт", data=report_html(profile, answers, result).encode("utf-8"), file_name="rezultat_ankety.html", mime="text/html", width="stretch", on_click="ignore")
    with st.expander("Посмотреть ответы анкеты"):
        summary = answer_summary(profile, answers)
        st.dataframe(pd.DataFrame(summary.items(), columns=["Вопрос", "Ваш ответ"]), hide_index=True, width="stretch")
    with st.expander("Как получена оценка"):
        st.write("Модель рассматривает ответы вместе. Она учитывает возраст, занятость, нагрузку, удовлетворённость учёбой или работой, сон, питание и другие ответы. Логистическая регрессия преобразует их сочетание в вероятность от 0 до 100%. ФИО в расчёте не участвует.")
        st.write("Регион добавляет экономический контекст. Его индекс равен ВРП на человека в регионе, делённому на общероссийский показатель. Значение 1 соответствует среднему уровню, 1,2 означает на 20% выше, а 0,8 на 20% ниже. Это характеристика экономики региона, а не личного дохода.")

        probability_column, region_column = st.columns(2)
        with plt.rc_context({"font.size": 10, "text.color": "#243748", "axes.labelcolor": "#243748", "xtick.color": "#617183", "ytick.color": "#243748", "figure.facecolor": "white", "axes.facecolor": "white"}):
            with probability_column:
                st.markdown("**Оценка на шкале вероятности**")
                fig, ax = plt.subplots(figsize=(4.8, 2.6))
                percent = result["probability"] * 100
                ax.barh([0], [100], color="#eaf0fa", height=0.28)
                ax.barh([0], [percent], color="#4C72B0", height=0.28)
                ax.scatter([percent], [0], color="#365f9d", s=55, zorder=3)
                ax.set_xlim(0, 100)
                ax.set_ylim(-0.6, 0.6)
                ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
                ax.set_yticks([])
                ax.set_xlabel("Вероятность по модели")
                for spine in ax.spines.values():
                    spine.set_visible(False)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.caption("Полоса показывает тот же результат, что и число выше. Это не шкала тяжести состояния.")
            with region_column:
                st.markdown("**Экономический контекст региона**")
                fig, ax = plt.subplots(figsize=(4.8, 2.6))
                index = result["region_index"]
                bars = ax.barh(["Среднее по РФ", "Ваш регион"], [1, index], color=["#9DBBE0", "#4C72B0"], height=0.45)
                ax.set_xlim(0, max(1, index) * 1.3)
                ax.set_xlabel("Относительный экономический индекс")
                for bar, number in zip(bars, [1, index]):
                    ax.text(bar.get_width() + max(1, index) * 0.03, bar.get_y() + bar.get_height() / 2, f"{number:.2f}".replace(".", ","), va="center")
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(axis="y", length=0)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.caption("Положение региона учитывается вместе с ответами. Более высокий индекс сам по себе не означает более высокую или низкую вероятность депрессии.")
    if result.get("saved"):
        st.caption("По вашему согласию ответы сохранены для анализа без ФИО.")
    elif result.get("save_failed"):
        st.warning("Результат рассчитан, но сохранить ответы для анализа не удалось. Отчёт можно скачать.")
    else:
        st.caption("Ответы не сохраняются для дальнейшего анализа, поскольку согласие не выбрано.")
    edit, home = st.columns(2)
    edit.button("Изменить ответы", width="stretch", on_click=edit_answers)
    home.button("На главную · новая анкета", on_click=reset_questionnaire, width="stretch")

