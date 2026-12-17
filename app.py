import os
from datetime import datetime
from typing import List

import holidays
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

st.set_page_config(page_title="Rozliczanie Grafiku", layout="wide")


def get_secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


# --- Proste logowanie hasłem ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    st.title("Logowanie")
    with st.form("login_form"):
        pwd = st.text_input("Podaj hasło dostępu", type="password")
        submitted = st.form_submit_button("Wejdź")
    if submitted:
        if pwd == get_secret("APP_PASSWORD", "1234"):
            st.session_state["logged_in"] = True
            st.rerun()
        else:
            st.error("Złe hasło")
    st.stop()


# --- Schemat JSON wymuszany na AI ---
class Shift(BaseModel):
    data: str = Field(description="Data zmiany w formacie YYYY-MM-DD")
    kierowca: str = Field(description="Imię kierowcy dopasowane do listy znanych kierowców")
    zmiana: str = Field(description="Godziny z tabeli, np. 11-22, 16-22, 11-23/4")
    godziny: float = Field(description="Liczba godzin (dla sobotnich 23/4 licz koniec o 23:00)")
    do_sprawdzenia: bool = Field(
        description="True, jeśli wpis jest nieczytelny, podzielony na 2 osoby (np. Kasia/Filip) lub budzi wątpliwości"
    )
    uwagi: str = Field(default="", description="Krótka uwaga, np. 'Zmiana dzielona, podzielono po równo'")


class ScheduleData(BaseModel):
    zmiany: List[Shift]


def analyze_schedule(image: Image.Image, api_key: str, year: int, drivers: List[str]) -> List[dict]:
    client = genai.Client(api_key=api_key)
    drivers_str = ", ".join(drivers)

    prompt = f"""
    Przeanalizuj zdjęcie odręcznie wypełnionego grafiku pracy kierowców dla roku {year}.
    Zwróć wszystkie obsadzone zmiany jako listę obiektów JSON.

    ZASADY:
    1. Znani kierowcy: {drivers_str}. Dopasowuj pismo odręczne do tych imion (unikaj literówek).
    2. W kolumnie sobotniej zapisy "11-23/4", "15-23/4", "18-23/4" ZAWSZE licz jako koniec o 23:00 (czyli odpowiednio 12, 8 i 5 godzin).
    3. Jeśli w jednej komórce są dwie osoby oddzielone ukośnikiem (np. "Kasia / Filip"), dodaj DWA osobne wpisy, podziel godziny po połowie, ustaw `do_sprawdzenia: true` i wpisz w uwagach "Zmiana dzielona".
    4. Puste komórki oraz znaki zapytania ("?") ignoruj.
    5. Daty na kartce mają format DD.MM — zamień je na YYYY-MM-DD używając roku {year}.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[image, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ScheduleData,
            temperature=0.1,
        ),
    )
    parsed = ScheduleData.model_validate_json(response.text)
    return [s.model_dump() for s in parsed.zmiany]


def calculate_payouts(df: pd.DataFrame, year: int, rate_week: float, rate_weekend: float, holiday_bonus: float):
    pl_holidays = holidays.Poland(years=year)

    rows = []
    for _, row in df.iterrows():
        try:
            dt = datetime.strptime(str(row["data"]).strip(), "%Y-%m-%d").date()
        except ValueError:
            continue

        is_weekend = dt.weekday() >= 5  # 5 = sobota, 6 = niedziela
        is_holiday = dt in pl_holidays
        base_rate = rate_weekend if is_weekend else rate_week
        final_rate = base_rate + (holiday_bonus if is_holiday else 0.0)
        hours = float(row["godziny"])

        rows.append(
            {
                "data": str(dt),
                "dzień": ["Pn", "Wt", "Śr", "Cz", "Pt", "Sb", "Nd"][dt.weekday()],
                "kierowca": str(row["kierowca"]).strip(),
                "godziny": hours,
                "weekend": is_weekend,
                "święto": is_holiday,
                "stawka": final_rate,
                "kwota": round(hours * final_rate, 2),
            }
        )

    calc_df = pd.DataFrame(rows)
    if calc_df.empty:
        return calc_df, pd.DataFrame()

    summary = (
        calc_df.groupby("kierowca")
        .apply(
            lambda g: pd.Series(
                {
                    "Godz. tydzień": g.loc[~g["weekend"] & ~g["święto"], "godziny"].sum(),
                    "Godz. weekend": g.loc[g["weekend"] & ~g["święto"], "godziny"].sum(),
                    "Godz. święto": g.loc[g["święto"], "godziny"].sum(),
                    "Łącznie godz.": g["godziny"].sum(),
                    "Wypłata (zł)": round(g["kwota"].sum(), 2),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .sort_values("Wypłata (zł)", ascending=False)
    )
    return calc_df, summary


# --- INTERFEJS (GUI) ---
st.title("Rozliczanie grafiku kierowców")

with st.sidebar:
    st.header("Ustawienia")
    api_key = get_secret("GEMINI_API_KEY", "")
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password")
    year = st.number_input("Rok grafiku", min_value=2024, max_value=2030, value=2026)

    st.subheader("Stawki (zł/h)")
    rate_week = st.number_input("Tydzień (Pn–Pt)", value=26.0, step=1.0)
    rate_weekend = st.number_input("Weekend (Sb–Nd)", value=24.0, step=1.0)
    holiday_bonus = st.number_input("Dodatek świąteczny (+)", value=10.0, step=1.0)

    drivers_input = st.text_area(
        "Lista kierowców (po przecinku)",
        value="Kasia, Oliwier, Ustym, Misza, Filip, Ala, Dawid, Mikołaj",
    )
    drivers_list = [d.strip() for d in drivers_input.split(",") if d.strip()]

uploaded_file = st.file_uploader("Wrzuć zdjęcie grafiku", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    col_img, col_act = st.columns([1, 2])
    with col_img:
        st.image(image, caption="Podgląd grafiku", use_container_width=True)

    with col_act:
        if st.button("Analizuj grafik", type="primary", use_container_width=True):
            if not api_key:
                st.error("Wklej klucz Gemini API w panelu po lewej.")
            else:
                with st.spinner("Odczytywanie grafiku..."):
                    try:
                        shifts = analyze_schedule(image, api_key, year, drivers_list)
                        st.session_state["shifts_df"] = pd.DataFrame(shifts)
                    except Exception as e:
                        st.error(f"Błąd podczas odczytu: {e}")

if "shifts_df" in st.session_state:
    st.divider()
    st.subheader("1. Odczytane zmiany (możesz kliknąć i poprawić)")
    st.caption("Wiersze z zaznaczonym 'do_sprawdzenia' wymagają rzutu okiem (np. zmiany dzielone).")

    edited_df = st.data_editor(
        st.session_state["shifts_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
    )

    calc_df, summary_df = calculate_payouts(edited_df, year, rate_week, rate_weekend, holiday_bonus)

    if not summary_df.empty:
        st.subheader("2. Podsumowanie wypłat")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        total_hours = summary_df["Łącznie godz."].sum()
        total_payout = summary_df["Wypłata (zł)"].sum()
        c1, c2 = st.columns(2)
        c1.metric("Suma godzin", f"{total_hours:.1f} h")
        c2.metric("Suma wypłat", f"{total_payout:,.2f} zł")

        csv = summary_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("Pobierz podsumowanie (CSV / Excel)", csv, "wyplaty.csv", "text/csv")
