from datetime import date
from pathlib import Path

import holidays
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "01_Veri"
MODEL_PATH = ROOT_DIR / "03_Model" / "model.joblib"
WHO_LIMIT = 15.0
PM25_COLOR_SCALE = [
    [0.0, "#4ade80"],
    [0.349, "#4ade80"],
    [0.35, "#facc15"],
    [0.499, "#facc15"],
    [0.50, "#dc2626"],
    [1.0, "#dc2626"],
]
PM25_COLOR_CAPTION = (
    "Renk Ölçeği Dayanağı: Geçiş merkezi (Sarı), DSÖ 24 saatlik sınır değeri olan "
    "15,0 µg/m³ seviyesine sabitlenmiştir (< 12 µg/m³ Yeşil: temiz dilim; "
    "~15 µg/m³ Sarı: sınır geçişi; > 20 µg/m³ Kırmızı: belirgin sınır aşımı)."
)
WEEKDAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
MONTHS = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
CITY_CODES = {
    "Mersin": "Mersin",
    "Adana": "Adana",
    "İstanbul": "Istanbul",
    "Ankara": "Ankara",
}
WIND_LABELS = {
    "Batı / Günbatısı": "Gunbatisi (Bati)",
    "Güney / Kıble": "Kible (Guney)",
    "Lodos / Güneybatı": "Lodos (Guneybati)",
    "Kuzeybatı / Karayel": "Karayel (Kuzeybati)",
    "Güneydoğu / Keşişleme": "Kesisleme (Guneydogu)",
    "Doğu / Gündoğusu": "Gundogusu (Dogu)",
    "Kuzey / Yıldız": "Yildiz (Kuzey)",
    "Poyraz / Kuzeydoğu": "Poyraz (Kuzeydogu)",
}
SEASON_BY_MONTH = {
    12: "Kis", 1: "Kis", 2: "Kis",
    3: "Ilkbahar", 4: "Ilkbahar", 5: "Ilkbahar",
    6: "Yaz", 7: "Yaz", 8: "Yaz",
    9: "Sonbahar", 10: "Sonbahar", 11: "Sonbahar",
}

st.set_page_config(
    page_title="G11 | Hava Kalitesi Erken Uyarı",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp { background: #f6f8fb; }
    [data-testid="stSidebar"] { background: #ffffff; }
    .block-container { max-width: 1500px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #172b4d; letter-spacing: -0.02em; }
    [data-testid="stMetric"] { padding: 0.25rem 0; }
    [data-testid="stMetricLabel"] { min-height: 3.2em; }
    [data-testid="stMetricLabel"] p { white-space: normal !important; overflow-wrap: anywhere; line-height: 1.2; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
        font-size: clamp(1.2rem, 2vw, 1.6rem) !important;
        line-height: 1.1 !important;
        white-space: nowrap;
    }
    [data-testid="stVerticalBlock"][class*="st-key-kpi-card-"] {
        height: 100%;
        background: #ffffff;
        border: 1px solid #e2e8f0 !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        transition: all 0.25s ease-in-out;
    }
    [data-testid="stVerticalBlock"][class*="st-key-kpi-card-"]:hover {
        transform: translateY(-4px) scale(1.03);
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.12);
        border-color: #2563eb !important;
        cursor: pointer;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_daily_data():
    frame = pd.read_csv(DATA_DIR / "gunluk_hazir_veri.csv")
    frame["tarih"] = pd.to_datetime(frame["tarih"], errors="coerce")
    return frame.dropna(subset=["tarih"]).copy()


@st.cache_data
def load_hourly_data():
    frame = pd.read_csv(DATA_DIR / "ham_hava_verisi.csv")
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame["pm2_5"] = pd.to_numeric(frame["pm2_5"], errors="coerce")
    frame["wind_direction_10m"] = pd.to_numeric(
        frame["wind_direction_10m"], errors="coerce"
    )
    return frame.dropna(subset=["time"]).copy()


@st.cache_data
def load_station_data():
    raw = pd.read_excel(DATA_DIR / "mersin_istasyon.xlsx")
    station = raw.iloc[1:, [0, 2]].copy()
    station.columns = ["tarih", "istasyon_pm25"]
    station["tarih"] = pd.to_datetime(station["tarih"], errors="coerce")
    station["istasyon_pm25"] = pd.to_numeric(
        station["istasyon_pm25"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )
    return station.dropna(subset=["tarih", "istasyon_pm25"]).copy()


def bounded_value(row, column, minimum, maximum):
    value = pd.to_numeric(row.get(column, minimum), errors="coerce")
    if pd.isna(value):
        value = minimum
    return float(min(max(float(value), minimum), maximum))


def build_wind_summary(hourly):
    mersin = hourly[
        (hourly["sehir"] == "Mersin")
        & hourly["pm2_5"].notna()
        & hourly["wind_direction_10m"].notna()
    ].copy()
    lodos_delta = ((mersin["wind_direction_10m"] - 225 + 180) % 360) - 180
    poyraz_delta = ((mersin["wind_direction_10m"] - 45 + 180) % 360) - 180
    mersin["ruzgar_grubu"] = "Diğer"
    mersin.loc[lodos_delta.abs() <= 22.5, "ruzgar_grubu"] = "Lodos / Güneybatı"
    mersin.loc[poyraz_delta.abs() <= 22.5, "ruzgar_grubu"] = "Poyraz / Kuzeydoğu"
    wind_order = ["Lodos / Güneybatı", "Poyraz / Kuzeydoğu"]
    summary = (
        mersin[mersin["ruzgar_grubu"].isin(wind_order)]
        .groupby("ruzgar_grubu")["pm2_5"]
        .agg(gözlem_saati="count", ortalama_pm25="mean", medyan_pm25="median")
        .reindex(wind_order)
    )
    return summary


def build_holiday_summary(daily):
    comparable = daily[
        (daily["hafta_sonu"] == 0)
        & daily["resmi_tatil"].isin([0, 1])
    ].dropna(subset=["pm25_ort", "no2_ort"]).copy()
    comparable["gun_tipi"] = comparable["resmi_tatil"].map(
        {0: "Normal İş Günü", 1: "Resmi Tatil (hafta içi)"}
    )
    group_order = ["Normal İş Günü", "Resmi Tatil (hafta içi)"]
    summary = (
        comparable.groupby("gun_tipi")
        .agg(
            gözlem_günü=("pm25_ort", "size"),
            ortalama_pm25=("pm25_ort", "mean"),
            ortalama_no2=("no2_ort", "mean"),
        )
        .reindex(group_order)
    )
    return summary


paket = load_model_bundle()
daily_df = load_daily_data()
hourly_df = load_hourly_data()
classifier = paket["siniflandirma_modeli"]
regressor = paket["regresyon_modeli"]
features = paket["ozellikler"]
decision_threshold = float(paket["karar_esigi"])
threshold_percent = decision_threshold * 100

if daily_df.empty:
    st.error("Günlük hava kalitesi verisi yüklenemedi.")
    st.stop()

with st.sidebar:
    st.title("Kontrol Paneli")
    st.caption("Ertesi gün için şehir bazlı karar destek paneli")
    selected_city_label = st.selectbox("İl Seçimi", list(CITY_CODES))
    selected_city = CITY_CODES[selected_city_label]
    city_data = daily_df[daily_df["sehir"] == selected_city].sort_values("tarih")
    if city_data.empty:
        st.error(f"{selected_city_label} için günlük kayıt bulunamadı.")
        st.stop()

    latest_record = city_data.iloc[-1]
    latest_date = latest_record["tarih"].date()
    simulation_mode = st.radio(
        "Simülasyon Modu",
        [
            "Geçmiş Tarih Seç (Takvim)",
            "Hava Tahmini Girerek Senaryo Hesapla",
        ],
    )

    if simulation_mode == "Geçmiş Tarih Seç (Takvim)":
        available_dates = sorted(city_data["tarih"].dt.date.unique())
        selected_date = st.date_input(
            "Gözlem Tarihi",
            value=latest_date,
            min_value=available_dates[0],
            max_value=available_dates[-1],
            help="Seçilen il için gerçek kaydı bulunan bir günü seçin.",
        )
        selected_rows = city_data[city_data["tarih"].dt.date == selected_date]
        if selected_rows.empty:
            st.error("Bu il için seçilen tarihte gözlem yok. Lütfen başka bir tarih seçin.")
            st.stop()
        selected_record = selected_rows.iloc[-1]
        input_date = selected_date
        with st.container(border=True):
            st.markdown("#### Seçilen Günün Gerçek Gözlemleri")
            st.caption(f"{selected_city_label} · {selected_date:%d.%m.%Y}")
            st.write(
                f"PM2.5: **{selected_record['pm25_ort']:.1f} µg/m³** · "
                f"PM10: **{selected_record['pm10_ort']:.1f} µg/m³** · "
                f"NO2: **{selected_record['no2_ort']:.1f} µg/m³**"
            )
    else:
        selected_record = latest_record
        input_date = date.today()
        st.caption(
            f"Varsayılan değerler son kayıttan alınır: "
            f"{selected_city_label}, {latest_date:%d.%m.%Y}."
        )
        pm25_mean = st.number_input(
            "Bugünkü PM2.5 (µg/m³)",
            min_value=0.0,
            max_value=250.0,
            value=bounded_value(latest_record, "pm25_ort", 0.0, 250.0),
            step=0.5,
        )
        pm25_max = st.number_input(
            "Maksimum PM2.5 (µg/m³)",
            min_value=pm25_mean,
            max_value=300.0,
            value=max(
                pm25_mean,
                bounded_value(latest_record, "pm25_max", 0.0, 300.0),
            ),
            step=1.0,
        )
        pm10_mean = st.number_input(
            "PM10 (µg/m³)",
            min_value=0.0,
            max_value=300.0,
            value=bounded_value(latest_record, "pm10_ort", 0.0, 300.0),
            step=1.0,
        )
        no2_mean = st.number_input(
            "NO2 (µg/m³)",
            min_value=0.0,
            max_value=150.0,
            value=bounded_value(latest_record, "no2_ort", 0.0, 150.0),
            step=0.5,
        )
        temperature = st.number_input(
            "Sıcaklık (°C)",
            min_value=-20.0,
            max_value=50.0,
            value=bounded_value(latest_record, "sicaklik_ort", -20.0, 50.0),
            step=0.5,
        )
        humidity = st.number_input(
            "Nem (%)",
            min_value=0.0,
            max_value=100.0,
            value=bounded_value(latest_record, "nem_ort", 0.0, 100.0),
            step=1.0,
        )
        wind_speed = st.number_input(
            "Rüzgar Hızı (km/sa)",
            min_value=0.0,
            max_value=100.0,
            value=bounded_value(latest_record, "ruzgar_hizi_ort", 0.0, 100.0),
            step=0.5,
        )
        precipitation = st.number_input(
            "Yağış (mm)",
            min_value=0.0,
            max_value=300.0,
            value=bounded_value(latest_record, "yagis_toplam", 0.0, 300.0),
            step=0.5,
        )
        wind_value_to_label = {value: label for label, value in WIND_LABELS.items()}
        default_wind_label = wind_value_to_label.get(
            latest_record["ruzgar_yonu_ad"], list(WIND_LABELS)[0]
        )
        wind_direction_label = st.selectbox(
            "Hakim Rüzgar Yönü",
            list(WIND_LABELS),
            index=list(WIND_LABELS).index(default_wind_label),
        )

    with st.container(border=True):
        st.markdown("#### Model Özeti")
        st.markdown(f"**Sınıflandırma:** {paket['siniflandirma_model_adi']}")
        st.markdown(f"**Recall öncelikli karar eşiği:** %{threshold_percent:.0f} ({decision_threshold:.2f})")
        st.markdown(f"**Regresyon MAE:** {paket['regresyon_mae']:.2f} µg/m³")

input_values = selected_record[features].to_dict()
if simulation_mode == "Hava Tahmini Girerek Senaryo Hesapla":
    input_values.update(
        {
            "sehir": selected_city,
            "pm25_ort": pm25_mean,
            "pm25_max": pm25_max,
            "pm10_ort": pm10_mean,
            "pm10_max": pm10_mean * 1.4,
            "no2_ort": no2_mean,
            "sicaklik_ort": temperature,
            "sicaklik_max": temperature + 4.0,
            "nem_ort": humidity,
            "yagis_toplam": precipitation,
            "ruzgar_hizi_ort": wind_speed,
            "ruzgar_hizi_max": wind_speed * 1.5,
            "ruzgar_yonu_ad": WIND_LABELS[wind_direction_label],
            "haftanin_gunu": input_date.weekday(),
            "hafta_sonu": int(input_date.weekday() >= 5),
            "ay": input_date.month,
            "mevsim": SEASON_BY_MONTH[input_date.month],
            "resmi_tatil": int(
                input_date in holidays.Turkey(years=[input_date.year])
            ),
        }
    )
model_input = pd.DataFrame([input_values], columns=features)
exceedance_probability = float(classifier.predict_proba(model_input)[0, 1] * 100)
predicted_pm25 = float(regressor.predict(model_input)[0])

if exceedance_probability < 20:
    risk_level = "YEŞİL · Düşük"
    risk_short = "YEŞİL"
    risk_color = "#16803c"
    risk_message = "Düşük Risk"
    risk_action = "Rutin hava kalitesi izleme devam eder; ek belediye müdahalesi gerekmez."
elif exceedance_probability < threshold_percent:
    risk_level = "SARI · Orta"
    risk_short = "SARI"
    risk_color = "#b7791f"
    risk_message = "Orta Risk / Ön Uyarı"
    risk_action = (
        "Belediye çevre birimi ve toplu taşıma birimleri hazırlık aşamasına geçer; "
        "ana arterlerde sulama ve toz kontrolü planlanır."
    )
else:
    risk_level = "KIRMIZI · Yüksek"
    risk_short = "KIRMIZI"
    risk_color = "#c53030"
    risk_message = "Yüksek Risk / Alarm"
    risk_action = (
        "Acil belediye operasyon planı devreye alınır: toplu taşıma sefer artışı/teşviki, "
        "şantiye ve sanayi emisyon denetimi, gece yol yıkama ve toz bastırma çalışması."
    )

st.title("Şehirlerde Hava Kalitesi Erken Uyarı Sistemi")
st.markdown(
    f"### Ertesi gün için erken uyarı · {selected_city_label}"
    f"\nSeçilen girdi: **{input_date:%d.%m.%Y}** · "
    f"{'geçmiş gözlem' if simulation_mode == 'Geçmiş Tarih Seç (Takvim)' else 'senaryo'}"
)

st.subheader("📊 Temel Performans Göstergeleri (KPI)")
kpi_columns = st.columns(4, gap="small")
kpi_values = [
    (
        "Yarın PM2.5 (µg/m³)",
        f"{predicted_pm25:.1f}",
        f"{predicted_pm25 - WHO_LIMIT:+.1f}",
        "inverse",
        f"DSÖ {WHO_LIMIT:.1f} µg/m³ sınırına göre fark",
    ),
    ("Aşım olasılığı", f"{exceedance_probability:.0f}%", None, "normal", None),
    ("DSÖ sınırı (µg/m³)", f"{WHO_LIMIT:.1f}", None, "normal", "24 saatlik referans sınırı"),
    ("Aktif Risk Seviyesi", risk_short, None, "normal", risk_level),
]
for column, (label, value, delta, delta_color, help_text) in zip(kpi_columns, kpi_values):
    with column:
        with st.container(
            border=True,
            height="stretch",
            key=f"kpi-card-{label}",
        ):
            st.metric(label, value, delta, delta_color=delta_color, help=help_text)

gauge_column, operation_column = st.columns([0.9, 1.1], gap="large")
with gauge_column:
    with st.container(border=True):
        st.subheader("Ertesi Gün Risk Göstergesi")
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=exceedance_probability,
                number={"suffix": "%", "font": {"size": 38}},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar": {"color": risk_color, "thickness": 0.28},
                    "steps": [
                        {"range": [0, 20], "color": "#dcfce7"},
                        {"range": [20, threshold_percent], "color": "#fef3c7"},
                        {"range": [threshold_percent, 100], "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "#7f1d1d", "width": 4},
                        "thickness": 0.8,
                        "value": threshold_percent,
                    },
                },
                title={"text": f"Aşım olasılığı · karar eşiği %{threshold_percent:.0f}"},
            )
        )
        gauge.update_layout(
            height=300,
            margin={"l": 22, "r": 22, "t": 70, "b": 15},
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#172b4d", "family": "sans-serif"},
        )
        st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})

with operation_column:
    with st.container(border=True):
        st.subheader("Erken Uyarı & Belediye Operasyonu")
        if risk_level.startswith("YEŞİL"):
            st.success(f"**{risk_message}**")
        elif risk_level.startswith("SARI"):
            st.warning(f"**{risk_message}**")
        else:
            st.error(f"**{risk_message}**")
        st.write(risk_action)
        st.caption(
            f"Risk seviyesi sınır aşım olasılığına göre belirlenir. "
            f"Alarm eşiği: %{threshold_percent:.0f}."
        )

st.caption(
    "Bilgilendirme Notu: Kullanılan Open-Meteo verileri atmosferik model tahminidir, "
    "resmi istasyon ölçümü değildir. Bu panel karar destek amaçlıdır ve "
    "tıbbi/sağlık önerisi sunmaz."
)

tab_calendar, tab_findings, tab_policy = st.tabs(
    [
        "📅 Takvim Isı Haritası & Şehir Kıyaslaması",
        "🌬️ Özgün Sorular (Lodos/Poyraz & Bayram)",
        "🏛️ Yönetim Politikası, İstasyon Farkı & Model",
    ]
)

with tab_calendar:
    st.subheader(f"{selected_city_label} · Tarihsel PM2.5")
    available_years = sorted(city_data["tarih"].dt.year.unique().tolist())
    default_year = input_date.year if input_date.year in available_years else available_years[-1]
    calendar_year = st.selectbox(
        "Takvim yılı",
        available_years,
        index=available_years.index(default_year),
    )
    city_year = city_data[city_data["tarih"].dt.year == calendar_year].copy()
    city_year["ay"] = city_year["tarih"].dt.month
    city_year["gun"] = city_year["tarih"].dt.day
    calendar_values = (
        city_year.pivot_table(
            index="gun",
            columns="ay",
            values="pm25_ort",
            aggfunc="mean",
        )
        .reindex(index=range(1, 32), columns=range(1, 13))
    )
    calendar_heatmap = go.Figure(
        go.Heatmap(
            x=MONTHS,
            y=list(range(1, 32)),
            z=calendar_values.to_numpy(),
            colorscale=PM25_COLOR_SCALE,
            zmin=5.0,
            zmax=25.0,
            xgap=1,
            ygap=1,
            colorbar={
                "title": "PM2.5 (µg/m³)",
                "tickvals": [5, 12, 15, 20, 25],
                "ticktext": ["5", "12", "15 · DSÖ", "20", "25"],
            },
            hovertemplate="%{x} %{y}<br>PM2.5: %{z:.1f} µg/m³<extra></extra>",
        )
    )
    calendar_heatmap.update_layout(
        title=f"{calendar_year} · Ay ve Gün Bazında Günlük PM2.5",
        xaxis_title="Ay",
        yaxis_title="Ayın Günü",
        yaxis={"autorange": "reversed"},
        template="plotly_white",
        height=600,
    )
    st.plotly_chart(calendar_heatmap, width="stretch")
    st.caption(PM25_COLOR_CAPTION)
    st.caption(
        "Not: <12 µg/m³ yeşil bandı bu panelin görsel dilimidir; resmi EPA AQI "
        "kategori eşiği olarak yorumlanmamalıdır."
    )
    st.caption("Boş hücreler ilgili ay-gün için veri bulunmadığını gösterir.")

    city_hourly_year = hourly_df[
        (hourly_df["sehir"] == selected_city)
        & (hourly_df["time"].dt.year == calendar_year)
    ].copy()
    city_hourly_year["hafta_gunu"] = city_hourly_year["time"].dt.day_of_week
    city_hourly_year["saat"] = city_hourly_year["time"].dt.hour
    weekday_hour_means = (
        city_hourly_year.groupby(["hafta_gunu", "saat"])["pm2_5"]
        .mean()
        .unstack("saat")
        .reindex(index=range(7), columns=range(24))
    )
    hourly_heatmap = go.Figure(
        go.Heatmap(
            x=list(range(24)),
            y=WEEKDAYS,
            z=weekday_hour_means.to_numpy(),
            colorscale=PM25_COLOR_SCALE,
            zmin=5.0,
            zmax=25.0,
            xgap=1,
            ygap=1,
            colorbar={
                "title": "PM2.5 (µg/m³)",
                "tickvals": [5, 12, 15, 20, 25],
                "ticktext": ["5", "12", "15 · DSÖ", "20", "25"],
            },
            hovertemplate="%{y} · %{x}:00<br>PM2.5: %{z:.1f} µg/m³<extra></extra>",
        )
    )
    hourly_heatmap.update_layout(
        title=f"{calendar_year} · Gün × Saat PM2.5 Isı Haritası",
        xaxis_title="Günün Saati",
        yaxis_title="Haftanın Günü",
        xaxis={"tickmode": "array", "tickvals": list(range(24))},
        yaxis={"categoryorder": "array", "categoryarray": WEEKDAYS},
        template="plotly_white",
        height=420,
    )
    st.plotly_chart(hourly_heatmap, width="stretch")
    st.caption(PM25_COLOR_CAPTION)
    st.caption(
        "Not: <12 µg/m³ yeşil bandı bu panelin görsel dilimidir; resmi EPA AQI "
        "kategori eşiği olarak yorumlanmamalıdır."
    )

    city_options = list(CITY_CODES)
    default_cities = [selected_city_label]
    if "Mersin" not in default_cities:
        default_cities.append("Mersin")
    selected_trend_cities = st.multiselect(
        "Tarihsel trend için şehirleri seçin",
        city_options,
        default=default_cities,
    )
    if selected_trend_cities:
        selected_codes = [CITY_CODES[name] for name in selected_trend_cities]
        trend_data = daily_df[daily_df["sehir"].isin(selected_codes)].copy()
        trend_data["Şehir"] = trend_data["sehir"].map(
            {code: label for label, code in CITY_CODES.items()}
        )
        trend = px.line(
            trend_data,
            x="tarih",
            y="pm25_ort",
            color="Şehir",
            title="Şehirlere Göre Günlük PM2.5 Tarihsel Trendi",
            labels={
                "tarih": "Tarih",
                "pm25_ort": "PM2.5 (µg/m³)",
                "Şehir": "İl",
            },
            template="plotly_white",
        )
        trend.add_hline(
            y=WHO_LIMIT,
            line_dash="dash",
            line_color="#c53030",
            annotation_text=f"DSÖ sınırı ({WHO_LIMIT:.0f} µg/m³)",
        )
        st.plotly_chart(trend, width="stretch")
    else:
        st.info("Trend grafiği için en az bir şehir seçin.")

with tab_findings:
    st.subheader("Mersin · Lodos ve Poyraz")
    wind_summary = build_wind_summary(hourly_df)
    wind_display = wind_summary.rename(
        columns={
            "gözlem_saati": "Gözlem saati",
            "ortalama_pm25": "PM2.5 ortalaması",
            "medyan_pm25": "PM2.5 medyanı",
        }
    )
    st.dataframe(wind_display.round(2), width="stretch")
    wind_chart = px.bar(
        wind_summary.reset_index(),
        x="ruzgar_grubu",
        y="ortalama_pm25",
        text="ortalama_pm25",
        color="ruzgar_grubu",
        color_discrete_map={
            "Lodos / Güneybatı": "#d95f02",
            "Poyraz / Kuzeydoğu": "#1b9e77",
        },
        title="Mersin'de Rüzgar Yönüne Göre Ortalama PM2.5",
        labels={
            "ruzgar_grubu": "Hakim rüzgar yönü (±22,5°)",
            "ortalama_pm25": "PM2.5 (µg/m³)",
        },
        template="plotly_white",
    )
    wind_chart.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(wind_chart, width="stretch")
    lodos_mean = wind_summary.loc["Lodos / Güneybatı", "ortalama_pm25"]
    poyraz_mean = wind_summary.loc["Poyraz / Kuzeydoğu", "ortalama_pm25"]
    st.info(
        f"Her iki yönde PM2.5 ortalaması yaklaşık **{lodos_mean:.2f} µg/m³** "
        f"(Lodos) ve **{poyraz_mean:.2f} µg/m³** (Poyraz). Proje bulgusu, "
        "kirlilikte rüzgar yönünden çok rüzgar hızının düşmesinin belirleyici "
        "olduğuna işaret eder; bu gözlemsel karşılaştırma tek başına nedensellik kanıtlamaz."
    )

    st.divider()
    st.subheader("Resmi Tatil / Bayram ve Normal İş Günü")
    holiday_summary = build_holiday_summary(daily_df)
    holiday_display = holiday_summary.rename(
        columns={
            "gözlem_günü": "Şehir-gün kaydı",
            "ortalama_pm25": "PM2.5 ortalaması",
            "ortalama_no2": "NO2 ortalaması",
        }
    )
    st.dataframe(holiday_display.round(2), width="stretch")
    holiday_chart = go.Figure()
    holiday_order = ["Normal İş Günü", "Resmi Tatil (hafta içi)"]
    holiday_colors = ["#4c78a8", "#f58518"]
    for metric, label in [
        ("ortalama_pm25", "PM2.5"),
        ("ortalama_no2", "NO2 (trafik göstergesi)"),
    ]:
        holiday_chart.add_trace(
            go.Bar(
                name=label,
                x=holiday_order,
                y=holiday_summary.loc[holiday_order, metric],
                text=[f"{value:.2f}" for value in holiday_summary.loc[holiday_order, metric]],
                textposition="outside",
            )
        )
    holiday_chart.update_layout(
        barmode="group",
        title="Hafta İçi Resmi Tatiller ve Normal İş Günleri",
        xaxis_title="Gün tipi",
        yaxis_title="Ortalama (µg/m³)",
        template="plotly_white",
    )
    st.plotly_chart(holiday_chart, width="stretch")
    st.info(
        "Hafta içi resmi tatillerde NO2 **21,37'den 19,90 µg/m³'e**, "
        "PM2.5 ise **18,75'ten 17,29 µg/m³'e** düşmektedir. Bu fark trafik "
        "azalmasıyla uyumludur; gözlemsel veriler tek başına nedenselliği kanıtlamaz. "
        "Hafta sonları, iş günü karşılaştırmasını karıştırmaması için dışarıda bırakılmıştır."
    )

with tab_policy:
    st.subheader("Yönetime Cevap · Sayısal Karar Matrisi")
    policy = pd.DataFrame(
        [
            {
                "Seviye": "YEŞİL · Düşük",
                "Aşım olasılığı": "< %20",
                "Tetiklenecek işlem": "Rutin izleme; ek belediye müdahalesi gerekmez.",
            },
            {
                "Seviye": "SARI · Orta / Ön Uyarı",
                "Aşım olasılığı": f"%20 – < %{threshold_percent:.0f}",
                "Tetiklenecek işlem": (
                    "Çevre ve toplu taşıma birimleri hazırlık yapar; ana arterlerde "
                    "sulama ve toz kontrolü planlanır."
                ),
            },
            {
                "Seviye": "KIRMIZI · Yüksek / Alarm",
                "Aşım olasılığı": f"≥ %{threshold_percent:.0f}",
                "Tetiklenecek işlem": (
                    "Acil belediye planı: toplu taşıma sefer artışı/teşviki, şantiye "
                    "ve sanayi emisyon denetimi, gece yol yıkama ve toz bastırma."
                ),
            },
        ]
    )
    st.dataframe(policy, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Etik ve Veri Doğrulama")
    station_data = load_station_data()
    mersin_daily = daily_df.loc[
        daily_df["sehir"] == "Mersin", ["tarih", "pm25_ort"]
    ].copy()
    station_comparison = mersin_daily.merge(station_data, on="tarih", how="inner")
    station_r = station_comparison["pm25_ort"].corr(
        station_comparison["istasyon_pm25"]
    )
    station_mae = (
        station_comparison["pm25_ort"] - station_comparison["istasyon_pm25"]
    ).abs().mean()
    station_columns = st.columns(4, gap="medium")
    station_metrics = [
        ("Eşleşen gün", f"{len(station_comparison)}"),
        ("Open-Meteo PM2.5 ort.", f"{station_comparison['pm25_ort'].mean():.2f} µg/m³"),
        ("İstasyon PM2.5 ort.", f"{station_comparison['istasyon_pm25'].mean():.2f} µg/m³"),
        ("Pearson r / MAE", f"{station_r:.3f} / {station_mae:.2f} µg/m³"),
    ]
    for column, (label, value) in zip(station_columns, station_metrics):
        with column:
            with st.container(border=True):
                st.metric(label, value)
    st.markdown(
        "Karşılaştırma, [Mersin - Akdeniz istasyonunun "
        "sim.csb.gov.tr](https://sim.csb.gov.tr) verileri ile Open-Meteo günlük "
        "model tahminlerini eşleşen tarihlerde karşılaştırır. Kaynak dosya: "
        "`01_Veri/mersin_istasyon.xlsx`."
    )
    if not station_comparison.empty:
        validation_chart = go.Figure()
        validation_chart.add_trace(
            go.Scatter(
                x=station_comparison["istasyon_pm25"],
                y=station_comparison["pm25_ort"],
                mode="markers",
                name="Eşleşen günlük ölçümler",
                marker={"color": "#2b6cb0", "opacity": 0.7},
                hovertemplate=(
                    "İstasyon: %{x:.1f} µg/m³<br>"
                    "Open-Meteo: %{y:.1f} µg/m³<extra></extra>"
                ),
            )
        )
        axis_min = min(
            station_comparison["istasyon_pm25"].min(),
            station_comparison["pm25_ort"].min(),
        )
        axis_max = max(
            station_comparison["istasyon_pm25"].max(),
            station_comparison["pm25_ort"].max(),
        )
        validation_chart.add_trace(
            go.Scatter(
                x=[axis_min, axis_max],
                y=[axis_min, axis_max],
                mode="lines",
                name="1:1 referans çizgisi",
                line={"color": "#c53030", "dash": "dash"},
            )
        )
        validation_chart.update_layout(
            title="Open-Meteo Model Tahmini ve İstasyon Ölçümü",
            xaxis_title="Mersin istasyon PM2.5 (µg/m³)",
            yaxis_title="Open-Meteo PM2.5 (µg/m³)",
            template="plotly_white",
        )
        st.plotly_chart(validation_chart, width="stretch")
    st.warning(
        "Open-Meteo atmosferik model/reanalysis verisidir; resmi istasyon ölçümü "
        "değildir. Korelasyon ve hata ölçüleri, kaynaklar arasındaki farkı görünür "
        "kılmak için sunulur."
    )

    st.divider()
    st.subheader("Model Performansı ve Recall Öncelikli Eşik")
    st.caption(
        f"Seçilen sınıflandırma modeli: **{paket['siniflandirma_model_adi']}** · "
        f"karar eşiği: **%{threshold_percent:.0f} ({decision_threshold:.2f})** · "
        f"Regresyon MAE: **{paket['regresyon_mae']:.2f} µg/m³**."
    )
    st.dataframe(paket["performans_tablosu"], width="stretch", hide_index=True)
    threshold_comparison = pd.DataFrame(
        [
            {"Eşik": 0.50, "Recall": 0.7415, "Precision": 0.6728, "F1-Score": 0.7055, "Kaçırılan kirli gün (FN)": 38},
            {"Eşik": 0.40, "Recall": 0.8231, "Precision": 0.5990, "F1-Score": 0.6934, "Kaçırılan kirli gün (FN)": 26},
            {"Eşik": 0.35, "Recall": 0.8844, "Precision": 0.5727, "F1-Score": 0.6952, "Kaçırılan kirli gün (FN)": 17},
            {"Eşik": 0.30, "Recall": 0.9184, "Precision": 0.5466, "F1-Score": 0.6853, "Kaçırılan kirli gün (FN)": 12},
        ]
    )
    st.dataframe(threshold_comparison, width="stretch", hide_index=True)
    st.info(
        "Test kümesinde %35 eşiği, varsayılan %50 eşiğine kıyasla Recall'ı "
        "%74,15'ten %88,44'e çıkarmış ve kaçırılan kirli gün sayısını 38'den 17'ye "
        "indirmiştir. Kamu sağlığı karar desteğinde kirli günü kaçırma maliyetini "
        "azaltmak için %35 eşiği tercih edilmiştir; Precision düşüşü daha fazla "
        "yanlış alarm anlamına gelebilir."
    )