"""
app.py - Flight Price Predictor (Milestone 3: polished single page).

Run from the project root with:
    python -m streamlit run app.py
"""

import datetime

import streamlit as st

from app_core import features as F
from app_core import predictor as P

st.set_page_config(
    page_title="Flight Price Predictor",
    page_icon="✈️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .price-label { font-size: 0.85rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.7; }
    .price-value { font-size: 3.4rem; font-weight: 700; line-height: 1.1; color: #38BDF8; margin: 0.25rem 0 0.5rem 0; }
        .price-route { font-size: 1rem; opacity: 0.85; line-height: 1.5; margin-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    """Load the saved model once and reuse it, instead of on every click."""
    return P.load_model()


try:
    model = get_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# ---- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("About this model")
    st.markdown(
        "- **Type:** Random Forest regressor\n"
        "- **Held-out R²:** about 0.737\n"
        "- **Training data:** flights from March to June\n"
        "- **Output:** an estimate, not a quoted fare"
    )
    st.subheader("Good to know")
    st.markdown(
        "- Months outside March to June were never seen in training.\n"
        "- A few airline categories have very little training data.\n"
        "- About half of the training flights had departure time, arrival time and "
        "duration that did not agree, so the model treats them as separate inputs."
    )

# ---- Header --------------------------------------------------------------------
st.title("✈️ Flight Price Predictor")
st.caption(
    "Estimate a ticket price for flights between major Indian cities, using a "
    "Random Forest model trained on historical fares."
)

form_col, result_col = st.columns([3, 2], gap="large")

# ---- Inputs --------------------------------------------------------------------
with form_col:
    with st.container(border=True):
        st.markdown("##### 🧭 Route")
        c1, c2 = st.columns(2)
        with c1:
            source = st.selectbox("From", list(F.SOURCES.keys()), index=2)
        with c2:
            destination = st.selectbox("To", list(F.DESTINATIONS.keys()), index=1)

    with st.container(border=True):
        st.markdown("##### 🛫 Flight")
        c1, c2 = st.columns(2)
        with c1:
            airline = st.selectbox("Airline", F.AIRLINES, index=F.AIRLINES.index("IndiGo"))
        with c2:
            stops = st.selectbox("Stops", list(F.STOPS.keys()))
        additional_info = st.selectbox("Additional info", F.ADDITIONAL_INFO)
        if airline in F.THIN_DATA_AIRLINES:
            st.info("This airline category has very little training data, so treat the estimate with extra caution.")
            
    with st.container(border=True):
        st.markdown("##### 🗓️ Schedule")
        c1, c2 = st.columns(2)
        with c1:
            month = st.selectbox(
                "Month",
                list(F.MONTHS.keys()),
                index=2,
                format_func=lambda m: F.MONTHS[m],
            )
        with c2:
            weekday = st.selectbox("Day of week", F.WEEKDAYS, index=F.WEEKDAYS.index("Friday"))
        if not F.is_trained_month(month):
            st.warning(
                "The model was trained only on flights from March to June. "
                "For other months the estimate is less reliable."
            )

        c1, c2 = st.columns(2)
        with c1:
            dep_time = st.time_input("Departure time", value=datetime.time(8, 0), step=60)
        with c2:
            arr_time = st.time_input("Arrival time", value=datetime.time(11, 0), step=60)

        c1, c2 = st.columns(2)
        with c1:
            hours = st.number_input("Duration: hours", min_value=0, max_value=72, value=3, step=1)
        with c2:
            minutes = st.number_input("Duration: minutes", min_value=0, max_value=59, value=0, step=1)

    predict = st.button("Predict price", type="primary")

# ---- Result --------------------------------------------------------------------
with result_col:
    with st.container(border=True):
        st.markdown("##### 💰 Estimate")

        if not predict:
            st.info("Fill in the details and press **Predict price**.")
        else:
            try:
                duration = F.hours_minutes_to_minutes(int(hours), int(minutes))
                dep_h, dep_m = F.time_obj_to_hour_min(dep_time)
                arr_h, arr_m = F.time_obj_to_hour_min(arr_time)

                inputs = dict(
                    airline=airline,
                    source=source,
                    destination=destination,
                    stops=stops,
                    additional_info=additional_info,
                    month=month,
                    weekday=weekday,
                    duration_minutes=duration,
                    arrival_hour=arr_h,
                    arrival_min=arr_m,
                    dep_hour=dep_h,
                    dep_min=dep_m,
                )
                row = F.build_feature_row(**inputs)
                price = P.predict_price(model, **inputs)
            except ValueError as error:
                st.error(str(error))
            else:
                st.markdown(
                    '<div class="price-label">Estimated price</div>'
                    f'<div class="price-value">₹ {price:,.0f}</div>'
                    f'<div class="price-route">{source} → {destination}<br>'
                    f"{airline} · {stops}<br>"
                    f"{weekday}, {F.MONTHS[month]}</div>",
                    unsafe_allow_html=True,
                )

                if not F.is_trained_month(month):
                    st.caption("⚠️ This month is outside the model's training range (March to June).")
                if airline in F.THIN_DATA_AIRLINES:
                    st.caption("⚠️ Very little training data for this airline category.")

                # Soft check, only a typo catcher: departure + duration should land on the arrival time of day.
                gap = (dep_h * 60 + dep_m + duration - (arr_h * 60 + arr_m)) % 1440
                if min(gap, 1440 - gap) > 10:
                    st.warning(
                        "Departure plus duration doesn't land on this arrival time. "
                        "Double-check your entries."
                    )

                st.caption(
                    "A model estimate, not a quoted fare. On held-out data from the original "
                    "project the model scored an R² of about 0.737, which does not guarantee "
                    "accuracy for any individual flight."
                )
                with st.expander("Inputs sent to the model"):
                    st.json(row)