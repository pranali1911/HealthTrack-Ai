
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime

from src.prediction import predict_top_conditions


# 1. Page configuration

st.set_page_config(
    page_title="HealthTrack AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 2. Custom CSS

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #102f43;
}

[data-testid="stSidebar"] * {
    color: white;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

div.stButton > button[kind="primary"] {
    background-color: #087e78;
    color: white;
    border-color: #087e78;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #06645f;
    border-color: #06645f;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# 3. Session state

if "selected_symptoms" not in st.session_state:
    st.session_state.selected_symptoms = []

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_results" not in st.session_state:
    st.session_state.latest_results = None

if "last_symptoms" not in st.session_state:
    st.session_state.last_symptoms = []


# 4. Callback functions

def clear_selection():
    st.session_state.selected_symptoms = []
    st.session_state.latest_results = None
    st.session_state.last_symptoms = []


def clear_previous_results():
    st.session_state.latest_results = None
    st.session_state.last_symptoms = []


def clear_history():
    st.session_state.prediction_history = []


# 5. Load trained model

BASE_DIR = Path(__file__).resolve().parent

try:
    model_path = BASE_DIR / "models" / "healthtrack_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError("Trained model file not found")

    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    symptoms = model_bundle["symptom_columns"]
    model_name = model_bundle["model_name"]

except Exception:
    st.error(
        "Unable to load the trained model. "
        "Please check the model file and try again."
    )
    st.stop()


# 6. Sidebar

with st.sidebar:

    st.title("🩺 HealthTrack AI")

    st.caption("AI-Powered Symptom Checker")

    st.divider()

    st.subheader("Navigation")

    selected_page = st.radio(
        "Go to",
        [
            "Symptom Checker",
            "Prediction History",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("Model Information")

    st.write(f"**Algorithm:** {model_name}")
    st.write(f"**Available Symptoms:** {len(symptoms)}")
    st.write(
        f"**Saved Predictions:** "
        f"{len(st.session_state.prediction_history)}"
    )

    st.divider()

    st.subheader("Important Notice")

    st.caption(
        "This application is an educational prototype. "
        "It does not provide medical diagnosis."
    )

    st.divider()

    st.caption("HealthTrack AI | 2026")


# 7. Symptom Checker page

if selected_page == "Symptom Checker":

    st.title("Welcome to HealthTrack AI")

    st.caption(
        "Explore possible health conditions based on your symptoms."
    )

    st.divider()

    st.info(
        "Educational prototype only. This application is not "
        "a substitute for professional medical advice or diagnosis."
    )

    st.subheader("🔍 Symptom Selection")

    st.write(
        "Select all symptoms you are currently experiencing."
    )

    # Select symptoms

    selected_symptoms = st.multiselect(
        "Search and select symptoms",
        options=symptoms,
        key="selected_symptoms",
        placeholder="Type here to search symptoms...",
        on_change=clear_previous_results
    )

    # Selection count and clear button

    col1, col2 = st.columns([3, 1])

    with col1:

        st.metric(
            "Selected Symptoms",
            len(selected_symptoms)
        )

    with col2:

        st.write("")

        st.button(
            "↺ Clear Selection",
            on_click=clear_selection,
            width="stretch"
        )

    # Analyze symptoms

    st.write("")

    if st.button(
        "🔎 Analyze Symptoms",
        type="primary",
        width="stretch"
    ):

        if not selected_symptoms:

            st.session_state.latest_results = None
            st.session_state.last_symptoms = []

            st.error(
                "Please enter at least one symptom."
            )

        else:

            try:

                results = predict_top_conditions(
                    model,
                    symptoms,
                    selected_symptoms
                )

                if not results:
                    raise ValueError(
                        "No predictions available"
                    )

                # Save latest results

                st.session_state.latest_results = results

                st.session_state.last_symptoms = (
                    selected_symptoms.copy()
                )

                # Save prediction history

                st.session_state.prediction_history.append({
                    "Date & Time": datetime.now().strftime(
                        "%d-%m-%Y %I:%M %p"
                    ),
                    "Symptoms": ", ".join(selected_symptoms),
                    "Top Prediction": results[0]["Disease"]
                })

            except ValueError as error:

                st.session_state.latest_results = None

                if str(error) in [
                    "Please enter at least one symptom",
                    "Invalid symptom selected"
                ]:
                    st.error(str(error))
                else:
                    st.error(
                        "Unable to predict conditions at this time."
                    )

            except Exception:

                st.session_state.latest_results = None

                st.error(
                    "Unable to predict conditions at this time."
                )

    # Display prediction results

    if st.session_state.latest_results:

        st.divider()

        st.subheader("📊 Analysis Results")

        st.caption(
            "Top 3 model-generated possible conditions"
        )

        st.write("**Symptoms analyzed:**")

        st.write(
            ", ".join(st.session_state.last_symptoms)
        )

        result_columns = st.columns(3)

        for rank, (column, result) in enumerate(
            zip(
                result_columns,
                st.session_state.latest_results
            ),
            start=1
        ):

            disease = result["Disease"]
            confidence = result["Confidence"]

            with column:

                with st.container(border=True):

                    st.caption(f"CONDITION {rank}")

                    st.subheader(disease)

                    st.metric(
                        "Model Score",
                        f"{confidence * 100:.2f}%"
                    )

                    st.progress(confidence)

                    st.caption(
                        "Model-generated score, "
                        "not a medically validated probability."
                    )

        st.warning(
            "These predictions are for educational purposes only. "
            "They are not confirmed medical diagnoses. "
            "Consult a qualified healthcare professional."
        )


# 8. Prediction History page

elif selected_page == "Prediction History":

    st.title("📁 Prediction History")

    st.write(
        "View and download your previously saved predictions."
    )

    st.divider()

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.metric(
            "Total Saved Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            csv_data = history_df.to_csv(index=False)

            st.download_button(
                "⬇️ Download History",
                data=csv_data,
                file_name="healthtrack_prediction_history.csv",
                mime="text/csv",
                width="stretch"
            )

        with col2:

            st.button(
                "🗑 Clear History",
                on_click=clear_history,
                width="stretch"
            )

    else:

        st.info(
            "No prediction history available. "
            "Analyze your symptoms to save predictions."
        )


# 9. About Project page

elif selected_page == "About Project":

    st.title("About HealthTrack AI")

    st.write(
        "HealthTrack AI is a Machine Learning based "
        "symptom checker developed as an educational project."
    )

    st.divider()

    st.subheader("Project Features")

    st.markdown("""
    - Multiple symptom selection
    - Machine Learning based predictions
    - Top 3 possible health conditions
    - Model confidence scores
    - Prediction history
    - CSV download functionality
    - Input validation and error handling
    """)

    st.subheader("Machine Learning Information")

    st.write(f"**Model:** {model_name}")
    st.write(f"**Symptoms:** {len(symptoms)}")

    st.write(
        f"**Disease Classes:** "
        f"{len(model_bundle['disease_classes'])}"
    )

    st.divider()

    st.warning(
        "This project is an educational prototype. "
        "Predictions are not medically verified diagnoses. "
        "Always consult a qualified healthcare professional."
    )

# 10. Footer
st.divider()

st.caption(
    "HealthTrack AI | Machine Learning Project | "
    "For Educational Purposes Only"
)
