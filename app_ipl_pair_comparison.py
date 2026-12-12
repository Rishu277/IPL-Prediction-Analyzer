
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="IPL Prediction Analyzer",
    page_icon="🏏",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL AND ENCODERS
# -----------------------------------

MODEL_DIR = "ipl_model_files"

@st.cache_resource
def load_model_files():

    model = joblib.load(
        os.path.join(MODEL_DIR, "ipl_prediction_model.pkl")
    )

    feature_columns = joblib.load(
        os.path.join(MODEL_DIR, "feature_columns.pkl")
    )

    city_encoder = joblib.load(
        os.path.join(MODEL_DIR, "city_encoder.pkl")
    )

    venue_encoder = joblib.load(
        os.path.join(MODEL_DIR, "venue_encoder.pkl")
    )

    team1_encoder = joblib.load(
        os.path.join(MODEL_DIR, "team1_encoder.pkl")
    )

    team2_encoder = joblib.load(
        os.path.join(MODEL_DIR, "team2_encoder.pkl")
    )

    toss_encoder = joblib.load(
        os.path.join(MODEL_DIR, "toss_encoder.pkl")
    )

    decision_encoder = joblib.load(
        os.path.join(MODEL_DIR, "decision_encoder.pkl")
    )

    winner_encoder = joblib.load(
        os.path.join(MODEL_DIR, "winner_encoder.pkl")
    )

    return (
        model, feature_columns, city_encoder,
        venue_encoder, team1_encoder, team2_encoder,
        toss_encoder, decision_encoder, winner_encoder
    )


try:
    (
        model, feature_columns, city_encoder,
        venue_encoder, team1_encoder, team2_encoder,
        toss_encoder, decision_encoder, winner_encoder
    ) = load_model_files()

    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Unable to load model files: {e}")


# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("🏏 IPL PREDICTION ANALYZER")

st.subheader(
    "AI-Based Indian Premier League Match Winner Prediction"
)

st.markdown("""
Welcome to IPL Prediction Analyzer!

This application uses a trained Machine Learning model
to predict IPL match outcomes using historical match data.
""")

st.divider()


if model_loaded:

    # -----------------------------------
    # SIDEBAR
    # -----------------------------------

    st.sidebar.title("🏏 IPL Analyzer")

    st.sidebar.info(
        "Machine Learning Based Cricket Prediction System"
    )

    st.sidebar.write("Model: Random Forest Classifier")

    st.sidebar.write("Technology: Python, Streamlit, Scikit-learn")


    # -----------------------------------
    # MATCH INPUT SECTION
    # -----------------------------------

    st.header("⚡ Predict IPL Match Winner")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Match Information")

        season = st.number_input(
            "Select IPL Season",
            min_value=2008,
            max_value=2035,
            value=2025,
            step=1
        )

        city = st.selectbox(
            "Select City",
            sorted(city_encoder.classes_)
        )

        venue = st.selectbox(
            "Select Stadium / Venue",
            sorted(venue_encoder.classes_)
        )

    with col2:

        st.subheader("Team Information")

        team1 = st.selectbox(
            "Select Team 1",
            sorted(team1_encoder.classes_)
        )

        team2 = st.selectbox(
            "Select Team 2",
            sorted(team2_encoder.classes_)
        )

        toss_winner = st.selectbox(
            "Select Toss Winner",
            sorted(toss_encoder.classes_)
        )

        toss_decision = st.selectbox(
            "Select Toss Decision",
            sorted(decision_encoder.classes_)
        )


    st.divider()


    # -----------------------------------
    # PREDICTION FUNCTION
    # -----------------------------------

    if st.button(
        "🔮 PREDICT MATCH WINNER",
        use_container_width=True
    ):

        if team1 == team2:

            st.warning("Please select two different teams.")

        elif toss_winner not in [team1, team2]:

            st.warning(
                "Toss winner must be one of the two playing teams."
            )

        else:

            try:

                input_values = {
                    "season": int(season),

                    "city": city_encoder.transform([city])[0],

                    "venue": venue_encoder.transform([venue])[0],

                    "team1": team1_encoder.transform([team1])[0],

                    "team2": team2_encoder.transform([team2])[0],

                    "toss_winner": toss_encoder.transform(
                        [toss_winner]
                    )[0],

                    "toss_decision": decision_encoder.transform(
                        [toss_decision]
                    )[0]
                }

                input_df = pd.DataFrame(
                    [input_values],
                    columns=feature_columns
                )

                prediction = model.predict(input_df)[0]

                predicted_winner = winner_encoder.inverse_transform(
                    [prediction]
                )[0]

                st.success("Prediction Generated Successfully!")

                st.subheader("🏆 Predicted Match Winner")

                st.markdown(
                    f"<h2 style='text-align:center;color:#00C853;'>"
                    f"{predicted_winner}</h2>",
                    unsafe_allow_html=True
                )

                # Compare only the two teams selected for this match.
                # IMPORTANT: the current model is multiclass (trained to predict
                # any historical IPL winner), so these are relative model scores,
                # not independently calibrated real-world win probabilities.
                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(input_df)[0]
                    class_names = winner_encoder.inverse_transform(model.classes_)

                    all_scores_df = pd.DataFrame({
                        "Team": class_names,
                        "Model Score (%)": probabilities * 100
                    })

                    selected_teams_df = all_scores_df[
                        all_scores_df["Team"].isin([team1, team2])
                    ].copy()

                    st.subheader("📊 Selected-Team Prediction Comparison")

                    if len(selected_teams_df) == 2:
                        score_total = selected_teams_df["Model Score (%)"].sum()

                        if score_total > 0:
                            selected_teams_df["Relative Model Score (%)"] = (
                                selected_teams_df["Model Score (%)"] / score_total * 100
                            )
                        else:
                            selected_teams_df["Relative Model Score (%)"] = 0.0

                        selected_teams_df = selected_teams_df[
                            ["Team", "Relative Model Score (%)"]
                        ].sort_values(
                            "Relative Model Score (%)", ascending=False
                        )

                        st.bar_chart(
                            selected_teams_df.set_index("Team")
                        )

                        st.dataframe(
                            selected_teams_df.style.format({
                                "Relative Model Score (%)": "{:.2f}%"
                            }),
                            use_container_width=True
                        )

                        st.caption(
                            "Relative scores are normalized across the two selected teams only. "
                            "They are not calibrated match-winning probabilities."
                        )
                    else:
                        missing_teams = [
                            team for team in [team1, team2]
                            if team not in set(all_scores_df["Team"])
                        ]
                        st.warning(
                            "The trained model does not contain a winner class for: "
                            + ", ".join(missing_teams)
                            + ". Retraining with a consistent team label scheme is needed "
                            "before a two-team comparison can be displayed."
                        )

                    if predicted_winner not in [team1, team2]:
                        st.warning(
                            f"The current multiclass model predicted {predicted_winner}, "
                            "which is not one of the two selected teams. This indicates "
                            "that the model should be redesigned and retrained as a "
                            "two-team match outcome classifier before being used as a "
                            "match winner predictor."
                        )

                st.caption(
                    "Predictions are based on historical IPL match data "
                    "and are not guarantees of actual match results."
                )

            except Exception as e:

                st.error(f"Prediction Error: {e}")


    # -----------------------------------
    # MODEL INFORMATION
    # -----------------------------------

    st.divider()

    st.header("📌 About the Machine Learning Model")

    info1, info2, info3 = st.columns(3)

    info1.metric("Algorithm", "Random Forest")

    info2.metric("Number of Features", len(feature_columns))

    info3.metric("Prediction Type", "Classification")

    st.markdown("""
    **Project:** IPL Prediction Analyzer

    **Purpose:** Predicting IPL match winners using historical match data.

    **Developed using:** Python, Pandas, Scikit-learn and Streamlit.
    """)

else:

    st.error(
        "Model could not be loaded. Please check the model folder."
    )
