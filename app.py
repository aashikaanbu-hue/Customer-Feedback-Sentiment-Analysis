
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Page settings
st.set_page_config(
    page_title="Customer Sentiment Analytics",
    page_icon="📊",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    with open("sentiment_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# Load original dataset
@st.cache_data
def load_data():
    df = pd.read_csv("reviews.csv")
    df["sentiment"] = df["sentiment"].str.lower()
    return df

df = load_data()

# Sentiment display settings
sentiment_names = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral"
}

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #174c70;
}
h2, h3 {
    color: #245b7a;
}
.stButton>button {
    background-color: #176b87;
    color: white;
    border-radius: 8px;
    height: 45px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("📊 Customer Sentiment Analytics")
st.write("AI-powered customer feedback analysis using Machine Learning.")
st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    ["Dashboard", "Single Review Analysis", "Bulk Review Analysis"]
)

# Dashboard
if page == "Dashboard":

    st.header("📈 Dashboard Overview")

    counts = df["sentiment"].value_counts()

    total = len(df)
    positive = counts.get("positive", 0)
    negative = counts.get("negative", 0)
    neutral = counts.get("neutral", 0)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", total)
    col2.metric("Positive 😊", positive)
    col3.metric("Negative 😞", negative)
    col4.metric("Neutral 😐", neutral)

    st.subheader("Sentiment Percentages")

    if total > 0:
        col1, col2, col3 = st.columns(3)

        col1.metric("Positive", f"{positive / total * 100:.1f}%")
        col2.metric("Negative", f"{negative / total * 100:.1f}%")
        col3.metric("Neutral", f"{neutral / total * 100:.1f}%")

    st.subheader("Sentiment Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    counts.reindex(
        ["positive", "negative", "neutral"],
        fill_value=0
    ).rename(index=sentiment_names).plot(kind="bar", ax=ax)

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Customer Sentiment Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Original Dataset")

    display_df = df.copy()
    display_df["sentiment"] = display_df["sentiment"].map(
        sentiment_names
    )

    st.dataframe(display_df, width="stretch")


# Single review analysis
elif page == "Single Review Analysis":

    st.header("🔍 Analyse Individual Review")

    review = st.text_area(
        "Enter customer feedback:",
        placeholder="Example: The product quality is excellent!"
    )

    if st.button("Analyse Sentiment"):

        if review.strip():

            prediction = model.predict([review])[0].lower()

            if prediction == "positive":
                st.success("😊 Positive Sentiment")

            elif prediction == "negative":
                st.error("😞 Negative Sentiment")

            elif prediction == "neutral":
                st.info("😐 Neutral Sentiment")

            else:
                st.warning("Unexpected prediction: " + prediction)

        else:
            st.warning("Please enter a review.")


# Bulk review analysis
elif page == "Bulk Review Analysis":

    st.header("📂 Bulk Customer Review Analysis")

    st.write("Upload a CSV file containing a column named 'review'.")

    uploaded_file = st.file_uploader(
        "Upload Customer Reviews CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if "review" not in uploaded_df.columns:

                st.error("CSV must contain a column named 'review'.")

            else:

                uploaded_df = uploaded_df.dropna(
                    subset=["review"]
                ).copy()

                uploaded_df["review"] = (
                    uploaded_df["review"].astype(str)
                )

                if uploaded_df.empty:

                    st.warning("No valid reviews found in the file.")

                elif st.button("Analyse All Reviews"):

                    uploaded_df["sentiment"] = (
                        model.predict(uploaded_df["review"])
                    )

                    uploaded_df["sentiment"] = (
                        uploaded_df["sentiment"].str.lower()
                    )

                    st.success("Analysis completed!")

                    counts = uploaded_df["sentiment"].value_counts()

                    total = len(uploaded_df)

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total", total)
                    col2.metric("Positive", counts.get("positive", 0))
                    col3.metric("Negative", counts.get("negative", 0))
                    col4.metric("Neutral", counts.get("neutral", 0))

                    st.subheader("Analysis Results")

                    display_df = uploaded_df.copy()

                    display_df["sentiment"] = (
                        display_df["sentiment"].map(sentiment_names)
                    )

                    st.dataframe(
                        display_df,
                        width="stretch"
                    )

                    st.subheader("Sentiment Distribution")

                    fig, ax = plt.subplots()

                    counts.reindex(
                        ["positive", "negative", "neutral"],
                        fill_value=0
                    ).rename(index=sentiment_names).plot(
                        kind="bar",
                        ax=ax
                    )

                    ax.set_ylabel("Number of Reviews")
                    ax.set_xlabel("Sentiment")

                    st.pyplot(fig)
                    plt.close(fig)

                    csv = display_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Analysis Report",
                        data=csv,
                        file_name="sentiment_analysis_report.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Unable to process file: {e}")
