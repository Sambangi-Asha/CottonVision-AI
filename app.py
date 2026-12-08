from pathlib import Path
from io import BytesIO
import json
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.predict import predict_image, SPECIES, COLORS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="CottonVision AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background-color: #f4f8f3;
    color: #183b24;
}
[data-testid="stSidebar"] {
    background-color: #e4efe3;
}
[data-testid="stSidebar"] * {
    color: #183b24;
}
h1, h2, h3 {
    color: #14532d !important;
}
[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #d4e4d3;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #166534;
}
.stButton > button {
    background-color: #166534;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
    padding: 10px;
}
.stButton > button:hover {
    background-color: #15803d;
    color: white;
}
.hero {
    background: linear-gradient(120deg, #14532d, #16a34a);
    color: white;
    padding: 36px;
    border-radius: 18px;
    margin-bottom: 24px;
}
.hero h1 {
    color: white !important;
}
.species-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
    border: 1px solid #d4e4d3;
}

.hero h1, .hero h2, .hero h3, .hero p {
    color: #FFFFFF !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #475569 !important;
}

[data-testid="stMetricValue"] * {
    color: #166534 !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #DCFCE7 !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #14532D !important;
}

[data-testid="stHeader"] {
    background-color: #F4F8F3 !important;
}

[data-testid="stHeader"] * {
    color: #14532D !important;
}

.species-card p, .species-card b, .species-card small {
    color: #183B24 !important;
}

</style>
""", unsafe_allow_html=True)

metadata_path = RESULTS / "model_metadata.json"

with open(metadata_path, encoding="utf-8") as file:
    metadata = json.load(file)

metrics = metadata["validation_metrics"]

st.sidebar.title("🌱 CottonVision AI")
st.sidebar.caption("AI-powered agricultural intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Species Detection",
        "Model Performance",
        "Species Guide",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("YOLO11n Architecture")
st.sidebar.caption("Experimental internship project")
st.sidebar.caption("Developed by Sambangi Asha Jyothi")


def show_metrics():
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Precision",
        f"{metrics['metrics/precision(B)']:.2%}"
    )

    c2.metric(
        "Recall",
        f"{metrics['metrics/recall(B)']:.2%}"
    )

    c3.metric(
        "mAP@50",
        f"{metrics['metrics/mAP50(B)']:.2%}"
    )

    c4.metric(
        "mAP@50-95",
        f"{metrics['metrics/mAP50-95(B)']:.2%}"
    )


# HOME PAGE

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>CottonVision AI</h1>
        <h3 style="color:white !important;">
        Intelligent Cotton Species Detection
        </h3>
        <p>
        Combining computer vision and deep learning
        for agricultural image analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Architecture", "YOLO11n")
    c2.metric("Cotton Species", "4")
    c3.metric("Training Epochs", "100")
    c4.metric("Image Size", "640 x 640")

    st.subheader("About CottonVision AI")

    st.write("""
    CottonVision AI is an experimental deep learning
    application designed to detect and classify cotton
    species from uploaded images using object detection.
    """)

    st.subheader("System Workflow")

    st.graphviz_chart("""
    digraph {
        rankdir=LR;
        node [shape=box, style="rounded,filled",
              fillcolor="#dcfce7", color="#166534"];

        A [label="Image Upload"];
        B [label="Image Preprocessing"];
        C [label="YOLO11n Detection"];
        D [label="NMS Filtering"];
        E [label="Species Predictions"];

        A -> B -> C -> D -> E;
    }
    """)

    st.subheader("Historical Model Performance")
    show_metrics()

    st.caption(
        "Metrics recovered from the original training checkpoint."
    )

    st.subheader("Potential Applications")

    a, b, c = st.columns(3)

    with a:
        st.markdown("### Precision Agriculture")
        st.write("AI-assisted crop image analysis.")

    with b:
        st.markdown("### Species Identification")
        st.write("Experimental identification of cotton species.")

    with c:
        st.markdown("### Agricultural Research")
        st.write("Exploration of computer vision in agriculture.")


# SPECIES DETECTION PAGE

elif page == "Species Detection":

    st.title("Cotton Species Detection")

    st.write(
        "Upload a cotton image to generate species predictions."
    )

    uploaded = st.file_uploader(
        "Upload Cotton Image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    if uploaded is not None:

        try:
            image = ImageOps.exif_transpose(
                Image.open(uploaded)
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                width=450
            )

            if st.button("Detect Cotton Species"):

                with st.spinner("Analyzing cotton image..."):

                    result = predict_image(
                        image,
                        confidence=confidence
                    )

                st.session_state["prediction"] = result
                st.session_state["prediction_key"] = (
                    uploaded.getvalue(), confidence
                )

            current_key = (
                uploaded.getvalue(), confidence
            )

            if (
                "prediction" in st.session_state
                and st.session_state.get(
                    "prediction_key"
                ) == current_key
            ):

                result = st.session_state["prediction"]

                st.divider()
                st.subheader("Detection Results")

                left, right = st.columns(2)

                with left:
                    st.image(
                        image,
                        caption="Original Image",
                        width="stretch"
                    )

                with right:
                    st.image(
                        result["annotated_image"],
                        caption="AI Prediction",
                        width="stretch"
                    )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Detected Objects",
                    result["total_objects"]
                )

                c2.metric(
                    "Predicted Species",
                    len(result["species_counts"])
                )

                detections = result["detections"]

                average = (
                    sum(d["confidence"] for d in detections)
                    / len(detections)
                    if detections else 0
                )

                c3.metric(
                    "Mean Confidence",
                    f"{average:.2f}%"
                )

                if detections:

                    st.subheader("Individual Predictions")

                    df = pd.DataFrame(detections)

                    df = df.rename(columns={
                        "species": "Predicted Species",
                        "confidence": "Confidence (%)",
                        "bounding_box": "Bounding Box"
                    })

                    st.dataframe(
                        df,
                        width="stretch",
                        hide_index=True
                    )

                    st.subheader("Species Distribution")

                    counts = pd.DataFrame(
                        list(result["species_counts"].items()),
                        columns=["Species", "Count"]
                    )

                    st.bar_chart(
                        counts.set_index("Species")
                    )

                else:
                    st.warning(
                        "No objects detected at the selected threshold."
                    )

                buffer = BytesIO()

                result["annotated_image"].save(
                    buffer,
                    format="PNG"
                )

                st.download_button(
                    "Download Prediction Image",
                    data=buffer.getvalue(),
                    file_name="cottonvision_prediction.png",
                    mime="image/png"
                )

                st.caption(
                    "Confidence scores are not guaranteed "
                    "probabilities of correct species identification."
                )

        except Exception as error:
            st.error(f"Unable to process image: {error}")


# MODEL PERFORMANCE PAGE

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    st.info(
        "These are historical validation results recovered "
        "from the original model checkpoint, not independent "
        "test-set evaluation."
    )

    show_metrics()

    st.subheader("Training Performance")

    st.image(
        str(RESULTS / "training_metrics.png"),
        width="stretch"
    )

    st.subheader("Training and Validation Loss")

    st.image(
        str(RESULTS / "training_losses.png"),
        width="stretch"
    )

    st.subheader("Training History")

    history = pd.read_csv(
        RESULTS / "training_results.csv"
    )

    st.dataframe(
        history,
        width="stretch"
    )

    st.download_button(
        "Download Training Results",
        data=history.to_csv(index=False),
        file_name="training_results.csv",
        mime="text/csv"
    )

    st.warning(
        "The model has limited recall and shows signs "
        "of overfitting. Further dataset verification "
        "and independent evaluation are required."
    )


# SPECIES GUIDE PAGE

elif page == "Species Guide":

    st.title("Cotton Species Guide")

    descriptions = {
        0: (
            "Tree Cotton",
            "A cultivated cotton species with a long "
            "history of cultivation in South Asia."
        ),
        1: (
            "Extra-Long Staple Cotton",
            "Known for producing long, fine cotton fibers."
        ),
        2: (
            "Levant Cotton",
            "One of the traditionally cultivated "
            "Old World cotton species."
        ),
        3: (
            "Upland Cotton",
            "The most widely cultivated cotton species "
            "for commercial fiber production."
        )
    }

    for class_id, species in SPECIES.items():

        common_name, description = descriptions[class_id]

        st.markdown(
            f"""
            <div class="species-card"
            style="border-left:6px solid {COLORS[class_id]}">
                <h3>{species}</h3>
                <b>{common_name}</b>
                <p>{description}</p>
                <small>Model Class ID: {class_id}</small>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        "Reliable botanical identification may require "
        "additional plant characteristics beyond boll images."
    )


# ABOUT PROJECT PAGE

elif page == "About Project":

    st.title("About CottonVision AI")

    st.subheader("Developer")

    st.markdown("""
    **Sambangi Asha Jyothi**

    B.Tech - Artificial Intelligence and Data Science

    Seshadri Rao Gudlavalleru Engineering College
    """)

    st.subheader("Internship")

    st.markdown("""
    - **Organization:** Indian Servers
    - **Mentorship:** Sai Satish
    - **Domain:** Artificial Intelligence and Agriculture
    """)

    st.subheader("Technical Stack")

    st.markdown("""
    - Python
    - Ultralytics YOLO11n
    - PyTorch
    - Streamlit
    - Pillow
    - Pandas
    - Matplotlib
    - Google Colab (original training)
    """)

    st.subheader("Methodology")

    st.write("""
    The original trained object detection checkpoint was
    recovered and its training history was extracted.
    A reusable prediction module was developed with
    class-agnostic Non-Maximum Suppression, species-wise
    detection counts and visual annotations.
    """)

    st.subheader("Project Limitations")

    st.markdown("""
    - The original dataset is currently unavailable.
    - Independent test-set evaluation has not been performed.
    - Historical validation recall is limited.
    - Overlapping objects may be suppressed during NMS.
    - Model redistribution permissions remain unverified.
    - This application is intended for educational demonstration.
    """)

    st.markdown(
        "[GitHub Profile](https://github.com/Sambangi-Asha)"
    )


st.divider()

st.caption(
    "CottonVision AI | Developed by Sambangi Asha Jyothi "
    "| Educational and Research Demonstration"
)
