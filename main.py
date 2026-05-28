import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="",
    layout="centered"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

[data-testid="stFileUploader"] {
    border: 2px dashed #4CAF50;
    border-radius: 15px;
    padding: 20px;
    background-color: #0e1117;
}

[data-testid="stFileUploader"]:hover {
    border-color: #00ff88;
}

.big-font {
    font-size:22px !important;
    font-weight:bold;
    text-align:center;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# TITLE
# --------------------------------

st.markdown(
    "<p class='big-font'> Deepfake Detection System</p>",
    unsafe_allow_html=True
)

st.write("Drag & Drop or Upload an image to detect whether it is REAL or FAKE.")



@st.cache_resource
def load_model():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(model.fc.in_features, 2)

    model.load_state_dict(
        torch.load(
            "deepfake_detect.pth",
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    return model

model = load_model()

# --------------------------------
# IMAGE TRANSFORM
# --------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# --------------------------------
# PREDICTION FUNCTION
# --------------------------------

def predict(image):

    image = image.convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    return prediction.item(), confidence.item()

# --------------------------------
# FILE UPLOADER
# --------------------------------

uploaded_file = st.file_uploader(
    " Upload Image",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=False
)

# --------------------------------
# PROCESS IMAGE
# --------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        st.write("")

        if st.button(" Detect Deepfake", use_container_width=True):

            with st.spinner("Analyzing Image..."):

                prediction, confidence = predict(image)

            confidence_percent = confidence * 100

            st.subheader("Prediction Result")

            if prediction == 0:

                st.error(
                    f" FAKE IMAGE DETECTED\n\nConfidence: {confidence_percent:.2f}%"
                )

            else:

                st.success(
                    f" REAL IMAGE DETECTED\n\nConfidence: {confidence_percent:.2f}%"
                )

            st.progress(int(confidence_percent))

    except Exception as e:

        st.error(f"Error processing image: {e}")

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")
st.caption("Built with PyTorch + Streamlit")