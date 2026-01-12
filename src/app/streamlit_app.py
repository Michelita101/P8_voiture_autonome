import streamlit as st
import requests
import base64
from PIL import Image
import io

st.title("🚘 DeepLabV3+ Segmentation App")

# URL de ton API locale
API_URL = "http://127.0.0.1:8000/predict-image"

uploaded_file = st.file_uploader(
    "Choisis une image Cityscapes",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image originale", use_column_width=True)

    if st.button("Segmenter l'image"):
        # Envoie au backend FastAPI
        files = {"file": uploaded_file.getvalue()}
        response = requests.post(API_URL, files=files)

        if response.status_code == 200:
            data = response.json()
            image_base64 = data["image_base64"]

            # Décodage Base64 → image
            decoded = base64.b64decode(image_base64)
            mask_img = Image.open(io.BytesIO(decoded))

            st.image(mask_img, caption="Masque prédictif", use_column_width=True)
        else:
            st.error("Erreur API : " + str(response.text))
