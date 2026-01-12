import requests
import base64
from PIL import Image
import io

# Paramètres
API_URL = "http://127.0.0.1:8000/predict-image"
IMAGE_PATH = "/Users/michele/Library/CloudStorage/GoogleDrive-michele.dewerpe@me.com/Mon Drive/INGENIEUR_IA/P8_voiture_autonome/data/raw/leftImg8bit/test/berlin/berlin_000002_000019_leftImg8bit.png"  # image .png de test
OUTPUT_PATH = "mask_pred_api.png"

# Lecture de l’image locale
with open(IMAGE_PATH, "rb") as f:
    files = {"file": ("test_image.png", f, "image/png")}
    
    print(f"Envoi de l'image à l'API : {IMAGE_PATH}")
    response = requests.post(API_URL, files=files)

# Vérification de la réponse
if response.status_code != 200:
    print(" :-( Erreur API :", response.status_code, response.text)
    exit()

# Traitement du Base64
data = response.json()
image_base64 = data["image_base64"]

# Décodage en image PIL
image_bytes = base64.b64decode(image_base64)
image = Image.open(io.BytesIO(image_bytes))

# Sauvegarde ou affichage
image.save(OUTPUT_PATH)
print(f"Image segmentée sauvegardée : {OUTPUT_PATH}")
image.show()  # optionnel : ouvre dans le viewer par défaut
