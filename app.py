import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================
# CONFIGURAÇÕES DA PÁGINA
# ==========================================
st.set_page_config(
    page_title="ToolAI - Classificador de Ferramentas",
    page_icon="🛠️",
    layout="centered"
)

IMG_SIZE = 224
MODEL_PATH = os.path.join("artefactos_fase3", "modelo_toolai_fase3_final.keras")
CLASSES_PATH = os.path.join("artefactos_fase3", "classes.json")

# Fallback caso os ficheiros estejam na raiz do repositório (ex: Streamlit Cloud)
if not os.path.exists(MODEL_PATH) and os.path.exists("modelo_toolai_fase3_final.keras"):
    MODEL_PATH = "modelo_toolai_fase3_final.keras"
if not os.path.exists(CLASSES_PATH) and os.path.exists("classes.json"):
    CLASSES_PATH = "classes.json"

NOMES_BONITOS = {
    "martelo": "Martelo",
    "maco": "Maço",
    "chave_fendas": "Chave de Fendas",
    "formao": "Formão",
    "alicate": "Alicate",
    "tesouras_corte": "Tesouras de Corte"
}

# ==========================================
# CARREGAMENTO EM CACHE DO MODELO E CLASSES
# ==========================================
@st.cache_resource
def carregar_modelo_e_classes():
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(f"Ficheiro de classes não encontrado: {CLASSES_PATH}")
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        info_classes = json.load(f)
    classes = info_classes["classes"]

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Modelo não encontrado em '{MODEL_PATH}'. "
            "Garante que o ficheiro 'modelo_toolai_fase3_final.keras' está na pasta."
        )
    modelo = tf.keras.models.load_model(MODEL_PATH)
    return modelo, classes

def classificar_imagem(imagem_pil, modelo, classes):
    img_rgb = imagem_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img_rgb, dtype=np.float32)
    arr_batch = np.expand_dims(arr, axis=0)
    arr_proc = preprocess_input(arr_batch)
    probs = modelo.predict(arr_proc, verbose=0)[0]
    idx_top = int(np.argmax(probs))
    classe_prevista = classes[idx_top]
    confianca = float(probs[idx_top]) * 100.0
    return classe_prevista, confianca, probs

# ==========================================
# INTERFACE WEB
# ==========================================
st.title("🛠️ ToolAI — Classificador de Ferramentas Manuais")
st.write(
    "Carrega uma fotografia de uma ferramenta ou utiliza a câmara para identificar "
    "automaticamente entre **Martelo, Maço, Chave de Fendas, Formão, Alicate e Tesouras de Corte**."
)

try:
    modelo, classes = carregar_modelo_e_classes()
except Exception as e:
    st.error(f"Erro ao carregar os artefactos do modelo: {e}")
    st.stop()

st.divider()

modo_entrada = st.radio(
    "Escolhe como queres submeter a imagem:",
    options=["📁 Carregar ficheiro", "📷 Capturar com a câmara"],
    horizontal=True
)

imagem_submetida = None

if modo_entrada == "📁 Carregar ficheiro":
    ficheiro = st.file_uploader(
        "Seleciona uma imagem (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"]
    )
    if ficheiro is not None:
        imagem_submetida = Image.open(ficheiro)
else:
    foto_camara = st.camera_input("Tira uma fotografia à ferramenta")
    if foto_camara is not None:
        imagem_submetida = Image.open(foto_camara)

if imagem_submetida is not None:
    st.subheader("Imagem Submetida")
    st.image(imagem_submetida, use_container_width=True)

    with st.spinner("A classificar a ferramenta..."):
        classe_prev, conf, probs = classificar_imagem(imagem_submetida, modelo, classes)

    nome_legivel = NOMES_BONITOS.get(classe_prev, classe_prev)

    st.success(f"**Ferramenta Prevista:** {nome_legivel} ({conf:.2f}% de confiança)")

    st.subheader("Probabilidades por Classe")
    df_probs = pd.DataFrame({
        "Classe": [NOMES_BONITOS.get(c, c) for c in classes],
        "Confiança (%)": [round(float(p) * 100.0, 2) for p in probs]
    }).sort_values(by="Confiança (%)", ascending=False).reset_index(drop=True)

    st.bar_chart(df_probs.set_index("Classe")["Confiança (%)"])
    st.dataframe(df_probs, use_container_width=True, hide_index=True)

    st.info("💡 Podes carregar outra imagem ou tirar uma nova fotografia acima para testar sucessivamente.")
