import streamlit as st
import numpy as np
import os
import pickle
import faiss
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image

# ---------------------------
# Load pretrained ResNet50
# ---------------------------
model = ResNet50(weights="imagenet", include_top=False, pooling='avg')

# ---------------------------
# Feature extraction function
# ---------------------------
def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = model.predict(img_array, verbose=0)
    return features.flatten()

# ---------------------------
# Build feature database
# ---------------------------
def build_feature_db(folder_path):
    feature_db = {}
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        try:
            features = extract_features(img_path, model)
            feature_db[img_name] = features
        except Exception as e:
            print(f"Skipping {img_name}: {e}")
    return feature_db

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Fashion Recommendation System 👗👞")

uploaded_file = st.file_uploader("Upload an outfit image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Save temporary image
    temp_path = "temp.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    # Show uploaded image as thumbnail
    st.write("### Input Image:")
    st.image(temp_path, width=150)  # thumbnail size

    query_features = extract_features(temp_path, model)

    # ---------------------------
    # Load or build feature DB
    # ---------------------------
    dataset_path = "C:/Users/NITISH BOKKA/Downloads/dataset"  # change if needed
    if not os.path.exists("features.pkl"):
        st.info("Building feature database... this will take time (only first run).")
        db = build_feature_db(dataset_path)
        with open("features.pkl", "wb") as f:
            pickle.dump(db, f)
    else:
        with open("features.pkl", "rb") as f:
            db = pickle.load(f)

    # Convert dict to arrays
    img_names = list(db.keys())
    features_matrix = np.array(list(db.values())).astype("float32")

    # ---------------------------
    # FAISS similarity search
    # ---------------------------
    faiss.normalize_L2(features_matrix)
    query_vector = query_features.astype("float32").reshape(1, -1)
    faiss.normalize_L2(query_vector)

    # Create FAISS index
    index = faiss.IndexFlatIP(features_matrix.shape[1])
    index.add(features_matrix)

    # Search top 3
    D, I = index.search(query_vector, 3)

    # ---------------------------
    # Show recommendations in grid layout
    # ---------------------------
    st.write("### Recommended Products:")
    cols = st.columns(3)  # show 3 images side-by-side
    for col, idx in zip(cols, I[0]):
        img_name = img_names[idx]
        with col:
            st.image(os.path.join(dataset_path, img_name), use_container_width=True)
