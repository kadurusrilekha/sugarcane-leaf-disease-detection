# import streamlit as st
# from keras.models import load_model
# import numpy as np
# import cv2

# # Load model (fix for batch_shape error)
# model = load_model("sugarcane_disease_model/sugarcane_disease_model.h5")

# # Class names
# classes = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

# st.title("Sugarcane Leaf Disease Detection")

# uploaded_file = st.file_uploader("Upload Sugarcane Leaf Image", type=["jpg","png","jpeg"])

# if uploaded_file is not None:
#     # Read the uploaded image
#     file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
#     img = cv2.imdecode(file_bytes, 1)

#     #st.image(img, caption="Uploaded Image", use_column_width=True)
#     st.image(img, caption="Uploaded Image", width="stretch")
#     # Preprocess for model
#     img = cv2.resize(img, (125, 125))
#     img = img / 255.0
#     img = np.expand_dims(img, axis=0)

#     # Predict
#     prediction = model.predict(img)
#     class_index = np.argmax(prediction)

#     st.success("Prediction: " + classes[class_index])
\

import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
import cv2

# Load model (fix for batch_shape error)
model = load_model("sugarcane_disease_model/sugarcane_disease_model.h5")

# Class names
classes = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

st.title("Sugarcane Leaf Disease Detection")

uploaded_file = st.file_uploader("Upload Sugarcane Leaf Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    # Read the uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess for model
    img = cv2.resize(img, (125, 125))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)
    class_index = np.argmax(prediction)

    st.success("Prediction: " + classes[class_index])