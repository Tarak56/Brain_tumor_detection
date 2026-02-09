import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2

# Load the fine-tuned model
model = tf.keras.models.load_model("brain_tumor_resnet50.h5")
class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

st.title("🧠 Brain Tumor Detection using Deep Learning (ResNet50)")
st.write("Upload an MRI image to predict the tumor type accurately.")

uploaded = st.file_uploader("Choose an MRI image...", type=["jpg", "png", "jpeg"])

if uploaded is not None:
    img = image.load_img(uploaded, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    pred_class = class_names[np.argmax(preds)]
    confidence = np.max(preds) * 100

    st.image(uploaded, caption="Uploaded MRI Image", use_container_width=True)
    st.write(f"### 🩺 Prediction: **{pred_class.upper()}**")
    st.write(f"### 🎯 Confidence: **{confidence:.2f}%**")

    # Grad-CAM option
    if st.button("🔍 Show Heatmap (Grad-CAM)"):
        from tensorflow.keras.models import Model

        grad_model = Model([model.inputs],
                           [model.get_layer("conv5_block3_out").output, model.output])

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            pred_index = tf.argmax(predictions[0])
            loss = predictions[:, pred_index]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0].numpy()
        pooled_grads = pooled_grads.numpy()

        for i in range(pooled_grads.shape[-1]):
            conv_outputs[:, :, i] *= pooled_grads[i]

        heatmap = np.mean(conv_outputs, axis=-1)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap)

        img_cv = np.array(img)
        heatmap = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        superimposed_img = cv2.addWeighted(img_cv.astype('uint8'), 0.6, heatmap, 0.4, 0)

        st.image(superimposed_img, caption="Grad-CAM Heatmap", use_container_width=True)
