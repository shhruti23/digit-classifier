import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix
import cv2
import os
from streamlit_drawable_canvas import st_canvas

# Configuration 
MODEL_PATH = "mnist_enhanced_cnn_v3.h5"
IMG_SIZE = 28

# --- MODEL HANDLING ---
@st.cache_resource
def get_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH), None
    else:
        return train_enhanced_model()

def train_enhanced_model():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Reshape and Normalize
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)

    # ENHANCEMENT: Data Augmentation to handle different drawing styles
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    with st.spinner("Training deeper CNN with Data Augmentation..."):
        history = model.fit(
            datagen.flow(x_train, y_train, batch_size=128),
            epochs=12,
            validation_data=(x_test, y_test),
            callbacks=[early_stop]
        )
    
    model.save(MODEL_PATH)
    return model, history

# --- PREPROCESSING ---
def preprocess_canvas_image(img_data):
    # Convert RGBA to Gray
    img = cv2.cvtColor(img_data.astype('uint8'), cv2.COLOR_RGBA2GRAY)
    
    # Find bounding box of the digit
    coords = cv2.findNonZero(img)
    if coords is None: return None, None
    x, y, w, h = cv2.boundingRect(coords)
    
    # Crop and add padding to maintain aspect ratio (like original MNIST)
    digit = img[y:y+h, x:x+w]
    
    # Padding to make it square
    pad = 20
    side = max(w, h) + pad * 2
    square_digit = np.zeros((side, side), dtype=np.uint8)
    
    # Center the digit in the square
    off_x = (side - w) // 2
    off_y = (side - h) // 2
    square_digit[off_y:off_y+h, off_x:off_x+w] = digit
    
    # Resize and Normalize
    resized = cv2.resize(square_digit, (28, 28), interpolation=cv2.INTER_AREA)
    
    # ENHANCEMENT: Sharpening to make user drawing look more like training data
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    resized = cv2.filter2D(resized, -1, kernel)
    
    model_input = resized.reshape(1, 28, 28, 1).astype('float32') / 255.0
    return model_input, resized

# --- UI LOGIC ---
def main():
    st.set_page_config(page_title="NeuralPulse | Digit Classifier", layout="wide")
    
    st.markdown("""
        <style>
        .main { background-color: #0e1117; }
        .stButton>button { width: 100%; border-radius: 20px; background-color: #710014; color: white; }
        </style>
    """, unsafe_allow_html=True)

    st.title("🔢 NeuralPulse Digit Classifier")
    st.write("Draw a single digit (0-9) clearly in the center of the canvas.")

    model, history = get_model()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🎨 Drawing Area")
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=300,
            width=300,
            drawing_mode="freedraw",
            key="canvas",
        )
        if st.button("Clear Canvas"):
            st.rerun()

    with col2:
        st.subheader("🔮 Neural Analysis")
        if canvas_result.image_data is not None:
            processed_input, display_img = preprocess_canvas_image(canvas_result.image_data)
            
            if processed_input is not None:
                # Get Prediction
                prediction = model.predict(processed_input, verbose=0)
                digit = np.argmax(prediction)
                conf = np.max(prediction)

                # Layout for results
                res_col1, res_col2 = st.columns(2)
                res_col1.image(display_img, caption="AI Input (28x28)", width=120)
                res_col2.metric("Predicted Digit", digit, f"{conf:.1%} Match")

                # Probability Chart
                df_prob = np.array(prediction[0])
                st.bar_chart(df_prob)
            else:
                st.info("Awaiting input... Start drawing to see predictions.")

if __name__ == '__main__':
    main()