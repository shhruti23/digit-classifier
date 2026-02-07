# ✍️ Handwritten Digit Classifier (CNN)

An interactive web application built with **Streamlit** and **TensorFlow** that uses a Convolutional Neural Network (CNN) to recognize handwritten digits in real-time.



## 🚀 Features
- **Real-time Drawing**: Draw digits directly on a digital canvas.
- **Enhanced CNN**: Built using multiple Conv2D layers, Batch Normalization, and Dropout for high accuracy.
- **Robust Preprocessing**: Uses OpenCV to center and scale user drawings to match the MNIST dataset.
- **Performance Analytics**: View training history and a confusion matrix to understand model accuracy.

## 🛠️ Installation & Setup

1. **Clone the repository**:
   git clone [https://github.com/YourUsername/handwritten-digit-classifier.git](https://github.com/YourUsername/handwritten-digit-classifier.git)
   cd handwritten-digit-classifier

2. Create a virtual environment:
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

3. Install dependencies:
pip install -r requirements.txt

4. Run the app:
streamlit run handwritten_digit_classification.py

## 🧠 Model Architecture
The model is a Deep CNN trained on the MNIST dataset with data augmentation (rotation, zoom, and shifts) to ensure it can handle various drawing styles.

---
