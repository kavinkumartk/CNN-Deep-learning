import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image, ImageOps


model = load_model("digit_cnn_model.h5")

classes = [str(i) for i in range(10)]

def predict_digit(img: np.ndarray):
  
    img = Image.fromarray(img).convert("L")
    
    img = ImageOps.invert(img)
    
    img = img.resize((28, 28))
    
    
    img_array = img_to_array(img) / 255.0
   
    img_array = np.expand_dims(img_array, axis=0)  
    
    
    pred = model.predict(img_array, verbose=0)
    pred_label = np.argmax(pred[0])
    confidence = np.max(pred[0]) * 100
    
    return f"Predicted Digit: {pred_label}  (Confidence: {confidence:.2f}%)"

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue")) as demo:
    gr.Markdown(
        "<h1 style='text-align: center; color: #1E40AF;'>🔢 Handwritten Digit Classifier (0-9)</h1>"
        "<p style='text-align: center;'>Upload or draw a digit image and classify it using CNN</p>"
    )

    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="numpy", image_mode="L", sources=["upload", "webcam"], label="Upload or Draw Digit")
            clear_btn = gr.Button("Clear", variant="secondary")
            submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column():
            output_box = gr.Textbox(label="Prediction", placeholder="Model output will appear here")

    submit_btn.click(fn=predict_digit, inputs=img_input, outputs=output_box)
    clear_btn.click(fn=lambda: None, inputs=None, outputs=img_input)

if __name__ == "__main__":
    demo.launch()
