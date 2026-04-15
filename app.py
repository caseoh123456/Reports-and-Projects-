import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
import time
import torchvision.models as models
import torch.nn as nn
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load("model.pth", map_location=torch.device("cpu")))
model.eval()
classes = ['COVID', 'NORMAL', 'PNEUMONIA']
st.title("🩺 Chest X-Ray Classification System")
uploaded_file = st.file_uploader("Upload a Chest X-Ray", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width="stretch")
    st.write("Analyzing...")
    with st.spinner("AI is analyzing the X-ray..."):
        time.sleep(2)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        img_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)
            conf_value = confidence.item()
            if conf_value < 0.80:
                label = "Uncertain – Possible Out-of-Distribution"
            else:
                label = classes[predicted.item()]
        st.write(f"Prediction: {label}")
        st.write(f"Confidence: {conf_value * 100:.2f}%")
        st.warning("⚠️ This system is for research purposes only and not a medical diagnosis.")