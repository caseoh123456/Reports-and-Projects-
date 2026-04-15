import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog
import threading
import time


MODEL_PATH = "covid_resnet_model.pth"
CLASS_NAMES = ['COVID', 'NORMAL', 'PNEUMONIA']
IMAGE_SIZE = 224


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)

    return CLASS_NAMES[predicted_class.item()], confidence.item()

def analyze_image(file_path):

    for i in range(3):
        result_label.config(text="Analyzing" + "." * (i+1))
        time.sleep(0.6)

    prediction, confidence = predict_image(file_path)

    result_label.config(
        text=f"Prediction: {prediction}\nConfidence: {confidence*100:.2f}%"
    )

def upload_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path)
        img_resized = img.resize((300, 300))
        img_tk = ImageTk.PhotoImage(img_resized)

        panel.config(image=img_tk)
        panel.image = img_tk

        # Run analysis in separate thread (prevents GUI freeze)
        threading.Thread(target=analyze_image, args=(file_path,)).start()


root = tk.Tk()
root.title("AI Chest X-Ray Analyzer")
root.geometry("500x600")
root.configure(bg="#1e1e2f")

title = tk.Label(root, text="Chest X-Ray AI Analyzer",
                 font=("Helvetica", 18, "bold"),
                 bg="#1e1e2f",
                 fg="white")
title.pack(pady=20)

upload_btn = tk.Button(root,
                       text="Upload X-Ray Image",
                       command=upload_image,
                       font=("Helvetica", 12, "bold"),
                       bg="#4CAF50",
                       fg="white",
                       activebackground="#45a049",
                       width=20,
                       height=2,
                       bd=0)

upload_btn.pack(pady=15)

panel = tk.Label(root, bg="#1e1e2f")
panel.pack()

result_label = tk.Label(root,
                        text="",
                        font=("Helvetica", 14),
                        bg="#1e1e2f",
                        fg="#00ffcc")
result_label.pack(pady=20)

footer = tk.Label(root,
                  text="AI-assisted classification. Not a medical diagnosis.",
                  font=("Helvetica", 9),
                  bg="#1e1e2f",
                  fg="gray")
footer.pack(side="bottom", pady=10)

root.mainloop()