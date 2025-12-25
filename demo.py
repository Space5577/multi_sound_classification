import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import torch
import torch.nn.functional as F
from torchvision import transforms

# --- Load model ---
import torch.nn as nn
class KhmerCNN(nn.Module):
    def __init__(self, num_classes=33):
        super().__init__()
        self.conv1 = nn.Conv2d(3,16,5)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(16,32,5)
        self.conv3 = nn.Conv2d(32,64,3)
        self.fc1 = nn.Linear(64*5*5,256)
        self.fc2 = nn.Linear(256,128)
        self.fc3 = nn.Linear(128,num_classes)
    def forward(self,x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

num_classes = 33
model = KhmerCNN(num_classes=num_classes)
model.load_state_dict(torch.load("D:/Upskill_TGI/Human_Centric_AI/Final_project/khmer_cnn.pth", map_location="cpu"))
model.eval()

# --- Class names ---
class_names = ["ក", "ខ", "គ", "ឃ", "ង", "ច", "ឆ", "ជ", "ឈ", "ញ",
               "ដ", "ឋ", "ឌ", "ឍ", "ណ", "ត", "ថ", "ទ", "ធ", "ន",
               "ប", "ផ", "ព", "ភ", "ម", "យ", "រ", "ល", "វ", "ស",
               "ហ", "ឡ", "អ"]

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

def preprocess_image(img):
    return transform(img).unsqueeze(0)

def predict_character(img):
    x = preprocess_image(img)
    output = model(x)
    probs = F.softmax(output, dim=1)
    top_prob, top_idx = probs.topk(1)
    predicted_char = class_names[top_idx[0].item()]
    confidence = top_prob[0].item() * 100
    return predicted_char, confidence

# --- Streamlit UI ---
st.title("📝 Khmer Character Learning Tool")

st.markdown("Draw or upload a Khmer character, and the system will predict it!")

# Canvas
canvas_result = st_canvas(
    fill_color="white",
    stroke_width=10,
    stroke_color="black",
    background_color="white",
    width=200,
    height=200,
    drawing_mode="freedraw",
    key="canvas"
)

# Upload file
uploaded_file = st.file_uploader("Or upload an image", type=["png","jpg","jpeg"])

img = None
if canvas_result.image_data is not None:
    img = Image.fromarray(canvas_result.image_data.astype('uint8')).convert("RGB")
elif uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

if img is not None:
    predicted_char, confidence = predict_character(img)
    st.image(img, caption="Your Input", width=150)
    st.success(f"Predicted: **{predicted_char}** with confidence {confidence:.2f}%")
    st.markdown(f"### Feedback")
    st.markdown("✅ Correct" if confidence>70 else "❌ Try again")
