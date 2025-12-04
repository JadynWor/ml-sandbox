import time
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.models as models

# 1. Pick device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# 2. Load pretrained model
# Newer torchvision
try:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    class_names = weights.meta["categories"]
except Exception:
    # Fallback for older versions
    model = models.mobilenet_v3_small(pretrained=True)
    class_names = None

model.eval()
model.to(device)

# 3. Define transforms to match training preprocessing
transform = T.Compose([
    T.ToTensor(),                       # H W C to C H W and scale to 0 1
    T.Resize((224, 224)),               # MobileNet v3 expects 224 by 224
    T.Normalize(
        mean=[0.485, 0.456, 0.406],     # ImageNet mean and std
        std=[0.229, 0.224, 0.225],
    ),
])

# 4. Load image with OpenCV
img_bgr = cv2.imread("frame.jpg")
if img_bgr is None:
    raise FileNotFoundError("Could not read frame.jpg. Put an image in this folder.")

# OpenCV loads BGR, convert to RGB for PyTorch
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# 5. Apply transforms and move to device
tensor = transform(img_rgb).unsqueeze(0).to(device)  # shape 1, 3, 224, 224

# 6. Run inference and time it
with torch.no_grad():
    # warm up once to avoid first call overhead
    _ = model(tensor)

t0 = time.perf_counter()
with torch.no_grad():
    logits = model(tensor)
dt = time.perf_counter() - t0
print(f"Forward time seconds: {dt:.6f}")

# 7. Turn logits into predicted class index
probs = F.softmax(logits, dim=1)[0]
pred_idx = int(torch.argmax(probs).item())
pred_prob = float(probs[pred_idx])

print("Predicted class index:", pred_idx)
print("Confidence:", pred_prob)

if class_names is not None:
    pred_label = class_names[pred_idx]
else:
    pred_label = f"class {pred_idx}"

print("Predicted label:", pred_label)

# 8. Draw label on the original BGR image
text = f"{pred_label} ({pred_prob:.2f})"
cv2.putText(
    img_bgr,
    text,
    (10, 30),                         # position
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,                              # font scale
    (0, 255, 0),                      # green text
    2,                                # thickness
    cv2.LINE_AA,
)

cv2.imshow("Prediction", img_bgr)
print("Press any key in the image window to close.")
cv2.waitKey(0)
cv2.destroyAllWindows()
