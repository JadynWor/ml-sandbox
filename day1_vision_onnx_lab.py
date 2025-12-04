"""
Day 1 Lab: Vision and ONNX

Goal:
- Take an image, run a pretrained MobileNet V3 Small in PyTorch
- Export the model to ONNX
- Run the ONNX model with ONNX Runtime
- Compare predictions and latency

As you read, pause at the THINK comments and make sure you could explain
what is happening to another engineer.
"""

import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.models as models
import onnxruntime as ort


# ---------- Section 1: Common utilities ----------

def load_image_bgr(path: str) -> np.ndarray:
    """
    Load an image from disk using OpenCV.

    Returns BGR uint8 array with shape (H, W, 3).

    THINK:
    - Why BGR and not RGB here?
    - Where will we deal with that difference?
    """
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return img_bgr


def get_mobilenet_and_classes(device: str = "cpu"):
    """
    Load MobileNet V3 Small with ImageNet weights.

    Returns:
    - model in eval mode on the requested device
    - list of class names (length 1000)

    THINK:
    - Why do we call eval() on the model for inference?
    """
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights).to(device)
    model.eval()
    class_names = weights.meta["categories"]
    return model, class_names


def get_imagenet_transform():
    """
    Build the torchvision transforms that MobileNet expects.

    Steps:
    - convert HWC uint8 array to CHW float tensor in 0 to 1
    - resize to 224 by 224
    - normalize with ImageNet mean and standard deviation

    THINK:
    - Why do we normalize with this particular mean and std?
    - What would happen if we skipped normalization?
    """
    transform = T.Compose([
        T.ToTensor(),                  # H W C uint8 -> C H W float in 0 to 1
        T.Resize((224, 224)),          # MobileNet expects 224 by 224
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return transform


def preprocess_for_mobilenet(img_bgr: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """
    Convert OpenCV BGR image to normalized tensor ready for MobileNet.

    Steps:
    - BGR -> RGB
    - apply transforms
    - add batch dimension
    - move to device

    Returns tensor with shape (1, 3, 224, 224)
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    transform = get_imagenet_transform()
    tensor = transform(img_rgb).unsqueeze(0).to(device)
    return tensor


# ---------- Section 2: PyTorch inference and top 5 ----------

def run_pytorch_inference(image_path: str, runs: int = 50):
    """
    Run MobileNet V3 Small in PyTorch on CPU.

    - loads image
    - preprocesses it
    - warms up the model
    - measures average latency over N runs
    - prints top 5 classes

    THINK:
    - Why do we run a few warm up passes before timing?
    """
    device = "cpu"
    print("\n=== PyTorch inference ===")
    print("Using device:", device)

    # Load model and image
    model, class_names = get_mobilenet_and_classes(device)
    img_bgr = load_image_bgr(image_path)
    input_tensor = preprocess_for_mobilenet(img_bgr, device)

    # Warm up
    with torch.no_grad():
        for _ in range(5):
            _ = model(input_tensor)

    # Timed runs
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = None
        for _ in range(runs):
            logits = model(input_tensor)
    dt = time.perf_counter() - t0
    avg_latency = dt / runs
    print(f"Average PyTorch latency over {runs} runs: {avg_latency:.6f} seconds")

    # Turn logits into probabilities
    probs = F.softmax(logits, dim=1)[0]

    # Top 1
    top1_idx = int(torch.argmax(probs).item())
    top1_prob = float(probs[top1_idx])
    top1_label = class_names[top1_idx]
    print(f"Top 1: {top1_label} ({top1_prob:.3f})")

    # Top 5
    topk = 5
    top_probs, top_idxs = torch.topk(probs, k=topk)
    print("\nTop 5 predictions (PyTorch):")
    for rank in range(topk):
        idx = int(top_idxs[rank])
        p = float(top_probs[rank])
        label = class_names[idx]
        print(f"{rank+1}. {label:25s} {p:.3f}")

    # Return for comparison later
    return top1_idx, top1_prob, avg_latency


# ---------- Section 3: Export to ONNX ----------

def export_mobilenet_to_onnx(onnx_path: str = "mobilenet_v3_small.onnx"):
    """
    Export MobileNet V3 Small to ONNX format.

    THINK:
    - Why do we pass a dummy input?
    - Why do we set dynamic axes for batch dimension?
    """
    device = "cpu"
    print("\n=== Export to ONNX ===")
    model, _ = get_mobilenet_and_classes(device)

    dummy = torch.randn(1, 3, 224, 224, device=device)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    print(f"Exported ONNX model to {onnx_path}")


# ---------- Section 4: ONNX Runtime inference ----------

def run_onnx_inference(image_path: str,
                       onnx_path: str = "mobilenet_v3_small.onnx",
                       runs: int = 50):
    """
    Run the exported ONNX model with ONNX Runtime on CPU.

    Steps:
    - create ONNX Runtime session
    - preprocess image the same way as for PyTorch
    - warm up
    - measure average latency
    - compute predicted class index and probability

    THINK:
    - Why is it important that preprocessing for ONNX and PyTorch match exactly?
    """
    print("\n=== ONNX Runtime inference ===")
    print("ONNX model path:", onnx_path)

    # Create session
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print("ONNX input name:", input_name)

    # Preprocess image to numpy
    img_bgr = load_image_bgr(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    transform = get_imagenet_transform()
    tensor = transform(img_rgb).unsqueeze(0)  # torch tensor on CPU
    input_np = tensor.numpy().astype(np.float32)  # ONNX Runtime expects numpy

    # Warm up
    for _ in range(5):
        _ = sess.run(None, {input_name: input_np})

    # Timed runs
    t0 = time.perf_counter()
    outputs = None
    for _ in range(runs):
        outputs = sess.run(None, {input_name: input_np})
    dt = time.perf_counter() - t0
    avg_latency = dt / runs
    print(f"Average ONNX Runtime latency over {runs} runs: {avg_latency:.6f} seconds")

    # Outputs is a list, we exported one output named "logits"
    logits = outputs[0]  # shape (1, num_classes) as numpy array

    # Use torch for softmax and argmax, convert from numpy to tensor
    probs = torch.from_numpy(logits).softmax(dim=1)[0]
    top1_idx = int(torch.argmax(probs).item())
    top1_prob = float(probs[top1_idx])

    print(f"ONNX predicted class index: {top1_idx}, prob: {top1_prob:.3f}")

    return top1_idx, top1_prob, avg_latency


# ---------- Section 5: Orchestrate the lab ----------

def main():
    image_path = "frame.jpg"

    # Step 1: run PyTorch
    pt_idx, pt_prob, pt_latency = run_pytorch_inference(image_path)

    # Step 2: export to ONNX
    export_mobilenet_to_onnx("mobilenet_v3_small.onnx")

    # Step 3: run ONNX Runtime
    onnx_idx, onnx_prob, onnx_latency = run_onnx_inference(
        image_path, "mobilenet_v3_small.onnx"
    )
    torch.quantization(models)
    # Step 4: compare results
    print("\n=== Comparison summary ===")
    print(f"PyTorch top 1 index: {pt_idx}, prob: {pt_prob:.3f}")
    print(f"ONNX top 1 index:   {onnx_idx}, prob: {onnx_prob:.3f}")
    print(f"PyTorch avg latency: {pt_latency:.6f} seconds")
    print(f"ONNX avg latency:    {onnx_latency:.6f} seconds")

    # THINK:
    # - Do the class indices match?
    # - Are the probabilities similar?
    # - Which runtime was faster on your machine?
    # - In a Lola context, why is it helpful that we can get nearly identical
    #   predictions from both PyTorch and ONNX Runtime on the same input?


if __name__ == "__main__":
    main()
