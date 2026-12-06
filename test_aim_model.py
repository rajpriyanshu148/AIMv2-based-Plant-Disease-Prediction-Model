
import torch
from aim.v2.utils import load_pretrained

# Configuration
MODEL_NAME = "aimv2-large-patch14-224"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 50)
print("AIMv2 MODEL LOADING")
print("=" * 50)

print("Device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# Load pretrained model
print("\nLoading pretrained AIMv2-Large...")
model = load_pretrained(MODEL_NAME, backend="torch")

model.eval()

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print("\nModel loaded successfully!")
print("Total parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")

# Move model to GPU using half precision
if DEVICE == "cuda":
    model = model.to(DEVICE).half()
else:
    model = model.to(DEVICE)

# Test forward pass
print("\nTesting model inference...")

dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)

if DEVICE == "cuda":
    dummy_input = dummy_input.half()

with torch.inference_mode():
    output = model(dummy_input)

print("\nInference successful!")
print("Output type:", type(output))

if isinstance(output, torch.Tensor):
    print("Output shape:", output.shape)
    print("Output dtype:", output.dtype)
else:
    print("Output:", output)

if DEVICE == "cuda":
    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB"
    )

print("\nAIMv2 MODEL TEST COMPLETED")
