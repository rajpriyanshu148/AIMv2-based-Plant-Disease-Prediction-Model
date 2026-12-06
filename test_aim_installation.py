
import torch

from aim.v2.utils import load_pretrained
from aim.v1.torch.data import val_transforms

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

print("AIMv1 preprocessing imported successfully")
print("AIMv2 model loader imported successfully")

print("Installation verification complete!")
