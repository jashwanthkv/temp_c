from huggingface_hub import hf_hub_download
import tarfile
import os

os.makedirs('backend/models/deepfilternet', exist_ok=True)
path = hf_hub_download('Serkan007/DeepFilterNet3-ONNX', 'DeepFilterNet3_onnx.tar.gz')
print("Downloaded tar.gz. Extracting...")

with tarfile.open(path, 'r:gz') as tar:
    tar.extractall('backend/models/deepfilternet')

print("Extraction complete. Files:")
print(os.listdir('backend/models/deepfilternet'))
