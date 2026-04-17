from pathlib import Path
from PIL import Image

SRC_DIR = Path("input_images")     # source folder
DST_DIR = Path("E:/centeral folder/Unsupervised_learning_on_medical_images/X-ray/CXR8/images/images_01/images")   # output folder
SIZE = (128, 128)

DST_DIR.mkdir(parents=True, exist_ok=True)

# Common image extensions
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

for img_path in SRC_DIR.iterdir():
    if img_path.suffix.lower() in EXTS and img_path.is_file():
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")  # normalize
                img = img.resize(SIZE, Image.LANCZOS)
                img.save(DST_DIR / img_path.name)
        except Exception as e:
            print(f"Skipped {img_path.name}: {e}")

print("Done.")
