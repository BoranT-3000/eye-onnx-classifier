import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ONNX_PATH = BASE_DIR / "models" / "eye_disease_model.onnx"
CLASSES = ["Cataract", "Conjunctivitis", "Eyelid", "Normal", "Uveitis"]
IMG_SIZE = 256

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def predict(img_path: Path, model_path: Path = DEFAULT_ONNX_PATH) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).numpy()
    logits = session.run([output_name], {input_name: tensor})[0][0]
    probs = softmax(np.asarray(logits, dtype=np.float64))
    pred = int(np.argmax(probs))

    print(f"\nResim   : {img_path}")
    print(f"Tahmin  : {CLASSES[pred]}")
    print(f"Güven   : {probs[pred] * 100:.1f}%")
    print("\nTüm sınıflar:")
    for i, (cls, p) in enumerate(zip(CLASSES, probs)):
        bar = "█" * int(p * 30)
        tag = " <-" if i == pred else ""
        print(f"  {cls:<18} {p * 100:5.1f}%  {bar}{tag}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ONNX Runtime ile göz hastalığı tahmini yapar."
    )
    parser.add_argument("image", help="Tahmin yapılacak resim dosyası")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_ONNX_PATH),
        help="ONNX model yolu (varsayılan: models/eye_disease_model.onnx)",
    )
    args = parser.parse_args(argv)

    image_path = Path(args.image)
    model_path = Path(args.model)

    if not image_path.is_file():
        print(f"Resim bulunamadı: {image_path}", file=sys.stderr)
        return 1

    try:
        predict(image_path, model_path)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
