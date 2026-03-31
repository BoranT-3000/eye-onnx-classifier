# eye-onnx-classifier

ONNX Runtime ile goz hastaliklarini siniflandiran basit bir Python projesi.

## Proje Yapisi

```text
.
├── assets/
│   └── samples/
│       ├── 1.jpeg
│       └── 10.jpg
├── models/
│   └── eye_disease_model.onnx
├── main.py
├── predict.py
├── pyproject.toml
└── uv.lock
```

## Kurulum

Python 3.12 ve `uv` gerekiyor.

```bash
uv sync
```

## Calistirma

Bir resim ile tahmin almak icin:

```bash
uv run python predict.py assets/samples/1.jpeg
```

Farkli bir model yolu vermek istersen:

```bash
uv run python predict.py assets/samples/1.jpeg --model models/eye_disease_model.onnx
```

Istersen direkt Python dosyasi ile de calistirabilirsin:

```bash
uv run python main.py assets/samples/1.jpeg
```
## Model Siniflari

- Cataract
- Conjunctivitis
- Eyelid
- Normal
- Uveitis

## Not

`uv` bu projede bir bagimlilik degil, calistirma aracidir. Proje dosyalarina eklemen gerekmez; sisteminde kurulu olmasi yeterlidir.
