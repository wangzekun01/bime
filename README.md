# BiME

Bilateral Maturity Evidence for tomato ripeness assessment.

Use Python 3.10 with PyTorch and torchvision. A CUDA GPU is recommended for training.

```bash
python -m pip install -r requirements.txt
python train.py /path/to/laboro_tomato
python run.py /path/to/image.jpg
```

- [`train.py`](train.py) trains the detectors and both color classifiers on [LaboroTomato](https://github.com/laboroai/LaboroTomato). Point it to the directory containing `train/` and `annotations/train.json`.
- [`run.py`](run.py) predicts fruit boxes and ripeness scores using the trained model in `models/fold0` by default.
- [`bime/score.py`](bime/score.py) implements the three grade scores.
