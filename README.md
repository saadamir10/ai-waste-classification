# AI-Based Waste Classification System

**Saad Amir (2544871)** · BSc (Hons) Information Technology · University of Bedfordshire
Final Year Project (CIS017-3) · Supervisor: Huzefa Ali

An image classifier that sorts a photo of a waste item into one of six categories
(**cardboard, glass, metal, paper, plastic, trash**), with a web interface that shows the
predicted category, a confidence score, a disposal tip and a heat map of where the model looked.
It uses **transfer learning with MobileNetV2**, fine-tuned on a de-duplicated combined dataset of
7,800 images (TrashNet + RealWaste landfill photos + a 12-class garbage set). It runs on an
ordinary CPU, with no GPU needed.

![Web app](docs/screenshot_home.png)

## Quick start (Windows)

1. Download this repository (**Code → Download ZIP**) and unzip it.
2. Double-click **`START_HERE.bat`**. The first run installs everything (needs Python 3.12 and
   internet, about 5–10 minutes). After that it starts in seconds.
3. The browser opens **http://127.0.0.1:5000**. Upload a photo; there are 12 test photos to try in
   [`sample_photos/`](sample_photos/).

Mac/Linux and other commands: see [`HOW_TO_RUN.txt`](HOW_TO_RUN.txt).

## Results (final model, held-out test set of 1,170 images)

| Measure | Result |
|---|---|
| Accuracy | **86.4%** (95% CI 84.3–88.3%) |
| Macro F1 | **0.864** |
| Real landfill photos (RealWaste) | 80.0% (first TrashNet-only model: 44.3%) |
| CNN trained from scratch, same data | 43.6% |
| Prediction time / model size | ~12 ms per photo on a 6-core CPU / 23.3 MB |
| Training | 57 min on CPU, peak 2.8 GB RAM |

Full metrics, confusion matrix and charts are in [`results/combined/`](results/combined/).
The trained model is [`models/combined/waste_classifier.keras`](models/combined/).

This README is also the **user guide** for the artefact.

---

## 1. Features

- **Two-stage transfer learning:** first a new classification head is trained on a frozen
  MobileNetV2 base, then the top 54 layers are fine-tuned at a much lower learning rate.
- **Handles the imbalanced dataset** with balanced class weights; trash is only 5.4% of the images.
- **Data augmentation** (flip, rotation, zoom, brightness and contrast) built into the model, so
  it only runs during training.
- **Reproducible evaluation** on a held-out, stratified test set: accuracy, per-class
  precision/recall/F1, a confusion matrix, training curves and examples of misclassified images.
- **Web interface (Flask):**
  - drag-and-drop, file or camera upload
  - the predicted class and confidence, with a bar for every class
  - a low-confidence warning and a recycling tip
  - an optional Grad-CAM heat map ("Show what the model looked at") next to the photo
  - an About page showing the model's test results
  - works offline, with no internet connection needed in a demo
- **Real-world check:** classify your own photos from the command line and measure accuracy on them.
- **Google Colab notebook** for training on a free GPU.
- **Larger combined dataset (optional):** TrashNet + RealWaste + a 12-class garbage dataset,
  merged into the same six classes, de-duplicated with a perceptual hash and balanced
  (see section 10a).
- **Resource measurements:** RAM, CPU and time are recorded during training, and a benchmark
  measures model size, loading time and prediction speed (see section 9a).
- **Visual explanations (Grad-CAM):** heat maps showing which parts of a photo the model relied
  on, in the web app and as a figure of test-set examples (see section 9b).
- **71 automated tests** (pytest) covering the data split, the dataset builder, the model,
  the Grad-CAM explanations and the web app.

## 2. Project structure

```
WasteClassifier/
├── config.py                  shared settings: class names, image size, paths, training defaults
├── requirements.txt           pinned Python packages
├── src/
│   ├── data.py                download TrashNet, stratified 70/15/15 split, tf.data pipelines, class weights
│   ├── model.py               MobileNetV2 transfer-learning model; unfreezing for fine-tuning
│   ├── train.py               two-stage training (python src/train.py --help)
│   ├── evaluate.py            test-set metrics, confusion matrix, curves, misclassified examples
│   ├── predict.py             classify one image or a folder of your own photos
│   ├── explain.py             Grad-CAM heat maps and the gradcam_examples.png figure
│   ├── build_dataset.py       download, merge, de-duplicate and balance the combined dataset
│   ├── monitor.py             background RAM / CPU monitor and per-epoch timer
│   └── benchmark.py           model size, parameters, loading time, prediction speed, RAM / CPU
├── app/
│   ├── app.py                 Flask web interface (python app/app.py)
│   ├── templates/             HTML pages (home, about)
│   └── static/                CSS, JavaScript, logo
├── notebooks/
│   └── waste_classifier_colab.ipynb   the full pipeline as a Colab notebook (GPU)
├── models/                    trained model (waste_classifier.keras) and class_names.json
├── results/                   metrics.json, classification_report.txt and the charts
├── samples/real_world/        put your own photos here for the real-world test
├── tests/                     pytest test suite
└── data/                      the dataset is downloaded here automatically (not submitted)
```

## 3. Installation

Requires **Python 3.12** (64-bit). No GPU is needed: everything runs on a normal laptop CPU.

```bash
# from the WasteClassifier folder
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 4. Run the web app (demo)

The trained models are included in `models/`, so you can run the app straight away. It serves
the final (version 2) model from `models/combined/` when that exists, and otherwise falls back to
the original TrashNet model in `models/`:

```bash
python app/app.py
```

Then open **http://127.0.0.1:5000** in a browser.

1. Drag a photo onto the upload area, click to choose a file, or (on a phone) use **Take a photo**.
2. Click **Classify**.
3. The page shows the predicted material, the model's confidence, a bar for every class and a
   disposal tip. Below 60% confidence it warns that the model is unsure.
   With **Show what the model looked at** ticked (the default), a Grad-CAM heat map of the
   photo is shown as well (see section 9b).
4. The **About** page explains the approach and shows the test-set results, the confusion
   matrix, the training curves and examples of mistakes.

Supported image types: JPG, PNG, WEBP and BMP, up to 10 MB. The first classification after
starting the app takes a few seconds while the model loads; later ones take a few milliseconds.

## 5. Train the model yourself

```bash
python src/train.py          # full run with the defaults in config.py
python src/train.py --quick  # 1-minute smoke test on a small subset
python src/train.py --help   # every option (epochs, learning rates, fine-tune depth, ...)
```

The first run downloads the resized TrashNet dataset (about 43 MB) into `data/`. The best model
(lowest validation loss) is saved to `models/waste_classifier.keras`.

**On Google Colab (GPU):** open `notebooks/waste_classifier_colab.ipynb`, choose
*Runtime → Change runtime type → GPU*, and run all cells. Or upload the project and run
`!python src/train.py --stage1-epochs 30 --stage2-epochs 50`.

## 6. Evaluate

```bash
python src/evaluate.py
```

This writes the following to `results/`:

- `metrics.json` (accuracy, macro/weighted F1, per-class metrics, confusion matrix)
- `classification_report.txt`
- `confusion_matrix.png`
- `training_curves.png`
- `misclassified_examples.png`

## 7. Test on your own photos (real-world check)

```bash
python src/predict.py path/to/photo.jpg            # one image: top-3 classes
python src/predict.py                              # every image in samples/real_world/
python src/predict.py samples/real_world --csv results/real_world_predictions.csv
```

If you sort your photos into sub-folders named after the classes
(`samples/real_world/glass/…`), the script also reports accuracy on them. See
`samples/real_world/README.md`.

## 8. Run the tests

```bash
python -m pytest
```

## 9. Results

### Final model (version 2, combined dataset): the model used by the web app

Trained on 5,460 images (20 frozen + 20 fine-tuning epochs, 57 minutes on a 6-core CPU, peak
RAM 2.8 GB) and tested once on **1,170 held-out images**, 195 per class.

| Metric | Value |
|---|---|
| Test accuracy | **86.4%** |
| Macro F1 | 0.864 |
| Accuracy on real landfill photos (RealWaste test images) | 80.0% (version 1: 44.3%) |
| Small CNN trained from scratch on the same data | 43.6% |
| Time per photo on CPU | about 12 ms |

Full details: `results/combined/` and `results/experiments/experiments.json`
(run `python src/experiments.py` to reproduce the comparison experiments).

### First model (version 1, TrashNet only)

The first model was trained on a 6-core desktop CPU (TensorFlow 2.21). Training took 24 minutes:
20 epochs with the base frozen, then 28 epochs of fine-tuning, stopped early. It was evaluated
on the **380 held-out test images**, which were never used for training or model selection.

| Metric | Value |
|---|---|
| Test accuracy | **86.8%** |
| Macro F1 | 0.861 |
| Weighted F1 | 0.869 |
| Best validation accuracy, stage 1 (frozen base) | 83.6% |
| Best validation accuracy, after fine-tuning | 89.4% |

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| cardboard | 0.91 | 0.85 | 0.88 | 60 |
| glass | 0.86 | 0.83 | 0.85 | 76 |
| metal | 0.89 | 0.90 | 0.90 | 62 |
| paper | 0.88 | 0.90 | 0.89 | 89 |
| plastic | 0.86 | 0.85 | 0.86 | 73 |
| trash | 0.72 | 0.90 | 0.80 | 20 |

Half of the 50 errors are between visually similar materials: glass and plastic (13), and
cardboard and paper (12). Class weighting gives the rare trash class a high recall (90%), but
at the cost of precision (72%). See `results/confusion_matrix.png`,
`results/training_curves.png` and `results/misclassified_examples.png`.

## 9a. Resource usage (RAM, CPU, time)

`src/train.py` records RAM and CPU usage every second for the whole run and the time of every
epoch, and writes `resources_training.json` and `resources_training.png` (RAM and CPU over time,
with the start of fine-tuning marked) to `results/<dataset>/`.

```bash
python src/benchmark.py                      # the TrashNet model -> results/trashnet/
python src/benchmark.py --dataset combined   # the combined model -> results/combined/
```

The benchmark measures the model file size, the number of parameters (total, trained in stage 1,
trained after unfreezing), the loading time and RAM, the time to classify one photo (mean,
median and 95th percentile over 200 runs) and the throughput in batches of 32. It writes
`resources_inference.json` and a plain-English `resources_summary.md`.

## 9b. Explanations (Grad-CAM)

Grad-CAM (Selvaraju *et al.*, 2017) shows which regions of a photo pushed the model towards its
prediction. `src/explain.py` takes the 7 × 7 × 1280 feature map of the MobileNetV2 base, works
out how much the predicted class score (before the softmax) depends on each of its 1280 channels
(the average gradient), adds the channels up with those weights, keeps the positive part and
enlarges the 7 × 7 result to 224 × 224. Red areas influenced the prediction most, blue the least.

```bash
python src/explain.py --dataset combined --n 12
```

This writes `results/combined/gradcam_examples.png` (6 correct test images, one per class, and
6 misclassified ones, each shown as the photo and its heat map) and
`results/combined/gradcam_timing.json`. On the development laptop's CPU one heat map takes about
**0.2 s** (mean of 20 images), compared with about 14 ms for a plain prediction.

In the web app the API only computes a heat map when asked: send `explain=1` as a form field or
in the query string of `POST /api/predict`, and the JSON gains `heatmap_png` (a PNG data URL of
the overlay) and `explain_ms`. Without `explain=1` the response is unchanged.

Grad-CAM is a coarse, 7 × 7 explanation: it shows roughly *where* the model looked, not *why*,
and a sensible-looking map does not prove the prediction is right.

## 10. Dataset and licence

TrashNet by Gary Thung and Mindy Yang (Stanford CS229, 2016), MIT licence,
https://github.com/garythung/trashnet. The resized version (512 × 384 pixels) is used.

| Class | Images | Share |
|---|---|---|
| cardboard | 403 | 15.9% |
| glass | 501 | 19.8% |
| metal | 410 | 16.2% |
| paper | 594 | 23.5% |
| plastic | 482 | 19.1% |
| trash | 137 | 5.4% |
| **total** | **2,527** | |

## 10a. The larger combined dataset

TrashNet has only 137 *trash* images. `src/build_dataset.py` builds a larger, balanced dataset
with the same six classes from three sources:

| Source | Licence | Used categories |
|---|---|---|
| TrashNet (Thung and Yang, 2016) | MIT | all six |
| RealWaste (Single and Lim, 2023), UCI, DOI 10.24432/C5SS4G | CC BY 4.0 | Cardboard, Glass, Metal, Paper, Plastic, Miscellaneous Trash → trash |
| Garbage Classification, 12 classes (Hugging Face mirror) | not stated by the mirror | cardboard, brown/green/white glass → glass, metal, paper, plastic, trash |

Exact and near-duplicate photos are removed across all sources (perceptual hash, at most 4 of
64 bits different), so the same photo cannot appear in both the training and the test set.
Each class is then capped at 1,300 images (`COMBINED_CLASS_CAP` in `config.py`), keeping each
source's share. The per-class counts are in `results/combined/dataset_table.md`.

```bash
python src/build_dataset.py                  # about 1 GB of downloads the first time
python src/train.py --dataset combined       # outputs go to models/combined/ and results/combined/
python src/evaluate.py --dataset combined
python src/benchmark.py --dataset combined
```

The TrashNet model in `models/` (used by the web app) is not changed by a combined run.

## 11. Key design decisions

- **Preprocessing inside the model.** Pixel scaling (to the [-1, 1] range MobileNetV2 expects)
  and augmentation are layers of the model itself. The web app and the prediction script only
  resize the photo to 224 × 224, so they can never preprocess differently from training.
- **Class weights instead of discarding data.** Balanced weights make mistakes on the rare
  *trash* class cost more, without throwing away images from the larger classes.
- **Best-model checkpointing.** Early stopping restores the weights with the lowest validation
  loss, and the saved model is the best one across both training stages.
- **Fixed random seed (42)** so the split and the results can be reproduced.

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| The app says the model has not been trained | Run `python src/train.py`, or check that `models/waste_classifier.keras` exists |
| The dataset download fails | Download `dataset-resized.zip` from the TrashNet GitHub repository and place it in `data/` |
| Training is slow | Normal on a CPU. A full run takes about 20 to 30 minutes on a 6-core desktop CPU; use Colab for a GPU |
| `python` is not recognised | Use the full path to the virtual environment's Python, or activate the environment first |

## 13. Key references

- Selvaraju, R.R. *et al.* (2017) 'Grad-CAM: visual explanations from deep networks via
  gradient-based localization', *ICCV 2017*, pp. 618–626.
- Sandler, M. *et al.* (2018) 'MobileNetV2: inverted residuals and linear bottlenecks', *CVPR 2018*, pp. 4510–4520.
- Yang, M. and Thung, G. (2016) *Classification of trash for recyclability status*. Stanford CS229 project report.
- Yosinski, J. *et al.* (2014) 'How transferable are features in deep neural networks?', *NIPS 2014*, pp. 3320–3328.
- Kaza, S. *et al.* (2018) *What a waste 2.0*. Washington, DC: World Bank.
