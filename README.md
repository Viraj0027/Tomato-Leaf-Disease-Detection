# Tomato Leaf Disease Detection

This project classifies tomato leaf photos into three diseases: **Early Blight**, **Late Blight** and **Septoria Leaf Spot**. It is tested on field photos from a different dataset than the training photos.

**Main result:** the first model scored 94.5% on PlantVillage validation photos but only 51.4% on field photos. After adding 145 field-style training photos, stronger image changes and a newer network, field accuracy rose to **68.7%** on the same photos. It is still a learning prototype and not reliable enough for farm use.

One-page report: [PDF](docs/Tomato_Leaf_Disease_Report.pdf) / [Word](docs/Tomato_Leaf_Disease_Report.docx)

## How to run

### Option 1: Google Colab (easiest)

You only need a Google account. There is nothing to install and no dataset to download.

1. **[Click here to open the notebook in Colab](https://colab.research.google.com/github/Viraj0027/Tomato-Leaf-Disease-Detection/blob/main/notebooks/Live_Demo.ipynb)**.
2. In the menu, choose **Runtime → Run all**. If Colab shows a warning that the notebook is from GitHub, choose **Run anyway**.
3. Wait until five sample photos appear with their answers.
4. Go to **step 5** of the notebook, click **Choose Files** and pick one or more tomato leaf photos (JPG or PNG).
5. The answer and the score for each disease appear below each photo. To try more photos, run the step 5 cell again.

### Option 2: Your own computer

You need [Git](https://git-scm.com/downloads) and Python 3.11. These commands are for Windows.

```
git clone https://github.com/Viraj0027/Tomato-Leaf-Disease-Detection.git
cd Tomato-Leaf-Disease-Detection
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src/predict.py examples/2_septoria.jpg
```

The last line should print `Septoria Leaf Spot` with a score of about 86%. To test your own photo, replace `examples/2_septoria.jpg` with its path.

On Mac or Linux, use `python3.11 -m venv .venv` and `.venv/bin/python` instead.

### What the answer means

- The answer is the disease with the highest score.
- **"Not sure"** means the highest score is below 70%.
- The model knows only these three diseases, so please use photos of one of them. It cannot recognise a healthy leaf.
- Some answers will be wrong: it gets about 69 of 100 field photos right.

### Files

| File | What it does |
|---|---|
| `notebooks/Live_Demo.ipynb` | Runs the improved model on new photos |
| `notebooks/Tomato_Leaf_Disease_Classification.ipynb` | Original Colab training run of the first model |
| `src/train_improved.py` | Trains the improved model |
| `src/make_field_train.py` | Leaves out training photos that also appear in the test set |
| `src/evaluate.py` | Tests a model on the field photos |
| `src/predict.py` | Predicts the disease in a photo |
| `models/final_model.keras` | The improved model |
| `app.py` | Optional web page version of the demo |

## Results

| Test | Photos | First model | Improved model |
|---|---:|---:|---:|
| PlantVillage validation | 927 | 94.5% | 92.2% |
| **Field: raw photos, cleaned (main test)** | 358 | 51.4% | **68.7%** |
| Field: raw photos | 427 | 48.5% | 66.0% |
| Field: augmented test folder (original experiment) | 360 | 50.3% | 60.0% |

Recall on the main test (the share of each disease's photos that the model got right):

| Disease | First model | Improved model |
|---|---:|---:|
| Early Blight | 46.3% | 50.9% |
| Late Blight | 86.4% | 93.2% |
| Septoria Leaf Spot | 30.6% | 64.6% |

Septoria improved most. Early Blight is now the weakest class and is often mistaken for Late Blight:

![Confusion matrix of the improved model on cleaned field photos](results/improved/raw_field_test_clean/confusion_matrix.png)

Some photos the improved model got wrong:

![Wrong predictions of the improved model on field photos](results/improved/raw_field_test_clean/mistakes.png)

### How well "Not sure" works

The demo says "Not sure" when the top score is below 70%. That limit was picked by hand. On the main field test it caught 70 of 112 wrong answers, but it also hid 86 of 246 correct ones. Of the 202 photos it still answered, 79.2% were right.

### How the improved model was chosen

Versions were compared on the 145 PlantDoc training photos, each time scoring photos that version had not trained on. The field test photos were not used for this choice, and the chosen model was tested on them once.

| Version | Accuracy on held-out PlantDoc photos |
|---|---:|
| First model | 56.6% |
| EfficientNetB0, PlantVillage only, stronger image changes | 62.1% |
| MobileNetV2 with PlantDoc photos | 76.6% |
| **EfficientNetB0 with PlantDoc photos (chosen)** | **82.8%** |

### Overlap between the datasets

PlantDoc and the field test dataset share many photos. Of 348 PlantDoc photos, 201 matched or closely resembled a test photo, so they were left out of training (`src/make_field_train.py`). Two more had contradictory file names. Without this step the test score would have been misleadingly high.

The improvement is larger on test photos that also appear in PlantDoc (49.7% to 74.1%, 185 photos) than on the others (53.2% to 63.0%, 173 photos). The first group looks more like the new training photos, even though none of those exact photos were used.

### Why there are three field tests

- The first test used the dataset's `Augmented Dataset/test` folder. Its 360 files are edited copies of only about 97 photos (estimated from file names), so it is less varied than it looks.
- The raw folder has 427 original files for these three diseases, so it is a fairer test.
- The raw folder still has repeated files, and some photos are filed under two diseases or have a file name that mentions another disease or crop. The cleaned test removes 69 files: 46 with contradictory labels and 23 extra copies.
- The cleaning rules use only file contents and file names, not model predictions. They are in `clean_field_images()` in `src/preprocess.py`. No plant expert checked the labels, so some errors probably remain.

## Repeat the tests and training (optional)

The demo does not need any of this. First do the setup in [Option 2](#option-2-your-own-computer). Training is much faster on a GPU.

**1. Get the photos**

- **PlantVillage:** from [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), copy the three tomato folders below from `raw/color`.
- **Field test photos:** download [Tomato Leaf Disease Classification Dataset in Pakistan](https://data.mendeley.com/datasets/3mbnb82mxd). Copy the contents of `Dataset (raw)` into `Field_Raw`. To repeat the original test, copy the contents of `Augmented Dataset/test` into `Field_Test`.
- **PlantDoc** (only for training again): download [PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) and copy its `train` and `test` folders into `PlantDoc`.

```
Dataset/
  PlantVillage/
    Tomato___Early_blight/
    Tomato___Late_blight/
    Tomato___Septoria_leaf_spot/
  Field_Raw/
  Field_Test/
  PlantDoc/
```

Folders for other classes, such as healthy leaves, are ignored.

**2. Test the saved models on field photos**

```
.venv\Scripts\python src/evaluate.py --field-dir Dataset/Field_Raw --clean --out outputs/raw_clean
.venv\Scripts\python src/evaluate.py --field-dir Dataset/Field_Raw --clean --model models/baseline_model.keras --out outputs/baseline
```

**3. Train again**

```
.venv\Scripts\python src/make_field_train.py
.venv\Scripts\python src/train_improved.py
```

The first command picks the PlantDoc photos that are not in the test data. The new model is saved in `outputs/` and does not replace the saved one. Scores will vary a little between runs.

`.venv\Scripts\python src/train.py` trains the first model. Its original Colab run, with outputs, is in `notebooks/`.

## How it works

**First model** (`src/train.py`): MobileNetV2 with a new classifier, trained on 3,753 PlantVillage photos with light flips, rotation, zoom and contrast changes. The last 30 layers were then fine-tuned.

**Improved model** (`src/train_improved.py`):
1. Half of every training batch is PlantVillage and half is PlantDoc, with equal numbers of each disease.
2. Photos are strongly cropped, turned, blurred and changed in light and colour, to imitate phone photos.
3. A new classifier is trained on top of EfficientNetB0, then the later half of the network is fine-tuned with a smaller learning rate.
4. Label smoothing discourages very high scores. Wrong answers scoring 95% or more fell from 78 to 1 on the main test.

## Ready-made parts and what was built

**Ready-made**
- MobileNetV2 and EfficientNetB0 with ImageNet weights, from Keras
- TensorFlow/Keras, scikit-learn, pandas, Matplotlib and Gradio
- PlantVillage photos and their published train/test split
- PlantDoc photos (training) and the Pakistan field photo dataset (testing)

**Built for this project**
- Choice of crop, diseases and datasets
- Data pipeline, classifier layers, two-stage training and field evaluation
- Overlap check between the training and test photos

## Limits

- The model always chooses one of three diseases. It cannot recognise a healthy leaf or any other disease.
![Training photos (top) compared with field photos (bottom)](results/lab_vs_field_samples.png)

- PlantVillage photos have plain backgrounds, while field photos have hands, soil, shadows and many leaves. Adding field-style training photos helped a lot, which suggests this difference caused much of the first drop.
- Many file names in the field dataset look like photos collected from websites, so they may not all come from farms in Pakistan.

## Data sources

- PlantVillage: Mohanty, Hughes and Salathé (2016), [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419). Split files from [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), licence CC BY-SA 3.0.
- PlantDoc: Singh et al. (2020), [arXiv:1911.10317](https://arxiv.org/abs/1911.10317), [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset), licence CC BY 4.0.
- Field test photos: Malik, Ali and Ali (2026), Tomato Leaf Disease Classification Dataset in Pakistan, Mendeley Data, V2, [doi:10.17632/3mbnb82mxd.2](https://doi.org/10.17632/3mbnb82mxd.2), licence CC BY 4.0. The five photos in `examples/` are from this dataset.

Made by Viraj Navasare
