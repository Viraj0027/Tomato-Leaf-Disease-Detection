# Details

Extra notes for anyone who wants to repeat the tests or the training. The short version is in the [README](../README.md).

## Repeat the tests and training

First install the project on your computer, as shown in the README. Training is much faster on a GPU.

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

## More results

| Test | Photos | First model | Improved model |
|---|---:|---:|---:|
| PlantVillage validation | 927 | 94.5% | 92.2% |
| **Field: raw photos, cleaned (main test)** | 358 | 51.4% | **68.7%** |
| Field: raw photos | 427 | 48.5% | 66.0% |
| Field: augmented test folder (original experiment) | 360 | 50.3% | 60.0% |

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
