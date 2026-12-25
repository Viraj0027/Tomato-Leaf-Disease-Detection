# Tomato Leaf Disease Detection

I trained a model to tell three tomato leaf diseases apart from a photo: **Early Blight**, **Late Blight** and **Septoria Leaf Spot**. Then I tested it on field photos from a completely different source.

It scored **94.5%** on lab-style validation photos and only **50.3%** on field photos. With three classes, random guessing would give about 33%, so it has learned something, but it is not good enough to use on a real farm. Most of this README is about why.

The one-page note is here: [PDF](docs/Tomato_Leaf_Disease_Report.pdf) / [Word](docs/Tomato_Leaf_Disease_Report.docx)

## The data

| | Used for | Early Blight | Late Blight | Septoria | Total |
|---|---|---|---|---|---|
| PlantVillage | Training | 785 | 1534 | 1434 | 3753 |
| PlantVillage | Validation | 215 | 375 | 337 | 927 |
| Pakistan dataset | Field test only | 120 | 120 | 120 | 360 |

PlantVillage photos show one leaf on a plain background. The field photos have hands, soil, shadows and overlapping leaves. You can see the difference here, with training photos on top and field photos below:

![Training photos compared with field photos](results/lab_vs_field_samples.png)

The field photos were never used for training or for choosing the model. I also compared file hashes to make sure no field image was an exact copy of a PlantVillage one, and found none.

## What I did

1. Split PlantVillage using its published train/test lists, and used the test list as my validation set.
2. Resized the images to 224 × 224 and added random flips, rotation, zoom and contrast during training.
3. Used class weights, because Early Blight has about half as many photos as the other two.
4. Took MobileNetV2 pretrained on ImageNet, froze it, and trained a small classifier on top. Best validation accuracy: **91.48%**.
5. Unfroze the last 30 layers (keeping batch normalisation frozen) and fine-tuned with a much smaller learning rate. Validation accuracy went up to **94.50%**.
6. Ran the final model on the 360 field photos.

I trained it in Google Colab on a free GPU.

## Results on field photos

**181 correct, 179 wrong.**

| Disease | Correct | Precision | Recall | F1 |
|---|---|---|---|---|
| Early Blight | 53 / 120 | 50.0% | 44.2% | 46.9% |
| Late Blight | 111 / 120 | 46.8% | 92.5% | 62.2% |
| Septoria Leaf Spot | 17 / 120 | 100% | 14.2% | 24.8% |

<img src="results/field_confusion_matrix.png" alt="Confusion matrix for the field test" width="560">

### What worked

- Transfer learning worked well on PlantVillage, even with a small model and only 10 epochs per stage.
- Fine-tuning helped: about 3 percentage points more on validation.

### What didn't work, and why

- **It says "Late Blight" far too often.** It gave that answer for 237 of the 360 photos. So the 92.5% recall for Late Blight looks better than it is: when the model says Late Blight, it is right less than half the time.
- **It misses most Septoria.** It found only 17 of 120. My best guess is that the small Septoria spots are clear in a close-up of one leaf, but get lost in a busy field photo resized to 224 × 224.
- **It is confident even when it is wrong.** 105 of the 179 wrong answers had a confidence of 90% or more, so the confidence score can't be trusted on field photos.

I think the main reason is domain shift: the model learned from clean, single-leaf photos and was then tested on something that looks very different. I haven't run an experiment to prove it.

### A few it got wrong

![Field photos the model misclassified](results/misclassified_images.png)

Every field prediction is in [`results/field_predictions.csv`](results/field_predictions.csv).

## Problems with the field test set

- **The 360 photos are not 360 different photos.** I used the test folder from the dataset's "Augmented" version. Going by the file names, it has 101 original photos and 259 edited copies of them. On the 101 originals alone, the model gets 53 right (52.5%), so the conclusion stays the same, but the test is smaller than it looks.
- **Some labels look doubtful.** A few files in the Septoria folder have names like `tomato-early-blight-...`. One photo name also appears under both Early Blight and Late Blight. I left the labels as they came, so some "mistakes" may not be the model's fault. There are too few of these to explain the whole drop.

## What I would do next

1. Test on the dataset's raw photos instead of the augmented ones, after checking the labels.
2. Add some field photos to training, making sure copies of the same photo never end up in both training and test.
3. Crop to the leaf first, or use a larger input size, so small spots aren't lost.
4. Add an "I'm not sure" option instead of always forcing one of three answers.

## How to run it

You need a Google account. Everything runs in Colab.

1. Download the two datasets:
   - [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage): the colour images for the three tomato classes
   - [Tomato Leaf Disease Classification Dataset in Pakistan](https://data.mendeley.com/datasets/3mbnb82mxd/2): from `Augmented Dataset/test`, the three folders listed below
2. Arrange them like this and zip the `Dataset` folder as `Dataset.zip`:

   ```
   Dataset/
   ├── PlantVillage/
   │   ├── Tomato___Early_blight/
   │   ├── Tomato___Late_blight/
   │   └── Tomato___Septoria_leaf_spot/
   └── Field_Test/
       ├── Tomato_Early_Blight/
       ├── Tomato_leaf_late_blight/
       └── Tomato_septora_leaf_spot/
   ```

   (`septora` is how the original dataset spells it, and the code expects that.)
3. Upload `Dataset.zip` to the top level of your Google Drive.
4. Open [`notebooks/Tomato_Leaf_Disease_Classification.ipynb`](notebooks/Tomato_Leaf_Disease_Classification.ipynb) in Colab and choose **Runtime → Change runtime type → GPU**.
5. Choose **Runtime → Run all** and allow access to Drive when asked.

At the end it downloads a zip with the model, charts and predictions. Your numbers may differ slightly from mine. The images aren't in this repo because of their size. I used TensorFlow 2.22.0; the other packages are in `requirements.txt`.

If you only want the trained model, it is in [`models/final_model.keras`](models/final_model.keras). It takes 224 × 224 RGB images with pixel values from 0 to 255, since the scaling is built in. The class order is in `models/class_names.json`.

## What was ready-made and what I did

**Ready-made**
- MobileNetV2 with ImageNet weights
- TensorFlow/Keras, scikit-learn, pandas and matplotlib
- Both datasets, and PlantVillage's published train/test split

**My work**
- Choosing the crop, the diseases and a separate field dataset
- The notebook: data pipeline, classifier head, two-stage training, field evaluation and error analysis
- Running the experiments and checking the results

**AI help**
- I used ChatGPT for guidance while writing the notebook code.
- I used Claude to organise this repo, draft this README and double-check the numbers against my saved predictions. That check is also where the repeated photos and doubtful labels came up.

## Credits

- **PlantVillage:** Mohanty, Hughes and Salathé (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science. [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419). Listed as CC BY-SA 3.0 on Hugging Face.
- **Field photos:** Malik, Ali and Ali (2026), *Tomato Leaf Disease Classification Dataset in Pakistan*, Mendeley Data, V2. [doi:10.17632/3mbnb82mxd.2](https://doi.org/10.17632/3mbnb82mxd.2). CC BY 4.0.

Made by Viraj Navasare
