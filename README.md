# Tomato Leaf Disease Detection

This project looks at a photo of a tomato leaf and says which disease it has: Early Blight, Late Blight or Septoria Leaf Spot.

The model was trained mostly on clean lab photos and then tested on real-field photos from a different source, to see how well it holds up outside the lab.

## How to run it

The easiest way is Google Colab. You don't have to install anything.

1. [Open the notebook in Colab](https://colab.research.google.com/github/Viraj0027/Tomato-Leaf-Disease-Detection/blob/main/notebooks/Live_Demo.ipynb)
2. Click **Runtime → Run all**
3. Go to step 5, click **Choose Files** and pick a tomato leaf photo (JPG or PNG)

The answer shows up below the photo. If the model's score is under 70%, it says "Not sure".

To run it on your own computer (Windows, Python 3.11):

```
git clone https://github.com/Viraj0027/Tomato-Leaf-Disease-Detection.git
cd Tomato-Leaf-Disease-Detection
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src/predict.py examples/2_septoria.jpg
```

The last command should say Septoria Leaf Spot, about 86%. To try your own photo, change the file name at the end.

## How it works

1. The photo is resized to 224 × 224.
2. EfficientNetB0, a ready-made network, picks out the patterns in the leaf.
3. A small classifier on top turns those patterns into a score for each disease.
4. The highest score is the answer.

Training was done in two steps. First only the new classifier was trained, then the later half of EfficientNetB0 was trained too, at a much slower rate. The training photos were also randomly cropped, turned, blurred and changed in brightness and colour, so they look more like photos taken on a phone.

## Results

The test photos are real-field photos from a different dataset, and none of them were used for training.

| | First model | Improved model |
|---|---|---|
| Accuracy on 358 field photos | 51.4% | **68.7%** |
| Early Blight found | 46% | 51% |
| Late Blight found | 86% | 93% |
| Septoria found | 31% | 65% |

The first model got 94.5% on clean lab photos but only about half of the field photos right. Lab photos show one leaf on a plain background. Field photos have soil, hands, shadows and other leaves.

Adding 145 field-style photos to the training helped the most. Many photos in that dataset (PlantDoc) were also in the test set, so 201 of its 348 photos were left out. Otherwise the score would have looked better than it really is.

![Lab photos on top, field photos below](results/lab_vs_field_samples.png)

This chart shows what the improved model answered for each disease. The diagonal boxes are the correct answers.

<img src="results/improved/raw_field_test_clean/confusion_matrix.png" alt="Confusion matrix of the improved model on field photos" width="520">

## What still goes wrong

- Early Blight is often confused with Late Blight.
- It only knows these three diseases, so it can't tell you if a leaf is healthy.
- Some labels in the test dataset look wrong, and no plant expert has checked them.

Some photos it got wrong:

![Photos the model got wrong](results/improved/raw_field_test_clean/mistakes.png)

## What could be done next

- Collect more field photos, especially of Early Blight
- Ask a plant expert to check the labels
- Add healthy leaves and more diseases

## What was used

**Ready-made:** EfficientNetB0 and MobileNetV2 (pretrained on ImageNet), TensorFlow/Keras, and three public datasets.

**Built for this project:** the data preparation, the classifier on top of the pretrained model, the training steps, the field test, and a check that no test photo ended up in the training set.

**Datasets**
- Training: [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) (CC BY-SA 3.0) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (CC BY 4.0)
- Testing: [Tomato leaf dataset from Pakistan](https://doi.org/10.17632/3mbnb82mxd.2) by Malik, Ali and Ali (CC BY 4.0)

## More

- One-page report: [PDF](docs/Tomato_Leaf_Disease_Report.pdf) or [Word](docs/Tomato_Leaf_Disease_Report.docx)
- How to repeat the training and tests: [docs/DETAILS.md](docs/DETAILS.md)

Viraj Navasare
