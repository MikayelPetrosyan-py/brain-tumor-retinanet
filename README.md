# Brain Tumor Object Detection

RetinaNet with a ResNet50 backbone for MRI tumor bounding-box detection using KerasHub. The notebook checks YOLO annotations, builds the TensorFlow input pipeline, trains a frozen-backbone stage, optionally fine-tunes, and visualizes predictions.

## Project contents

- `brain_tumor_retinanet.ipynb` — the end-to-end training and inference workflow.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes MRI datasets, model weights, and generated outputs.

MRI images, label files, trained weights, and notebook outputs are intentionally kept out of this repository.

## Dataset layout

Place these folders beside the notebook (or update `DATASET_PATH` and `FOLDERS` in the configuration cell):

```text
axial_t1wce_2_class/
  images/
  labels/
coronal_t1wce_2_class/
  images/
  labels/
sagittal_t1wce_2_class/
  images/
  labels/
```

YOLO label rows use `class_id x_center y_center width height`, with normalized coordinates. Every image must have a matching `.txt` file; an empty file represents an image with no tumor boxes. Missing labels are excluded from the split, while malformed rows stop processing.

Before training, inspect each dataset YAML file and set `TUMOR_CLASS_ID` to the positive/tumor class. The notebook defaults to class `1`, but the dataset's mapping must be checked first.

## Setup and run

Use Python with TensorFlow, Keras 3, and KerasHub. From the project root:

```bash
python -m pip install -r requirements.txt
```

Open `brain_tumor_retinanet.ipynb` from this folder, restart the kernel after installing dependencies, and run the cells in order. The COCO preset downloads on first use and requires an internet connection.

The defaults (320 × 320 images, batch size 2, one stage-one epoch, no fine-tuning) are intended for a quick CPU-oriented run-through. Adjust `IMG_SIZE`, `BATCH_SIZE`, `STAGE1_EPOCHS`, and `RUN_FINE_TUNING` for a suitable training environment.

Weights and configuration are written to `brain_tumor_retinanet_outputs/`, which is ignored by Git.

## Evaluation notes

- The notebook uses an image-level train/validation/test split. If patient identifiers are available, split by patient so slices from one person cannot appear in multiple partitions.
- `model.evaluate()` reports loss, not mAP. Use detection metrics such as mAP@0.5, precision, and recall for a meaningful evaluation.
- This is a research and training project, not a medical diagnostic tool. Predictions are not suitable for clinical decisions.

## Reference

[KerasHub RetinaNet object detection guide](https://keras.io/keras_hub/guides/object_detection_retinanet/)