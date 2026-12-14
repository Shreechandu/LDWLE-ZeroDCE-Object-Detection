# Instructions for Improving My Existing LDWLE Low-Light Object Detection Project

## Main goal

Improve my **existing project and its current architecture** so that it
is more accurate, reliable, portable, and ready for a college project
presentation. Modify the existing notebook/code rather than building a
completely different project.

## 1. Preserve the current architecture

Keep the current core pipeline unless a change is essential to fix a
demonstrated problem:

-   **ZeroDCE-style enhancement network** to enhance low-light images.
-   **SSDLite320 with MobileNetV3-Large** as the object detector, using
    pretrained weights where available.
-   The current ExDark dataset and its 12 object categories.
-   The existing training, evaluation, checkpoint, and demo workflow.

Do not replace the detector with YOLO or another model, and do not add
extra neural-network branches, attention modules, or a new architecture
just to make the project look more advanced. First improve the
correctness and performance of what is already implemented. Keep the
code understandable and explain each important change.

## 2. Fix dataset paths and make the project portable

The current notebook uses hard-coded Kaggle paths such as:

-   `/kaggle/input/datasets/shreechandunalla/ex-dark/ExDark`
-   `/kaggle/input/datasets/shreechandunalla/exdark-anno`
-   `/kaggle/working/ldwle_outputs`

These paths will not work automatically on another Kaggle account,
Google Colab, or a personal computer.

Make dataset setup configurable and portable:

1.  Create a single configuration section for the image folder,
    annotation folder, output folder, and checkpoint folder.
2.  Support common environments such as Kaggle, Google Colab, and a
    local computer without assuming that a specific path exists.
3.  Allow the user to set paths through configuration variables or a
    small setup cell. Do not silently choose an incorrect dataset path.
4.  At startup, check that the image folder and annotation folder exist
    and contain files. If not, show a clear message explaining which
    path is missing and how to configure it.
5.  Add a dataset verification step that displays:
    -   number of images found;
    -   number of annotation files/records found;
    -   number of valid and invalid annotations;
    -   class counts;
    -   a few sample images with their bounding boxes drawn.
6.  Check that image filenames match annotation filenames correctly.
    Handle extensions and filename case consistently where practical.
7.  Validate bounding boxes: convert the annotation format correctly,
    clip coordinates to image boundaries, and skip or report boxes with
    invalid dimensions or unknown classes.
8.  Keep the train/validation/test split reproducible using a fixed
    seed. Avoid duplicate images across splits.
9.  Save the split manifest and reuse it for future experiments so
    different runs are compared on the same data.
10. Do not download datasets automatically from an unverified source. If
    the dataset is absent, explain how the user can provide it.

## 3. Make training and validation scientifically reliable

The current configuration uses image size 320, batch size 4, learning
rate `1e-4`, and up to 10 epochs. The notebook creates a validation
split, but training should use validation performance to assess progress
and select the best model.

Implement the following within the existing training loop:

1.  Calculate and record average training loss for every epoch.
2.  Evaluate on the validation set at the end of every epoch, using
    evaluation mode and without gradient calculation.
3.  Track validation metrics separately from training loss.
4.  Save a **best checkpoint based on validation mAP**, not merely the
    last epoch or the lowest training loss.
5.  Also save the latest checkpoint so training can resume after
    interruption.
6.  Ensure validation does not update model weights.
7.  Restore the best validation checkpoint before final testing.
8.  Make training resumable, correctly restoring the model, optimizer,
    epoch, and best metric when possible.
9.  Do not silently skip training just because an old file named
    `ldwle_exdark_final.pth` exists. Add an explicit option to resume,
    start fresh, or evaluate an existing checkpoint.
10. Use separate, clearly named output/checkpoint folders for different
    experiments so one experiment cannot accidentally overwrite another.

## 4. Improve evaluation metrics

The current evaluation calculates class-aware precision, recall, and F1
using a confidence threshold and IoU threshold. Keep these metrics, but
do not present them as a replacement for standard object-detection mAP.

1.  Add standard detection metrics using
    `torchmetrics.detection.MeanAveragePrecision` if it can be installed
    and run in the environment.
2.  Report at least:
    -   mAP@0.5 IoU (`map_50`);
    -   mAP@\[0.5:0.95\] (`map`);
    -   precision, recall, and F1 at the chosen confidence/IoU
        thresholds;
    -   per-class results where supported.
3.  Use the correct bounding-box format (`xyxy`) and make sure
    predictions and targets have the required data types, shapes,
    labels, and device placement.
4.  Evaluate the test set only after model selection is complete. Do not
    use test metrics to choose epochs or tune settings.
5.  If TorchMetrics cannot be installed, provide a clear fallback and
    label any custom metrics accurately.
6.  Print and save the final results in a CSV or JSON file, including
    the experiment settings and checkpoint used.
7.  Never invent results or claim improvement unless the same fixed test
    split has actually been evaluated.

## 5. Improve the current enhancement and detection training

Keep the existing ZeroDCE-style enhancer and SSDLite detector. Check
whether their joint training is implemented correctly.

1.  Verify that gradients from the detection loss flow through the
    enhancer when the intention is to train both components jointly.
2.  Keep the current enhancement losses---spatial consistency, exposure
    control, color constancy, and illumination-map smoothness---but
    verify that their formulas and weights are implemented as intended.
3.  Log detection loss and enhancement loss separately, as well as the
    total loss. Do not report only a single combined number.
4.  Check that the enhancement loss is calculated on the intended
    tensors and that loss scaling does not overwhelm or negligibly
    affect the detection loss.
5.  Check for NaN/Inf losses and non-finite gradients. Print a useful
    warning and stop safely if training becomes unstable.
6.  Keep gradient clipping if it helps stability and document its value.
7.  Use mixed precision only when supported by the selected device. Make
    sure CPU execution works without CUDA-only operations.
8.  Check that all images, targets, model parameters, and loss tensors
    are on compatible devices.
9.  Keep the existing pretrained detector weights and
    classification-head setup compatible with the 12 dataset classes
    plus background.
10. Add useful progress logs without printing excessively.

## 6. Run controlled experiments instead of changing many things at once

First establish a reliable baseline using the current architecture and
fixed dataset split. Then compare one change at a time.

Suggested experiments:

-   **Baseline:** current settings (320 image size, batch size 4,
    learning rate `1e-4`, up to 10 epochs).
-   **Learning-rate experiment:** compare `1e-4` with `5e-5`.
-   **Training-duration experiment:** compare 10 epochs with up to 20
    epochs, using validation mAP and early stopping or patience if
    appropriate.
-   **Image-size experiment:** test a larger size such as 480 only if
    the available GPU memory allows it; adjust batch size if needed.

For each experiment, keep the dataset split, evaluation method,
confidence settings, and test set identical. Record the settings and
results in a comparison table. Do not assume a setting is better until
validation results support it. Select the final model using validation
performance, then evaluate it once on the test set.

Do not introduce a new enhancement module or a new detection
architecture as part of these initial experiments. The priority is to
make the existing system correct and measurable.

## 7. Improve inference and the demo

1.  Ensure inference loads the selected best checkpoint, not an
    arbitrary older checkpoint.
2.  Ensure the same preprocessing and image-size conventions are used in
    training and inference.
3.  Check that predicted boxes are mapped correctly to the original
    image dimensions.
4.  Make confidence threshold and image-size settings configurable.
5.  Handle missing images, invalid image files, missing checkpoints, and
    unsupported devices with clear error messages.
6.  Keep the optional API/demo working, but do not let demo code run
    automatically during model training.
7.  Keep data and output paths configurable so the demo works on another
    device after the user sets the paths.

## 8. Improve reproducibility and code quality

-   Set seeds for Python, NumPy, and PyTorch where applicable.
-   Print the selected device and whether CUDA/mixed precision is
    active.
-   Record package versions and experiment configuration.
-   Separate configuration, dataset checks, training, validation,
    testing, and inference into clear notebook sections or functions.
-   Avoid duplicate code and unexplained magic numbers.
-   Save training history and metric outputs to files.
-   Provide a short setup section explaining required packages, how to
    attach or place the dataset, how to configure paths, how to train,
    how to resume, and how to evaluate.
-   Make the notebook fail with actionable messages rather than cryptic
    path or tensor errors.
-   Do not include personal usernames or account-specific paths as
    mandatory settings.

## 9. Requirements for the final modified project

When finished, provide:

1.  The modified notebook/code, preserving the existing project
    structure as much as possible.
2.  A concise list of what was changed and why.
3.  Exact instructions for configuring the dataset paths on Kaggle,
    Colab, and a local computer.
4.  Instructions for starting fresh training, resuming training,
    evaluating the best checkpoint, and running the demo.
5.  A clear note of anything that could not be tested in the current
    environment.
6.  A results table containing only metrics actually obtained by running
    the code.

Before making changes, inspect the existing code and identify the real
issues. Avoid rewriting working sections unnecessarily. Run lightweight
checks where possible, and do not claim that full training or evaluation
succeeded unless it actually ran.

**Priority order:** (1) portable dataset configuration and validation,
(2) correct training/checkpoint behavior, (3) reliable validation mAP
and test metrics, (4) controlled hyperparameter experiments, (5)
inference/demo reliability. Preserve the existing ZeroDCE +
SSDLite/MobileNetV3 architecture throughout these improvements.
