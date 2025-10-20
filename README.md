# Human Detection for Search and Rescue (SAR) on Edge Devices

## Project Odin: SSD MobileNet V2 FPN-Lite (512x512)

This project implements a robust, real-time Human Detection model designed for deployment on edge AI accelerators (Hailo-8/Coral TPU) in drone-based Search and Rescue (SAR) missions. The methodology focuses on maximizing accuracy for small and distant objects captured by wide-angle drone cameras.

---

## 1. Key Achievements and Performance

The model successfully corrected severe **Feature Bias** (mistaking pavement/scooters for humans) and optimized for high performance.

| Metric | Pre-Correction (320x320) | **Final Optimized (512x512)** | Performance Gain |
| :--- | :--- | :--- | :--- |
| **Practical Accuracy (mAP@0.50 IoU)** | 55.6% | **70.1%** | **+14.5 pp** |
| **Small Object mAP (Area < 32²)** | 5.4% | **12.9%** | **+7.5 pp** |
| **Total Steps Run** | 20,000 | **30,000** | — |
| **Deployment Target FPS** | — | **50 - 100 FPS** (Projected on Hailo-8) | — |

## 2. Core Technical Strategy

The model's success is based on a dual hardware/software strategy:

### A. High-Resolution Retraining

The model was retrained at a high $\mathbf{512 \times 512}$ resolution (up from $320 \times 320$). This provided $2.56$ times more pixel data, which was essential for the model to distinguish true human profiles from complex background clutter and correct the wide-angle distortion.

### B. Tiling & Multi-Stage Filtering (Inference Pipeline)

To ensure high **Recall** (finding all humans) and low **False Positives (FP)**, the inference uses an aggressive post-processing pipeline:

1.  **Tiling/Slicing:** The high-resolution image is sliced into overlapping $\mathbf{512 \times 512}$ patches. This makes small targets appear relatively larger to the network, boosting accuracy.
2.  **Confidence Filter:** The threshold is set low ($\mathbf{0.45}$) to ensure even marginal but real human targets are captured (maximizing **Recall** for SAR).
3.  **Normalized Area Filter:** A critical defense against noise. Any detected bounding box with a Normalized Area below $\mathbf{0.00005}$ (representing pixel dust or small structural noise) is immediately discarded, improving **Precision**.

---

## 3. Project Setup and Directory Structure

The project uses the standard TensorFlow Object Detection API structure.

### Prerequisites

* **OS:** Ubuntu / Linux (64-bit)
* **Python:** 3.8 - 3.10
* **Dependencies:** TensorFlow 2.13.0, NumPy, Pillow, etc.

### Key Folders

| Folder | Content |
| :--- | :--- |
| `models/research/` | **Working directory** for all training/export scripts. |
| `object_detection/annotations/` | Contains `train.record`, `test.record`, and `humans_label_map.pbtxt`. |
| `object_detection/models/ssd_mobilenet_v2_fpnlite_512x512/` | Stores the downloaded, pre-trained base checkpoint (`ckpt-0` files). |
| `object_detection/exported-models/my_human_detector/` | **Training Output** (Saved checkpoints and logs up to Step 30,000). |
| `object_detection/exported-models/final_human_detector_512_graph/` | **Final Model Export** (SavedModel format). |

## 4. Key Project Commands

### A. Training & Resumption

This command launches the final high-resolution training run:

```bash
# Must be run from the 'models/research' directory
python object_detection/model_main_tf2.py \
  --model_dir=../../object_detection/exported-models/my_human_detector \
  --pipeline_config_path=pipeline_512.config \
  --alsologtostderr
