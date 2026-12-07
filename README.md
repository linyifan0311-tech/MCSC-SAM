# MCSC-SAM

**MCSC-SAM** is an end-to-end open-source toolbox designed for smart agriculture and high-throughput crop phenotyping. By deeply integrating object detection (YOLO), foundation segmentation models (SAM / SAM 3), and 2D-3D cross-modal processing, this repository provides a complete pipeline ranging from **field plot cropping, fine canopy segmentation, 3D point cloud denoising and filtering, multi-dimensional phenotypic trait extraction (e.g., Leaf Area Index [LAI], plant height, vegetation indices) to final yield prediction**, along with a Qt-based Graphical User Interface (GUI).

## ✨ Key Features

* **End-to-End Modular Pipeline**: Built-in `Step 1` to `Step 9` scripts covering the entire research and production workflow from raw data preprocessing to yield inference.
* **Multi-Generation Foundation Model Support**: Integrates both `Segment Anything (SAM)` and `SAM 3` frameworks, combined with the custom `MCSC-SAM` algorithm to boost segmentation accuracy in complex field backgrounds.
* **2D Image & 3D Point Cloud Synergy**: Equipped with coordinate transformation utilities (`coordinate_utils.py`), supporting mask-guided point cloud segmentation, cropping, ground filtering, and canopy top outlier removal.
* **Automated Multi-Trait Extraction**: Automatically computes Leaf Area Index (LAI), maximum plant height, various vegetation indices, and composite phenotypic traits.
* **Yield Prediction Modeling**: Includes complete scripts for training (`step9_yield_train.py`) and inference (`step9_yield_infer.py`) of crop yield prediction models.
* **Desktop Graphical User Interface (GUI)**: Provides `qt.py` for an intuitive visual workflow, lowering the barrier for non-programmers to perform interactive processing and result visualization.

## 📂 Project Structure

```text
mcsc-sam/
├── qt.py                             # Entry point for the Qt-based GUI
├── coordinate_utils.py               # 2D image & 3D point cloud / geo-coordinate utilities
├── pre_generate_polygon.py           # [Preprocessing] Generate Region of Interest (ROI) polygons
├── pre_polygon_crop.py               # [Preprocessing] Polygon-based image/point cloud cropping
│
├── step1_yolo_mask.py                # [Step 1] Initial object detection & mask generation via YOLO
├── step2_divide_pointcloud.py        # [Step 2] Point cloud spatial partitioning
├── step3_MCSC_SAM.py                 # [Step 3] Core MCSC-SAM fine-grained segmentation algorithm
├── step4_HSV_divide.py               # [Step 4] Vegetation/background separation in HSV color space
├── step5_edge_remove.py              # [Step 5] Edge noise and artifact removal
├── step6_crop_pointcloud.py          # [Step 6] Mask-guided precise point cloud cropping
├── step7_remove_pc_ground.py         # [Step 7a] Point cloud ground filtering and removal
├── step7_remove_pc_top.py            # [Step 7b] Canopy top outlier removal
├── step8_LAI.py                      # [Step 8a] Leaf Area Index (LAI) calculation
├── step8_max_height_calculator.py    # [Step 8b] Maximum plant height calculation
├── step8_plant_index.py              # [Step 8c] Vegetation index calculation
├── step8_multi_traits_calculator.py  # [Step 8d] Multi-trait comprehensive calculation
├── step8_traits.py                   # [Step 8e] Phenotypic traits aggregation and export
├── step9_yield_train.py              # [Step 9a] Yield prediction model training
├── step9_yield_infer.py              # [Step 9b] Yield prediction model inference
│
├── sam3/                             # SAM 3 core models, training, evaluation, and agent modules
├── segment_anything_main/            # Segment Anything (SAM 1) source code and fine-tuning scripts
├── scripts/                          # Helper scripts for evaluation and data preparation
├── pyproject.toml                    # Project dependencies and build configuration
└── MANIFEST.in                       # Package manifest file
```

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/linyifan0311-tech/mcsc-sam.git
cd mcsc-sam
```

### 2. Create a Virtual Environment (Conda Recommended)

```bash
conda create -n mcsc-sam python=3.12 -y
conda activate mcsc-sam
```

### 3. Install Dependencies

Please install [PyTorch](https://pytorch.org/get-started/locally/) matching your CUDA version first, then install the project dependencies:

```bash
# Install core project dependencies (refer to pyproject.toml)
pip install -e .

# Optional: Install the SAM 1 submodule if needed
cd segment_anything_main
pip install -e .
cd ..
```

> **Note**: Running the GUI and point cloud modules may require additional packages such as `PyQt5` (or `PyQt6` / `PySide6`), `ultralytics`, `open3d`, and `opencv-python`. Please install them according to `pyproject.toml` or runtime prompts.

### 4. Model Weights Preparation

Download the required pretrained weights and place them in the designated directories (*please update the file paths in the scripts accordingly*):

* YOLO pretrained/custom weights (`*.pt`)
* SAM / SAM 3 pretrained checkpoints

## 📦 Dataset

The official UAV citrus orchard dataset (`dataset.zip`, ~1.69 GB) is hosted on [**GitHub Releases**](https://github.com/linyifan0311-tech/MCSC-SAM/releases). Please download `dataset.zip` under **Assets** (rather than the auto-generated `Source code` archives) and extract it to the repository root:

```text
dataset/
├── cross-plot/
│   ├── train/
│   │   ├── images/              # 1024×1024 RGB patches
│   │   └── masks/               # Pixel-aligned binary canopy masks
│   ├── val/
│   │   ├── images/              # Validation RGB patches
│   │   └── masks/               # Corresponding binary canopy masks
│   └── test/
│       ├── P1.png               # Full-scene orthomosaic for end-to-end evaluation
│       └── P1_real_mask.png     # Full-scene ground-truth binary mask
├── cross-region/                # Same train/val (patches) and test (full-scene) layout
├── cross-time/                  # Same train/val (patches) and test (full-scene) layout
└── P4/                          # Plot 4 data used for downstream yield prediction
```

* **`train/` & `val/`**: Cropped `1024 × 1024` RGB patches (`images/`) paired with identically named binary canopy masks (`masks/`).
* **`test/`**: Full-scene plot orthomosaics and global ground-truth masks stored directly without subfolders for full-scene sliding-window evaluation.
* **`P4/`**: Zhangzhou Plot 4 orchard data used for downstream phenotypic trait extraction and exploratory yield prediction.
* **GeoTIFF & 3D Point Clouds**: Due to GitHub Releases file size limits, `dataset.zip` contains `.png` imagery and masks only. Raw GeoTIFF orthomosaics (`.tif`) and 3D `.las` point clouds are available upon reasonable request.

## 🚀 Quick Start

### Option 1: Launch the Graphical User Interface (GUI)

To run the pipeline interactively via the desktop interface:

```bash
python qt.py
```

### Option 2: Step-by-Step Command Line Execution

#### 0. Data Preprocessing (Optional)

Generate ROI polygons and perform initial cropping:

```bash
python pre_generate_polygon.py
python pre_polygon_crop.py
```

#### 1. Image Segmentation & Point Cloud Extraction (Step 1 - Step 7)

Run segmentation, color filtering, edge denoising, and point cloud filtering sequentially:

```bash
python step1_yolo_mask.py
python step2_divide_pointcloud.py
python step3_MCSC_SAM.py
python step4_HSV_divide.py
python step5_edge_remove.py
python step6_crop_pointcloud.py
python step7_remove_pc_ground.py
python step7_remove_pc_top.py
```

#### 2. Phenotypic Trait Extraction (Step 8)

Execute the corresponding scripts to compute target traits:

```bash
python step8_LAI.py
python step8_max_height_calculator.py
python step8_plant_index.py
python step8_multi_traits_calculator.py
python step8_traits.py
```

#### 3. Yield Prediction (Step 9)

Train the yield prediction model and run inference:

```bash
# Model training
python step9_yield_train.py

# Model inference
python step9_yield_infer.py
```

> **Tip**: Please check the configuration variables or argument parsers at the top of each `.py` script to set your input/output paths and hyperparameters before running.

## 🙏 Acknowledgements

This project builds upon and integrates several outstanding open-source repositories:

* [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
* [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything)
* [SAM 3](https://github.com/facebookresearch/sam3)
* [SAM3-LoRA](https://github.com/Sompote/SAM3_LoRA)

