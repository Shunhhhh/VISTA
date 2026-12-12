<div align="center">

# VISTA: Variance-Stabilized Test-Time Adaptation for Real-World Raw Image Denoising

[**AAAI 2027**]

<!-- Add the camera-ready authors here. -->
<div>
    <a href="#cite-vista"><img src="https://img.shields.io/badge/Paper-AAAI%202027-red?style=flat-square" alt="Paper citation"></a>
    <a href="#run-vista"><img src="https://img.shields.io/badge/Project-Usage-blue?style=flat-square" alt="Project usage"></a>
    <a href="tta_per_image.py"><img src="https://img.shields.io/badge/GitHub-Code-white?style=social&amp;logo=github" alt="GitHub source code"></a>
</div>
<br>

</div>

## 📢 News

- **[AAAI 2027]** 🎉 Our paper **“VISTA: Variance-Stabilized Test-Time Adaptation for Real-World Raw Image Denoising”** has been accepted to AAAI 2027!


## 🖼️ Framework

![VISTA framework showing dual-green noise estimation, variance-stabilized test-time adaptation and global-local parameter fusion](assets/framework.png)


## 📁 Dataset Preparation

### SIDD Medium RAW (Real-World)

SIDD Medium contains 320 noisy–clean RAW pairs from five smartphone cameras.

- **Cameras** · GP, S6, IP, G4 and N6
- **Split** · Scenes 1, 2 and 8 are excluded from the default evaluation.

Download the RAW version of SIDD Medium from the official dataset page below.

| Dataset content | Download | Save SIDD as |
| :----- | :-----: | :-----: |
| **SIDD Medium RAW** | [Official dataset](https://abdokamel.github.io/sidd/) | `PATH/TO/DATASET/SIDD_Medium_Raw/Data`


### SIDD directory structure

```text
SIDD_Medium_Raw/
└── Data/
    └── <original scene directory>/
        ├── <capture>_NOISY_RAW_<frame>.MAT       # Bayer mosaic used for adaptation
        ├── <capture>_GT_RAW_<frame>.MAT          # Reference for PSNR, SSIM and LPIPS
        └── <capture>_METADATA_RAW_<frame>.MAT    # Camera metadata for RGB previews
```

</details>


## 💻 Usage

### 1. Dependencies

```bash
conda create -n vista python=3.10.14 pip -y
conda activate vista
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

### 2. Pretrained Models

Download one color denoiser checkpoint. Its weights stay frozen during adaptation.

| Model | Pretrained backbone | Save checkpoint as |
| :--- | :---: | :--- |
| **VISTA** | [DRUNet](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth) | `checkpoints/DRUnet/drunet_color.pth` |
| **VISTA-Lite** | [FFDNet](https://github.com/cszn/KAIR/releases/download/v1.0/ffdnet_color.pth) | `checkpoints/FFDNet/ffdnet_color.pth` |

### 3. TTA

Each run adapts the noise parameters to a frame and immediately denoises it. Set `--data_dir` to the extracted SIDD `Data` directory.

**VISTA on GP camera**

```bash
python tta_per_image.py --data_dir SIDD_Medium_Raw/Data --cameras GP
```

**VISTA on all cameras**

```bash
python tta_per_image.py --data_dir SIDD_Medium_Raw/Data
```

**VISTA-Lite on scenes**

```bash
python tta_per_image.py --data_dir SIDD_Medium_Raw/Data --denoiser ffdnet --vis_dir result/vista-lite --save_scales checkpoints/SIDD_TTA/tta_scales_lite.pth
```

## 🎓 Citation

```bibtex
@misc{xu2026vistavariancestabilizedtesttimeadaptation,
  title={VISTA: Variance-Stabilized Test-Time Adaptation for Real-World Raw Image Denoising},
  author={Mila Xu and Xiaotong Luo and Yuan Gao and Xin Jin and Wenjun Zeng},
  year={2026},
  eprint={2612.16073},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.16073},
}
```
