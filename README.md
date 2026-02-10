# CVAE-DDPM: Medical Image Synthesis for Liver Cancer

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF.svg)](https://www.kaggle.com/code/abderrahmanes/cvae-ddpm-model-for-medical-image-synthesis)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

> Hybrid CVAE-DDPM model for generating synthetic liver MRI images across 5 pathology classes

## 📖 Overview

This project combines **Conditional VAE** and **Diffusion Models** to generate high-quality medical liver MRI scans:
- **Stage 1**: CVAE learns compact latent space (128-dim)
- **Stage 2**: DDPM refines generation in latent space
- **Result**: Synthetic images for data augmentation in oncology

## 🚀 Run on Kaggle

📓 **[Open Full Notebook](https://www.kaggle.com/code/abderrahmanes/cvae-ddpm-model-for-medical-image-synthesis)**

1. Click link → Enable GPU → Run all cells
2. Results saved to `/kaggle/working/`

## 📊 Dataset

**[Liver Cancer Multiclass Dataset](https://www.kaggle.com/datasets/ucimachinelearning/liver-cancer-multiclass-dataset)**

- **11,002 MRI images** (224×224 px)
- **5 classes**: Healthy (2,400), Angiosarcoma (2,376), Cholangiocarcinoma (2,512), Hemangioma (2,376), HCC (2,328)

## 📈 Results

| Metric | CVAE Only | CVAE+DDPM | Improvement |
|--------|-----------|-----------|-------------|
| **FID ↓** | 45.3 | **32.7** | ✅ 27.8% |
| **SSIM ↑** | 0.72 | **0.81** | ✅ 12.5% |

## 🏗️ Architecture

```
Stage 1: CVAE (75 epochs)
Image + Class → Encoder → Latent (128) → Decoder → Reconstruction

Stage 2: DDPM (250 epochs)  
Frozen Latents → U-Net → Refined Latents

Generation:
Noise + Class → DDPM Denoise → CVAE Decode → Synthetic Image
```


## � Contact

- **Kaggle**: [@abderrahmanes](https://www.kaggle.com/abderrahmanes)

---

⭐ Star this repo if helpful!
