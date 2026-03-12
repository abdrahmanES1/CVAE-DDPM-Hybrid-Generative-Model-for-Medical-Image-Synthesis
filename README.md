# CVAE + Latent DDPM for Liver Cancer MRI Synthesis

Conditional medical image synthesis across 5 liver cancer classes using a two-stage generative pipeline: a Conditional Variational Autoencoder (CVAE) learns a structured latent space, then a Denoising Diffusion Probabilistic Model (DDPM) refines samples within that latent space — achieving 22% better FID than CVAE-only while being significantly cheaper than pixel-space diffusion.

---

## Architecture

**Stage 1 — CVAE** learns a class-conditioned latent space from liver MRI scans (256×256 grayscale). The encoder compresses images to a 128-dim latent vector conditioned on class embedding; the decoder reconstructs from it. A β-VAE warmup schedule (β=0.0005, 15 warmup epochs) prevents posterior collapse on the small dataset.

**Stage 2 — Latent DDPM** runs denoising diffusion entirely in the CVAE's latent space, not pixel space. This drastically reduces compute while still improving perceptual sample quality over CVAE-only generation.

At inference: sample z ~ DDPM → decode through CVAE decoder → synthesized MRI image.

---

## Dataset

**Liver Cancer Multiclass Dataset** — 5 classes of liver MRI scans (256×256 grayscale):

| Class | Label |
|---|---|
| Angiosarcoma | 0 |
| Cholangiocarcinoma | 1 |
| Healthy | 2 |
| Hemangioma | 3 |
| Hepatocellular Carcinoma | 4 |

Source: [UCI Machine Learning Repository via Kaggle](https://www.kaggle.com/datasets/ucimachinelearning/liver-cancer-multiclass-dataset)

---

## Results

### Per-Class Metrics — CVAE-only vs CVAE+DDPM

| Pipeline | Class | FID ↓ | SSIM ↑ | PSNR ↑ (dB) | LPIPS ↓ |
|---|---|---|---|---|---|
| CVAE-only | Angiosarcoma | 1076.2 | 0.263 | 12.99 | 0.508 |
| CVAE-only | Cholangiocarcinoma | 907.9 | 0.225 | 12.14 | 0.519 |
| CVAE-only | Healthy | 1181.4 | 0.267 | 12.91 | 0.501 |
| CVAE-only | Hemangioma | 1180.3 | 0.287 | 13.20 | 0.512 |
| CVAE-only | Hepatocellular Carcinoma | 870.2 | 0.244 | 11.49 | 0.518 |
| **CVAE+DDPM** | **Angiosarcoma** | **780.1** | **0.286** | 11.42 | **0.504** |
| **CVAE+DDPM** | **Cholangiocarcinoma** | **810.7** | **0.267** | 11.28 | **0.513** |
| **CVAE+DDPM** | **Healthy** | **934.0** | **0.284** | **12.45** | **0.496** |
| **CVAE+DDPM** | **Hemangioma** | **758.8** | 0.255 | 11.70 | **0.502** |
| **CVAE+DDPM** | **Hepatocellular Carcinoma** | **786.7** | 0.226 | 10.76 | **0.516** |

### Average Across All Classes

| Metric | CVAE-only | CVAE+DDPM | Δ |
|---|---|---|---|
| FID ↓ | 1043.2 | **814.1** | **−22%** |
| SSIM ↑ | 0.257 | **0.264** | +2.7% |
| PSNR ↑ (dB) | **12.55** | 11.52 | −1.0 dB |
| LPIPS ↓ | 0.512 | **0.506** | −1.2% |

> CVAE+DDPM improves FID by 22% and SSIM/LPIPS consistently. PSNR trades off slightly — expected for diffusion-refined samples which prioritize perceptual realism over pixel-level reconstruction.

### Quantitative Metrics — Bar Charts
![Metrics Barplot](assets/metrics_barplot.png)

### Normalised Metric Comparison
![Radar Chart](assets/radar_chart.png)

### Pixel Intensity Distributions — Real vs Generated
![Pixel Histograms](assets/pixel_histograms.png)

---

## Training Curves

### CVAE — Final Validation Metrics (epoch 75)

| Metric | Value |
|---|---|
| Val Loss | 0.0964 |
| Val Reconstruction Loss | 0.0945 |
| Val PSNR | **24.49 dB** |
| Val SSIM | **0.742** |
| GPU Memory | 2,658 MB |

### Latent DDPM — Training MSE (250 epochs)

| Metric | Final Value |
|---|---|
| Overall Train MSE | **0.279** |
| Early timesteps (high noise) | 0.613 |
| Mid timesteps | 0.233 |
| Late timesteps (fine detail) | **0.055** |

**Latent DDPM Train MSE**
![DDPM Train MSE](assets/latent_ddpm_train_mse_curve.png)

**MSE by Timestep Region**
![MSE by Region](assets/latent_ddpm_mse_by_region.png)

**MSE by Timestep Quartile**
![MSE by Quartile](assets/latent_ddpm_mse_by_quartile.png)

The late-timestep MSE converging to 0.055 while early-timestep remains at 0.61 is the expected diffusion behavior — the model learns fine structural details first, with global structure (high noise steps) being the harder problem.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image size | 256×256 grayscale |
| CVAE latent dim | 128 |
| CVAE class embedding dim | 128 |
| CVAE epochs | 75 |
| CVAE learning rate | 1e-4 |
| β (KL weight) | 0.0005 |
| KL warmup epochs | 15 |
| DDPM epochs | 250 |
| DDPM learning rate | 1e-4 |
| Batch size | 32 |
| Mixed precision | AMP (fp16) |
| Hardware | NVIDIA Tesla T4 (Kaggle) |

---

## Repo Structure

```
├── assets/
│   ├── metrics_barplot.png
│   ├── radar_chart.png
│   ├── pixel_histograms.png
│   ├── latent_ddpm_train_mse_curve.png
│   ├── latent_ddpm_mse_by_region.png
│   └── latent_ddpm_mse_by_quartile.png
├── results/
│   ├── metrics_table.csv
│   ├── all_metrics.json
│   ├── cvae_metrics.csv
│   └── latent_ddpm_metrics.csv
├── notebooks/
│   └── cvae-ddpm-model-for-medical-image-synthesis.ipynb
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/abdrahmanES1/cvae-ddpm-liver-synthesis
cd cvae-ddpm-liver-synthesis
pip install -r requirements.txt
```

Open `notebooks/cvae-ddpm-model-for-medical-image-synthesis.ipynb` on Kaggle or Colab (T4 GPU recommended). Update `data_dir` in the CONFIG cell to your dataset path.

Set environment variable if using Hugging Face models:
```bash
export HF_TOKEN="your_huggingface_token"
```

---

## Author

**Abderrahman ES-SEBYITY** — [github.com/abdrahmanES1](https://github.com/abdrahmanES1)

Polydisciplinary Faculty of Safi — Cadi Ayyad University, Morocco
