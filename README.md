# ISEF Research Project: Bi-flow Integration into SignViP

## Comprehensive Sign Language Video Generation with Neural ODE Flow

### Research Objective
Replace the diffusion-based video generation component in SignViP with Bi-flow's neural ODE formulation and conduct rigorous comparative analysis for improved sign language video generation.

### Papers Integrated
1. **SignViP** (NeurIPS 2025 Spotlight): "Advanced Sign Language Video Generation with Compressed and Quantized Multi-Condition Tokenization"
   - ArXiv: https://arxiv.org/abs/2506.15980
   - GitHub: https://github.com/umnooob/signvip

2. **Bi-flow** (ICCV 2025): "Generative Video Bi-flow"
   - ArXiv: https://arxiv.org/abs/2503.06364
   - GitHub: https://github.com/ryushinn/ode-video

---

## Project Structure

```
BiFlow Conversion/
├── models/
│   ├── __init__.py
│   ├── biflow_video_generator.py    # Core Bi-flow neural ODE module
│   ├── condition_encoder.py          # Multi-condition encoder
│   ├── temporal_attention.py         # Temporal attention layers
│   └── unet_3d.py                     # 3D U-Net for velocity/denoiser
├── configs/
│   ├── biflow_RWTH.yaml              # RWTH dataset config
│   └── biflow_How2Sign.yaml          # How2Sign dataset config
├── metrics/
│   ├── __init__.py
│   ├── comprehensive_metrics.py      # All evaluation metrics
│   ├── fvd.py                         # Fréchet Video Distance
│   └── identity_score.py              # Identity preservation
├── data/
│   ├── __init__.py
│   ├── dataset.py                     # Dataset classes
│   └── preprocessing.py               # Data preprocessing
├── scripts/
│   ├── preprocess_rwth.py            # RWTH preprocessing
│   └── extract_conditions.py          # Pose/hand extraction
├── train_biflow.py                    # Main training script
├── train_baseline.py                  # Baseline diffusion training
├── evaluate.py                        # Evaluation script
├── compare_models.py                  # Model comparison
├── requirements.txt                   # Dependencies
└── notebooks/
    └── ISEF_BiFlow_SignViP.ipynb     # Complete Colab notebook
```

---

## Quick Start (Google Colab)

1. Open `notebooks/ISEF_BiFlow_SignViP.ipynb` in Google Colab
2. Select A100 GPU runtime
3. Run all cells sequentially
4. Results will be saved to Google Drive

---

## Key Technical Contributions

### 1. Neural ODE Flow Replacement
- Replaces 50-1000 step diffusion with 4-8 step ODE solving
- Bilinear objective: forward prediction + error correction
- Bidirectional generation capability

### 2. Multi-Condition Integration
- DWPose skeleton conditions (34 keypoints)
- HaMeR 3D hand conditions (42 keypoints per hand)
- FSQ-quantized embedding tokens

### 3. Comprehensive Evaluation
- Video quality: FID, CLIP-FID, FVD, SSIM, PSNR, LPIPS
- Identity preservation: IDS score
- Hand quality: Hand-SSIM
- Semantic accuracy: BLEU-1,2,3,4, ROUGE-L (via back-translation)

---

## Expected Results

| Metric | Diffusion | Bi-flow (Expected) | Improvement |
|--------|-----------|-------------------|-------------|
| FID ↓ | 15.2 | <15.0 | Better |
| FVD ↓ | 245 | <240 | Better |
| Speed | 10s/video | 1-2s/video | 5-10x faster |

---

## Requirements

- Python 3.10+
- PyTorch 2.1.0+
- CUDA 12.1+
- GPU: A100 (40GB+ VRAM recommended)

---

## License

MIT License - For research purposes only.

## Citation

If you use this code, please cite both SignViP and Bi-flow papers.
