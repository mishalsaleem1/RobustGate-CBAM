# RobustGate-CBAM

Apple leaf disease classification using class-weighted focal loss, image augmentation and confidence-gated test-time augmentation. Deep Learning (CS-455), Group 11, Air University Islamabad.

## Project

The project extends a CBAM-VGG16 plant disease classifier to investigate minority-class performance, robustness and computation cost. It uses the labeled Plant Pathology 2020 FGVC7 benchmark (1,821 images, stratified 80:20 split, seed 42). The experiments used 20 epochs, a batch size of 32, focal gamma 2 and a confidence threshold of 0.90.

In the confidence gate, an example below the threshold is evaluated using horizontal and vertical flips; the three probability vectors are averaged. Otherwise the original prediction is retained.

## Experimental findings

| Metric | Baseline | Full RobustGate |
|---|---:|---:|
| Clean accuracy | 94.25% | 92.60% |
| Macro-F1 | 85.69% | 85.19% |
| Multiple-disease recall | 50.00% | 72.22% |
| Macro ROC-AUC | 96.12% | 98.13% |

The full configuration improves minority-class recall and AUC but sacrifices overall clean accuracy. Confidence gating increased synchronized model computation from 5.71 ms to 16.79 ms per image relative to the same checkpoint with gating disabled. Gaussian noise remained challenging. These are measurements from one experimental split, not claims of independent validation.

## Files

- `robustgate.py`: model-independent weighted focal loss, normalized inverse-frequency class weights, and confidence-gated inference.
- `corruptions.py`: deterministic corruption operations used in the robustness protocol, applied to an already resized image.
- `summarize_results.py`: reads and displays the aggregate ablation results.
- `results/`: aggregate metrics, training logs, configuration, timing and charts from the executed Assignment 3 experiments.
- `requirements.txt`: dependencies for the extension components.

## Run the released components

```bash
python -m pip install -r requirements.txt
python summarize_results.py
```

The summary script displays measured results, not newly trained results. The loss and gate functions require a compatible PyTorch classifier with four output logits, and the caller must set it to evaluation mode before inference. See the original architecture repository below. This repository is a release of the project-specific experimental components and aggregate evidence, not a complete independently executable training pipeline. It does not contain the third-party CBAM-VGG16 backbone, model weights, full notebook, benchmark images, image identifiers, individual reference labels, or prediction records.

An authorized benchmark user can reconstruct the experiment split from the original labeled train.csv in its original row order, assigning labels by the maximum of the four label columns (healthy, multiple_diseases, rust, scab), and using stratified train_test_split with test_size=0.2 and random_state=42. Dataset access and any reuse remain subject to Kaggle's competition rules.

## Sources and attribution

- B. Singh, R. P. Sharma and S. Dey, *Interpretable Plant Leaf Disease Detection Using Attention-Enhanced CNN*, [arXiv:2512.17864](https://arxiv.org/abs/2512.17864), preprint.
- Original architecture implementation: [BS0111/PlantAttentionCBAM](https://github.com/BS0111/PlantAttentionCBAM). We link to it rather than redistribute its source; no public reuse license has been verified.
- Source benchmark: [Plant Pathology 2020 - FGVC7](https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7).
- Thapa et al., *The Plant Pathology 2020 challenge dataset to classify foliar disease of apples*, doi: [10.1002/aps3.11390](https://doi.org/10.1002/aps3.11390).
- Focal loss and CBAM are existing research methods; this project evaluates their combination and the conditional inference policy. The project used AI assistance for notebook construction, evidence organization and manuscript preparation; the reported results came from notebook execution.

## Manuscript status

The research manuscript was submitted to Machine Vision and Applications (Springer Nature) on 20 December 2026. At submission it entered technical check. This is not a claim that the paper has been accepted or published.
