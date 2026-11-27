# BCRF-Net

BCRF-Net is a 3D multi-modal brain-tumor segmentation model for BraTS-style MRI volumes.

## Model code

`PMFNet_modified.py` contains the model, training, validation, and inference entry point. The default 3D ROI is `128 × 128 × 128` for both training crops and sliding-window inference. Override it only when intentionally running a different experiment.

The default model enables:

- Efficient CSRR branches using depthwise-separable 3D convolutions.
- Cross-stage route cooperation between decoder stages.
- Lightweight residual refinement at the highest-resolution decoder stage.

## Ablation runs

`run_ablation.py` launches controlled variants from the same model implementation. By default, it runs the full model and one-at-a-time controls for route cooperation, lightweight refinement, and efficient CSRR. Each run uses fold 0, seed 42, 50 epochs, validation every 5 epochs, and a `128³` ROI. Variants run sequentially and write to separate directories. The launcher refuses to overwrite a non-empty run directory.

Example:

```bash
python run_ablation.py \
  --data-dir /path/to/BraTS2021_Training_Data \
  --json-list /path/to/brats21_folds.json \
  --output-root /path/to/ablation_runs \
  --fold 0 --epochs 50 --val-every 5
```

Run one or more selected controls:

```bash
python run_ablation.py --variants full no_route_cooperation --fold 0
```

`dense_csrr` switches to `--fusion_type msf`; `no_route_cooperation` passes `--no_route_cooperation`; `standard_refinement` passes `--standard_refinement`. These controls use the current model's supported command-line options rather than mutating internal module attributes.

## Dependencies and data

Install PyTorch with a CUDA build compatible with your GPU, then install MONAI, NumPy, and the medical-image I/O dependencies required by MONAI (commonly NiBabel). Dataset files, checkpoints, logs, and generated predictions are not included in this repository.
