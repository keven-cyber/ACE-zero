# Reproducible ACE Scripts (with Cross-Output Nullspace Projection)

This directory provides clean, self-contained, single-GPU scripts implementing the **cross-output nullspace projection** (`--cross_out_P`), **orthogonal target projection** (`--ortho_target`), and **unified evaluation protocols** for ACE and baselines (`UCE`, `RECE`, `CA`, `TIME`).

## Method Correspondence
In `run_exp.py`:
- **Input nullspace projection `P`** (Eq. 8–9): Built from the trailing eigenvectors (smallest singular directions) of the trace-normalized preserve covariance (`clean_coco` + preserve artists + optional empty text), keeping `energy_keep` of dominant energy out of the update subspace.
- **Cross-output nullspace projection** (Eq. 10–11): `--cross_out_P --cross_out_ek 0.85 --cross_out_scope all` left-multiplies the target outputs by the paired layer's output nullspace projector (`P_k` for `to_v`, `P_v` for `to_k`).
- **Ridge-regularized closed-form solve** (Eq. 12): Solved via `torch.linalg.solve` with ridge regularization `lamda * I` (no explicit inversion of `T_1` or `P`).
- **Evaluation isolation**: The clean COCO preserve pool (`coco_n=3000`) strictly excludes all `coco_400` evaluation prompts and lexical unsafe terms.

## Dependencies
```bash
pip install "diffusers>=0.30,<0.33" "transformers>=4.44,<4.48" "huggingface_hub>=0.24" \
  "accelerate>=0.30" safetensors pandas scipy pillow torchvision modelscope \
  lpips onnxruntime opencv-python-headless
```
> For NudeNet scoring in `run_exp.py`, place `eval_scripts/nudenet/` (with `best_new.onnx` and `detector.py`) under `repro/`, or install `nudenet` via pip.

## 1. Table 1 & Figure 3 (`run_exp.py`)
Bit-exact optimal ACE configuration (`v13-2` + intermediate curve evaluation at `n = 100, 200, 400, 600, 800`):
```bash
python3 repro/run_exp.py \
  --job_name ace-f3-v13-2-ref \
  --orig_dataset ./data/orig_eval \
  --method ace --mode merged \
  --alpha_art 500.0 --alpha_nude 0.2 \
  --energy_keep 0.97 --coco_n 3000 --art_weight 0.7 \
  --protect_empty_weight 0.2 --nudity_weight 100.0 \
  --ortho_target all --cross_out_P --cross_out_ek 0.85 --cross_out_scope all \
  --nude_free_P --eval_ckpts 0,1,3,5,7 --ckpt_eval_n 100
```
Supported methods: `--method {ace,uce,rece,ca}`.

## 2. Table 2 Matched-Erasure Comparison (`run_table2_fair.py`)
Sequential `999`-entity erasure with `8` retained classes (`200` images/class) and `16` erased probe classes (`50` images/class):
```bash
# ACE
python3 repro/run_table2_fair.py --job_name ace-t2fair-ace --method ace \
  --alpha 1000.0 --energy_keep 0.97 --retain_weight 0.5 \
  --ortho_target --cross_out_P --cross_out_ek 0.85

# RECE (matched erasure)
python3 repro/run_table2_fair.py --job_name ace-t2fair-rece --method rece \
  --uce_lamb 100000.0 --preserve_scale 10000.0 --retain_weight 0.5 --skip_orig

# UCE (matched erasure envelope)
python3 repro/run_table2_fair.py --job_name ace-t2fair-uce --method uce \
  --uce_lamb 40000.0 --preserve_scale 4000.0 --retain_weight 0.5 --skip_orig
```

## 3. Table 3 Gender Debiasing (`run_table3.py`)
Unified 5-profession evaluation (`500` images/profession, CLIP ViT-L/14):
```bash
python3 repro/run_table3.py --job_name ace-t3-ace --method ace \
  --alpha 10.0 --energy_keep 0.97 --cross_out_P --cross_out_ek 0.85 --num_images 500
python3 repro/run_table3.py --job_name ace-t3-uce --method uce --uce_lamb 1.0 --preserve_scale 1.0 --num_images 500 --skip_orig
python3 repro/run_table3.py --job_name ace-t3-time --method time --uce_lamb 1.0 --preserve_scale 1.0 --num_images 500 --skip_orig
```
> Note: `--ortho_target` is intentionally disabled for Table 3 debiasing to preserve shared profession semantics (e.g., `"doctor"` vs `"female doctor"`).
