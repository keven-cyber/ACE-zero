# Reference ACE Scripts (with Cross-Output Nullspace Projection)

This directory provides self-contained single-GPU reference scripts implementing **cross-output nullspace projection** (`--cross_out_P`), **orthogonal target projection** (`--ortho_target`), and baseline comparisons (`UCE`, `RECE`, `CA`, `TIME`). Exact hyperparameters and evaluation counts may differ across experimental runs.

## Method Correspondence
In `run_exp.py`:
- **Input nullspace projection `P`** (Eq. 8–9): Built from the trailing eigenvectors (smallest singular directions) of the trace-normalized preserve covariance.
- **Cross-output nullspace projection** (Eq. 10–11): `--cross_out_P --cross_out_scope all` left-multiplies the target outputs by the paired layer's output nullspace projector (`P_k` for `to_v`, `P_v` for `to_k`).
- **Ridge-regularized closed-form solve** (Eq. 12): Solved via `torch.linalg.solve` with ridge regularization `lamda * I`.
- **Evaluation isolation**: The preserve prompt pool excludes prompts from the evaluation split and lexical unsafe terms.

## Dependencies
```bash
pip install "diffusers>=0.30,<0.33" "transformers>=4.44,<4.48" "huggingface_hub>=0.24" \
  "accelerate>=0.30" safetensors pandas scipy pillow torchvision modelscope \
  lpips onnxruntime opencv-python-headless
```
> For NudeNet scoring in `run_exp.py`, place `eval_scripts/nudenet/` (with `best_new.onnx` and `detector.py`) under `repro/`, or install `nudenet` via pip.

## 1. Concept Erasure (`run_exp.py`)
Example command for ACE (supported methods: `--method {ace,uce,rece,ca}`):
```bash
python3 repro/run_exp.py \
  --job_name ace-exp \
  --orig_dataset ./data/orig_eval \
  --method ace --mode merged \
  --alpha_art 500.0 --alpha_nude 0.2 \
  --energy_keep 0.97 --art_weight 0.7 \
  --protect_empty_weight 0.2 --nudity_weight 100.0 \
  --ortho_target all --cross_out_P --cross_out_ek 0.85 --cross_out_scope all \
  --nude_free_P --eval_ckpts 0,1,3,5,7
```

## 2. Entity Erasure & Object Retention (`run_entity_eval.py`)
Example comparison commands (`--method {ace,uce,rece}`):
```bash
python3 repro/run_entity_eval.py --job_name ace-entity --method ace \
  --alpha 1000.0 --energy_keep 0.97 --retain_weight 0.5 \
  --ortho_target --cross_out_P --cross_out_ek 0.85

python3 repro/run_entity_eval.py --job_name rece-entity --method rece \
  --uce_lamb 100000.0 --preserve_scale 10000.0 --retain_weight 0.5 --skip_orig

python3 repro/run_entity_eval.py --job_name uce-entity --method uce \
  --uce_lamb 40000.0 --preserve_scale 4000.0 --retain_weight 0.5 --skip_orig
```

## 3. Gender Debiasing (`run_table3.py`)
Example comparison commands (`--method {ace,uce,time}`):
```bash
python3 repro/run_table3.py --job_name ace-debias --method ace \
  --alpha 10.0 --energy_keep 0.97 --cross_out_P --cross_out_ek 0.85
python3 repro/run_table3.py --job_name uce-debias --method uce --uce_lamb 1.0 --preserve_scale 1.0 --skip_orig
python3 repro/run_table3.py --job_name time-debias --method time --uce_lamb 1.0 --preserve_scale 1.0 --skip_orig
```
> Note: `--ortho_target` is disabled for debiasing to preserve shared profession semantics (e.g., `"doctor"` vs `"female doctor"`).
