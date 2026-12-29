# ACE: Concept Editing in Diffusion Models without Performance Degradation
<div align='center'>
<img src='images/intro1.png'>
</div>

Existing methods eliminate unsafe content by perturbing attention matrices, but this often compromises the model's ability to generate normal content. In contrast, the ACE (Attention Constraint Editing) method constrains parameter changes to the null space of input knowledge, significantly reducing the impact on the model's general generative capabilities.

## Installation Guide

The code base is based on the `diffusers` package. To get started:
```
git clone https://github.com/keven-cyber/ACE-zero.git
cd ACE-zero
mkdir models
```
Please install the dependencies for the reference scripts as listed in [`repro/README.md`](repro/README.md#dependencies).

## Reference Implementation (`repro/`)

Self-contained single-GPU reference scripts implementing **cross-output nullspace projection** (Eq. 8–12), orthogonal target projection, and baseline comparisons (`UCE`, `RECE`, `CA`, `TIME`) are provided under [`repro/`](repro/README.md):

- `repro/run_exp.py` — Concept erasure & intermediate curve evaluation (`ace`, `uce`, `rece`, `ca`)
- `repro/run_entity_eval.py` — Entity erasure & object retention comparison (`ace`, `uce`, `rece`)
- `repro/run_table3.py` — Profession gender debiasing comparison (`ace`, `uce`, `time`)

### Legacy Scripts
#### Erasing Artists, nudity, violence
```
python /train-scripts/erase_mass_alphaedit.py --model_save_path /models/edit.pt --concepts_save_path /models/edit.txt --concepts 'artists' --guided_concepts 'art' --concept_type 'art' --num_smallest_singular 400 --coco_path /data/preserve_tokens.csv --lamda 100 --device 0
```
### Debiasing
To debias concepts (e.g. "Doctor, Nurse, Carpenter") against attributes (e.g. "Male, Female") 
```
python ACE/train-scripts/train_debias_nullspace.py --concepts 'professions5' --concept_type 'bias_profession' --model_save_path ./models/debias_10.pt --concepts_save_path ./models/debias_10.txt --lamda 10 --device 0 --coco_path ./data/extracted_subjects_big_only_1000.csv --add_prompts True
```
