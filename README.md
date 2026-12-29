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
pip install -r requirements.txt
```

## Updated Reproducible Implementation (`repro/`)

For the exact implementation matching the paper's **cross-output nullspace projection** (Eq. 8–12), orthogonal target projection, intermediate curve evaluation (Figure 3), matched-erasure entity benchmark (Table 2), and unified gender debiasing benchmark (Table 3), please use the self-contained scripts under [`repro/`](repro/README.md):

- `repro/run_exp.py` — Table 1 & Figure 3 (`ace`, `uce`, `rece`, `ca`)
- `repro/run_table2_fair.py` — Table 2 sequential `999`-entity erasure & 16-class erasure probe (`ace`, `uce`, `rece`)
- `repro/run_table3.py` — Table 3 unified 5-profession gender debiasing (`ace`, `uce`, `time`)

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
