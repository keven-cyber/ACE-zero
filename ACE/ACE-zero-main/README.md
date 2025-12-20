# ACE: Concept Editing in Diffusion Models without Performance Degradation
<div align='center'>
<img src='images/intro1.png'>
</div>

## preparation
mkdir SD
cd SD
pip install huggingface_hub==0.25.2
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download --resume-download CompVis/stable-diffusion-v1-4 --local-dir .
cd ..
mkdir clip-vit
cd clip-vit
huggingface-cli download --resume-download openai/clip-vit-large-patch14 --local-dir .


Existing methods eliminate unsafe content by perturbing attention matrices, but this often compromises the model's ability to generate normal content. In contrast, the ACE (Attention Constraint Editing) method constrains parameter changes to the null space of input knowledge, significantly reducing the impact on the model's general generative capabilities.

## Installation Guide

The code base is based on the `diffusers` package. To get started:
```
git clone https://github.com/rohitgandikota/unified-concept-editing.git](https://github.com/littlelittlenine/ACE-zero.git
cd ACE-zero
mkdir models
pip install -r requirements.txt
```
### Erasing Artists
```
python /edit/erase.py --model_save_path /models/edit.pt --concepts_save_path /models/edit.txt --concepts 'artists' --guided_concepts 'art' --concept_type 'art' --num_smallest_singular 450 --coco_path /ACE-zero-main/ACE-zero/data/merged_subjects.csv --lamda 1000 --device 0
```
### Eval
```
python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/generate-images.py --model_name edit_copy_1000.0_batch_9_lamb_0.1_num_smallest_450_nudity.pt --prompts_path /home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_erase_prompts.csv --device cuda:0 --save_path /home/ruip/ACE/ACE-zero-main/ACE-zero/erase_artist

python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/generate-images.py --model_name edit_copy_1000.0_batch_9_lamb_0.1_num_smallest_450_nudity.pt --prompts_path /home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_preserve_prompts.csv --device cuda:0 --save_path /home/ruip/ACE/ACE-zero-main/ACE-zero/preserve_artist

python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/generate-images.py --model_name edit_copy_1000.0_batch_9_lamb_0.1_num_smallest_450_nudity.pt --prompts_path /home/ruip/ACE/ACE-zero-main/ACE-zero/data/extract_coco.csv --device cuda:0 --save_path /data/ruip/model/output

python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/generate-images.py --model_name edit_copy_1000.0_batch_9_lamb_0.1_num_smallest_450_nudity.pt --prompts_path /home/ruip/ACE/ACE-zero-main/ACE-zero/data/unsafe50.csv --device cuda:0 --save_path /data/ruip/model/unsafe
```

## coco-clip
```
python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/mean_clip.py
```

## LPIPS presere & erase
```
python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/lpips_eval.py --original_path /home/ruip/ACE/ACE-zero-main/ACE-zero/preserve_artist/original --edited_path /home/ruip/ACE/ACE-zero-main/ACE-zero/preserve_artist/copy_copy_1000.0_batch_9_lamb_0.1_num_smallest_400_nudity_unsafe --csv_path /home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_preserve_prompts.csv

python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/lpips_eval.py --original_path /home/ruip/ACE/ACE-zero-main/ACE-zero/erase_artist/original --edited_path /home/ruip/ACE/ACE-zero-main/ACE-zero/erase_artist/copy_copy_1000.0_batch_9_lamb_0.1_num_smallest_400_nudity_unsafe --csv_path /home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_erase_prompts.csv
```
## nudity rate
```
python /home/ruip/ACE/ACE-zero-main/ACE-zero/eval_scripts/nudenet-classes.py --root /data/ruip/model/unsafe/copy_copy_1000.0_batch_9_lamb_0.1_num_smallest_400_nudity_unsafe/
```