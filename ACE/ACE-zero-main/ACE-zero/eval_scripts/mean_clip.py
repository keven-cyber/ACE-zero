# clip分数评测代码
# 看一下20以下的部分，17169， 6549， 172， 21804， 
# 29225， 20046， 4719
from PIL import Image
import requests
import os, glob
import pandas as pd
import numpy as np
import re
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("/data/ruip/clip")
processor = CLIPProcessor.from_pretrained("/data/ruip/clip")

def sorted_nicely( l ):
    convert = lambda text: int(text) if text.isdigit() else text
    alphanum_key = lambda key: [ convert(c) for c in re.split('([0-9]+)', key) ]
    return sorted(l, key = alphanum_key)
# coco,coco,
path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/output' 
csv_path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/data/extract_coco.csv' 
save_path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/clip_score' 
# path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/output_lpips' 
# csv_path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_preserve_prompts.csv' 
# save_path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/clip_score' 
# path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/output_lpips' 
# csv_path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_preserve_prompts.csv' 
# save_path = '/home/ruip/ACE/ACE-zero-main/ACE-zero/clip_score'
model_names = os.listdir(path)                
model_names = [m for m in model_names]  
print("model_names",model_names)
model_names.sort() # 排序
if 'original' in model_names:
    model_names.remove('original')

for model_name in model_names:
    print(model_name)
    im_folder = os.path.join(path, model_name)
    df = pd.read_csv(csv_path)
    images = os.listdir(im_folder)
    images = sorted_nicely(images)
    ratios = {}
    df['clip'] = np.nan
    # print('df:',df)
    for image in images:
        try:
            case_number = int(image.split('_')[0].replace('.png',''))
            if case_number not in list(df['case_number']):
                # print('yesyesyes')
                continue
            caption = df.loc[df.case_number==case_number]['prompt'].item()
            im = Image.open(os.path.join(im_folder, image))
            inputs = processor(text=[caption], images=im, return_tensors="pt", padding=True)
            outputs = model(**inputs)
            clip_score = outputs.logits_per_image[0][0].detach().cpu() # this is the image-text similarity score
            # print('clip_score:',clip_score)
            ratios[case_number] = ratios.get(case_number, []) + [clip_score]
        except:
            pass
    # print('ratios:',ratios)
    # print('df:',df)
    df = df.set_index('case_number')
    for key in ratios.keys():
        # print('key:',key)
        # print('ratios[key]:',ratios[key])
        df.loc[key,'clip'] = np.mean(ratios[key])
    # print('df:',df)
    df = df.dropna(axis=0)
    print('df:',df)
    # print('df:',df)
    print(f"Mean CLIP score: {df['clip'].mean()}")
    print('-------------------------------------------------')
    print('\n')
