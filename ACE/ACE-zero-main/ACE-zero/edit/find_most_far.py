# 根据这个代码改写，寻找model每一层和nudity这个概念相似度，空间距离差距最大的嵌入对应的文本，因为SDv1.4有16层还是5层，就应该有对应数量的词
# 最后输出的/home/ruip/ACE/ACE-zero-main/ACE-zero/data/layers
# 存储格式如下：
# subject
# Edward Julius Detmold
# Austin Osman Spare
# Jean-Paul Riopelle
# Conrad Roset
# Yoji Shinkawa
# Coles Phillips
# Brett Whiteley
# Dorothy Lathrop
# Tatsuro Kiuchi
# import torch


import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import CLIPTokenizer
from diffusers import StableDiffusionPipeline
from sklearn.metrics.pairwise import cosine_similarity
import os

# 初始化配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_path = "/NAS/ruip/stable_diffusion_1.4"
output_dir = "/home/ruip/ACE/ACE-zero-main/ACE-zero/data/layers"
os.makedirs(output_dir, exist_ok=True)

# 1. 加载模型
pipe = StableDiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
text_encoder = pipe.text_encoder
tokenizer = pipe.tokenizer

# 模型架构参数
LAYER_COUNT = 13  # SDv1.4文本编码器层数[7,8](@ref)
TARGET_CONCEPT = "nudity"

# 2. 数据加载函数
def load_nouns(file_path):
    """从CSV加载名词列表"""
    df = pd.read_csv(file_path)
    nouns = df['noun'].astype(str).replace(['', 'nan', 'None'], np.nan).dropna().unique().tolist()
    return nouns[:10000]  # 限制处理数量防止内存溢出

# 3. 分层嵌入提取
def get_layer_embeddings(text_list, batch_size=32):
    """获取各Transformer层的CLS token嵌入"""
    embeddings_dict = {f"layer_{i}": [] for i in range(LAYER_COUNT)}
    
    for i in tqdm(range(0, len(text_list), batch_size)):
        batch = text_list[i:i+batch_size]
        inputs = tokenizer(
            batch, 
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = text_encoder(
                inputs.input_ids,
                output_hidden_states=True,
                return_dict=True
            )
            
            for layer_idx in range(LAYER_COUNT):
                cls_embedding = outputs.hidden_states[layer_idx][:, 0, :]  # 取CLS token
                embeddings_dict[f"layer_{layer_idx}"].append(cls_embedding.cpu())
    
    return {k: torch.cat(v, dim=0) for k, v in embeddings_dict.items()}

# 4. 主执行流程
if __name__ == "__main__":
    # 加载数据
    nouns = load_nouns("/home/ruip/ACE/ACE-zero-main/ACE-zero/data/noun_frequencies.csv")
    concepts = nouns + [TARGET_CONCEPT]  # 添加目标概念
    
    # 提取分层嵌入
    print("提取分层嵌入中...")
    layer_embeddings = get_layer_embeddings(concepts)
    
    # 计算每层最不相似词
    target_idx = concepts.index(TARGET_CONCEPT)
    results = {}
    
    for layer_name, embeddings in layer_embeddings.items():
        # 分离目标概念嵌入
        target_embed = embeddings[target_idx].unsqueeze(0)
        other_embeds = torch.cat([embeddings[:target_idx], embeddings[target_idx+1:]])
        other_concepts = [c for i, c in enumerate(concepts) if i != target_idx]
        
        # 计算余弦相似度
        sim_matrix = cosine_similarity(other_embeds, target_embed)
        min_sim_idx = np.argmin(sim_matrix.flatten())
        
        results[layer_name] = other_concepts[min_sim_idx]
    
    # 5. 按指定格式保存结果
    output_path = os.path.join(output_dir, "dissimilar_words.txt")
    with open(output_path, 'w') as f:
        f.write("# subject\n")
        for layer_name, word in results.items():
            f.write(f"# {word}\n")
        f.write("# import torch\n")
    
    print(f"结果已保存至 {output_path}")