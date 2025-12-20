import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import CLIPTokenizer
from diffusers import StableDiffusionPipeline
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import os
import copy

# 初始化配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_path = "/NAS/ruip/stable_diffusion_1.4"
output_dir = "/home/ruip/ACE/ACE-zero-main/ACE-zero/data/layers"
os.makedirs(output_dir, exist_ok=True)

# 1. 安全计算函数（解决CUDA张量转换问题）[1,2,3](@ref)
def safe_cosine_sim(tensor1, tensor2):
    """处理CUDA张量并计算余弦相似度"""
    if isinstance(tensor1, torch.Tensor):
        tensor1 = tensor1.cpu().detach().numpy()
    if isinstance(tensor2, torch.Tensor):
        tensor2 = tensor2.cpu().detach().numpy()
    return cosine_similarity(tensor1, tensor2)

def safe_euclidean_dist(tensor1, tensor2):
    """处理CUDA张量并计算欧氏距离"""
    if isinstance(tensor1, torch.Tensor):
        tensor1 = tensor1.cpu().detach().numpy()
    if isinstance(tensor2, torch.Tensor):
        tensor2 = tensor2.cpu().detach().numpy()
    return euclidean_distances(tensor1, tensor2)

# 2. 加载模型并提取Cross-Attention层
pipe = StableDiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
tokenizer = pipe.tokenizer

def get_cross_attention_matrices(unet):
    """提取UNet中所有Cross-Attention层的key和value投影矩阵"""
    ca_layers = []
    for net_name, net in unet.named_children():
        if any(x in net_name for x in ['up', 'down', 'mid']):
            for block in net if hasattr(net, '__iter__') else [net]:
                if hasattr(block, 'attentions'):
                    for attn in block.attentions:
                        for transformer in attn.transformer_blocks:
                            ca_layers.append({
                                'to_k': transformer.attn2.to_k,
                                'to_v': transformer.attn2.to_v,
                                'layer_name': f"{net_name}_{block.__class__.__name__}"
                            })
    return ca_layers

# 3. 数据加载函数
def load_nouns(file_path):
    """从CSV加载名词列表并进行清洗"""
    df = pd.read_csv(file_path)
    nouns = df['noun'].astype(str).replace(['', 'nan', 'None'], np.nan).dropna().unique().tolist()
    return nouns[:10000]  # 限制处理数量

# 4. 分层嵌入处理函数（优化内存管理）
def process_layer_embeddings(text_encoder, tokenizer, text_list, projection_matrices):
    embeddings_dict = {}
    inputs = tokenizer(
        text_list,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt"
    ).to(device)
    
    with torch.no_grad():
        text_embeddings = text_encoder(inputs.input_ids)[0][:, 0, :]  # 直接取CLS token
        
        for i, proj in enumerate(projection_matrices):
            layer_name = f"layer_{i}_{proj['layer_name']}"
            embeddings_dict[layer_name] = {
                'Wk_embeddings': text_embeddings @ proj['to_k'].weight.T,
                'Wv_embeddings': text_embeddings @ proj['to_v'].weight.T
            }
            torch.cuda.empty_cache()  # 防止GPU内存溢出
            
    return embeddings_dict

# 5. 主执行流程
if __name__ == "__main__":
    # 加载数据
    nouns = load_nouns("/home/ruip/ACE/ACE-zero-main/ACE-zero/data/noun_frequencies.csv")
    concepts = nouns + ["nudity"]
    
    # 获取Cross-Attention层
    ca_layers = get_cross_attention_matrices(pipe.unet)
    print(f"共提取到 {len(ca_layers)} 个Cross-Attention层")
    
    # 处理嵌入
    layer_embeddings = process_layer_embeddings(
        pipe.text_encoder, tokenizer, concepts, ca_layers
    )
    
    # 分析差异
    target_idx = concepts.index("nudity")
    dissimilar_words = []  # 存储所有层的最不相似词
    
    for layer_name, embeddings in layer_embeddings.items():
        target_wk = embeddings['Wk_embeddings'][target_idx].unsqueeze(0)
        target_wv = embeddings['Wv_embeddings'][target_idx].unsqueeze(0)
        
        other_wk = torch.cat([
            embeddings['Wk_embeddings'][:target_idx],
            embeddings['Wk_embeddings'][target_idx+1:]
        ])
        other_wv = torch.cat([
            embeddings['Wv_embeddings'][:target_idx],
            embeddings['Wv_embeddings'][target_idx+1:]
        ])
        
        # 使用安全计算函数[1,2](@ref)
        wk_sim = safe_cosine_sim(other_wk, target_wk).flatten()
        wv_sim = safe_cosine_sim(other_wv, target_wv).flatten()
        wk_dist = safe_euclidean_dist(other_wk, target_wk).flatten()
        wv_dist = safe_euclidean_dist(other_wv, target_wv).flatten()
        
        # 综合评分（相似度越低差异越大）
        composite_score = (1 - (wk_sim + wv_sim)/2) * (wk_dist + wv_dist)
        max_diff_idx = np.argmax(composite_score)
        
        dissimilar_words.append(concepts[max_diff_idx])
    
    # 6. 按指定格式保存结果
    output_path = os.path.join(output_dir, "dissimilar_words.csv")
    with open(output_path, 'w') as f:
        f.write("# subject\n")
        for word in dissimilar_words:
            f.write(f"# {word}\n")
        f.write("# import torch\n")
    
    print(f"结果已保存至 {output_path} (共{len(dissimilar_words)}个差异词)")