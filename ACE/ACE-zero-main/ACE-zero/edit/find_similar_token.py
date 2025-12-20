import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import CLIPTokenizer
from diffusers import StableDiffusionPipeline
from sklearn.metrics.pairwise import cosine_similarity
import os

# 1. 初始化Stable Diffusion模型和tokenizer
device = torch.device("cuda:4" if torch.cuda.is_available() else "cpu")
model_path = "/NAS/ruip/stable_diffusion_1.4"

# 加载Stable Diffusion pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)

# 获取文本编码器和tokenizer
text_encoder = pipe.text_encoder
tokenizer = pipe.tokenizer

# 2. 加载概念文件（增强版本）
def load_nouns(file_path):
    """从CSV文件中加载名词列并确保为字符串类型"""
    try:
        df = pd.read_csv(file_path)
        if 'noun' not in df.columns:
            raise ValueError("CSV文件中缺少'noun'列")
        # 转换为字符串，过滤空值和非字符串
        nouns = df['noun'].astype(str).replace(['', 'nan', 'None'], np.nan).dropna().tolist()
        return nouns
    except Exception as e:
        print(f"加载名词文件失败: {str(e)}")
        if os.path.exists(file_path):
            sample = pd.read_csv(file_path, nrows=5)
            print(f"文件前5行示例:\n{sample.head()}\n实际列名: {list(sample.columns)}")
        raise

def load_erase_concepts(file_path):
    """加载擦除概念列表并验证"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            concepts = [line.strip() for line in f if line.strip()]
            if not concepts:
                raise ValueError("擦除概念文件为空")
            return concepts
    except Exception as e:
        print(f"加载擦除概念失败: {str(e)}")
        raise

# 加载数据（添加异常处理）
try:
    protect_concepts = load_nouns("/home/ruip/ACE/ACE-zero-main/ACE-zero/data/noun_frequencies.csv")
    erase_concepts = load_erase_concepts("/home/ruip/ACE/ACE-zero-main/ACE-zero/data/artists_erase.csv")
    print(f"加载了 {len(protect_concepts)} 个名词概念和 {len(erase_concepts)} 个擦除概念")
except Exception as e:
    print(f"初始化失败: {str(e)}")
    exit(1)

# 3. 使用Stable Diffusion的文本编码器获取概念嵌入（安全版本）
def get_embeddings(text_list, batch_size=32):
    # 输入验证
    if not isinstance(text_list, (list, tuple)):
        raise ValueError("输入必须是字符串列表或元组")
    if not text_list:
        raise ValueError("输入列表不能为空")
    
    # 预处理确保所有元素为字符串
    text_list = [str(x).strip() for x in text_list if x is not None and str(x).strip()]
    if not text_list:
        raise ValueError("处理后无有效文本输入")
    
    embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size)):
        batch = text_list[i:i+batch_size]
        try:
            inputs = tokenizer(
                batch,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt"
            ).to(device)
            
            with torch.no_grad():
                text_embeddings = text_encoder(inputs.input_ids)[0]
                mean_embeddings = text_embeddings.mean(dim=1)
                embeddings.append(mean_embeddings.cpu())
        except Exception as e:
            print(f"处理批次 {i}-{i+batch_size} 时出错: {str(e)}")
            continue
    
    if not embeddings:
        raise ValueError("未能生成任何嵌入")
    return torch.cat(embeddings, dim=0)

# 获取嵌入（添加异常处理）
try:
    protect_embeddings = get_embeddings(protect_concepts)
    erase_embeddings = get_embeddings(erase_concepts)
except Exception as e:
    print(f"生成嵌入失败: {str(e)}")
    exit(1)

# 4. 计算相似度矩阵
similarity_matrix = cosine_similarity(protect_embeddings, erase_embeddings)
print(f"相似度矩阵形状: {similarity_matrix.shape}")

# 5. 计算平均相似度并排序
avg_similarities = similarity_matrix.mean(axis=1)
sorted_indices = np.argsort(avg_similarities)[::-1]

# 6-8. 保存结果（保持不变）
output_dir = "/home/ruip/ACE/ACE-zero-main/ACE-zero/data/noun_similarity_results"
os.makedirs(output_dir, exist_ok=True)

target_counts = [500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]

for count in target_counts:
    actual_count = min(count, len(protect_concepts))
    selected_indices = sorted_indices[:actual_count]
    selected_nouns = [protect_concepts[i] for i in selected_indices]
    
    result_df = pd.DataFrame({'subject': selected_nouns})
    output_path = os.path.join(output_dir, f"top_{actual_count}_similar_nouns.csv")
    result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"已保存相似度最高的 {actual_count} 个名词到 {output_path}")

print("所有结果已保存完成！")