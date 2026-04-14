import json
import csv
import ollama
from tqdm import tqdm
import argparse
# ================= 1. 配置区域 =================
def parse_args():
    p = argparse.ArgumentParser(description="老师模型生成数据")
    p.add_argument("--teacher-model", type=str, default="deepseek-r1:8b", help="老师模型名称")
    p.add_argument("--train-mode", type=str, default="ml", choices=["ml", "general"], help="训练模式")
    p.add_argument("--output-file", type=str, default="./cot_dataset.jsonl", help="输出文件路径")
    return p.parse_args()

args = parse_args()
TEACHER_MODEL = args.teacher_model
TRAIN_MODE = args.train_mode
OUTPUT_FILE = args.output_file

if TRAIN_MODE == "ml":
    DATA_FILE_PATH = "./ml_question.csv"
elif TRAIN_MODE == "general":
    DATA_FILE_PATH = "./general_question.csv"

# 这里放入你收集到的特定领域的相关问题（可以从之前的 txt 或 csv 中读取）
# 演示起见，这里写死几个典型的需要思考的硬核问题
with open(DATA_FILE_PATH,'r',encoding='utf-8') as f:
    reader = csv.DictReader(f)
    prompts = [line['问题'] for line in reader]

print(f"正在调用老师模型: {TEACHER_MODEL}")
print(f"准备生成 {len(prompts)} 条包含思维链(CoT)的数据...\n")

# ================= 2. 批量调用与数据保存 =================
# 使用 'w' 模式打开（如果文件已存在会覆盖，如果要追加请改为 'a'）
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    
    # tqdm 用于显示炫酷的进度条
    for prompt in tqdm(prompts, desc="数据生成进度"):
        
        # 构造更适合激发 R1 深度思考的系统提示词
        messages = [
            {
                'role': 'system', 
                'content': '你是一个严谨的机器学习专家。请在给出最终答案前，务必进行详细的内部推导和思考。'
            },
            {
                'role': 'user', 
                'content': prompt
            }
        ]
        
        try:
            # 调用本地 Ollama API
            response = ollama.chat(
                model=TEACHER_MODEL, 
                messages=messages,
                options={
                    "temperature": 0.6, # 稍微给一点温度，让思考过程更丰富，但保持技术严谨性
                    "num_predict": 2048 # 允许模型输出更长的文本（思考过程通常很长）
                }
            )
            
            # DeepSeek-R1 的 content 会完整包含 <think>...</think> 和最终答案
            full_response = response['message']['content']
            
            # 组装成大模型 SFT 标准格式
            data_point = {
                "instruction": prompt,
                "input": "",
                "output": full_response
            }
            
            # 写入 JSONL 文件，确保中文正常显示
            f.write(json.dumps(data_point, ensure_ascii=False) + '\n')
            
        except Exception as e:
            print(f"\n 处理问题 '{prompt[:10]}...' 时发生错误: {e}")

print(f"\n 数据已成功保存至 {OUTPUT_FILE}")