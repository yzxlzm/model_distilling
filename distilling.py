import argparse
import os

import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


parser = argparse.ArgumentParser(description="知识蒸馏：教师模型生成 logits / 数据集")
parser.add_argument(
    "--teacher-model",
    type=str,
    default="./deepseek",
    help="教师模型名称或路径",
)
parser.add_argument(
    "--student-model",
    type=str,
    default="./Qwen",
    help="学生模型名称或路径",
)
parser.add_argument(
    "--output-file",
    type=str,
    default="./distilled_dataset.jsonl",
    help="输出数据集路径",
)
parser.add_argument(
    "--max-length",
    type=int,
    default=512,
    help="tokenizer 截断的最大长度",
)
parser.add_argument(
    "--max-new-tokens",
    type=int,
    default=512,
    help="generate 时最大新生成 token 数",
)
parser.add_argument(
    "--temperature",
    type = float,
    default=0.6,
    help = '蒸馏温度'
)
parser.add_argument(
        "--lora-path",
        type=str,
        default="./qwen_lora_ml",
        help="LoRA 权重目录（含 adapter_config.json 等）",
    )
parser.add_argument(
    "--epochs",
    type = int,
    default = 4,
    help ='训练组数'
)
parser.add_argument('--save_dir',type=str,default='./model',help='保存模型文件路径')
args = parser.parse_args()


TEMPERATURE = args.temperature
EPOCHS = args.epochs
LR = 1e-4
TEACHER_MODEL = args.teacher_model
STUDENT_MODEL = args.student_model
OUTPUT_FILE = args.output_file
MAX_LENGTH = args.max_length
MAX_NEW_TOKENS = args.max_new_tokens



class Teacher_model():
    def __init__(self,model_name:str):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,force_download=True)
    def init_teacher_model(self):
        qconfig = BitsAndBytesConfig(
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            load_in_4bit=True,
        )
        
        self.teacher_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,device_map='auto',
            torch_dtype=torch.bfloat16,
            quantization_config = qconfig,
            attn_implementation = "sdpa",
            trust_remote_code = True,
        )
        
        return self.teacher_model
    def init_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
                            self.model_name,
                            trust_remote_code=True, # 避免模型使用自带的 tokenizer 导致兼容性问题   
                            use_fast=True, # 加速tokenizer的编码和解码过程，尤其是在处理大量文本时
                            padding_side="right",  # 右侧填充，符合生成式模型习惯
                            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.pad_token = self.tokenizer.eos_token
        return self.tokenizer


class Student_model():
    def __init__(self,model_name:str):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,force_download=True)
    def init_student_model(self):
        qconfig = BitsAndBytesConfig(
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            load_in_4bit=True,)
        
        self.base = AutoModelForCausalLM.from_pretrained(
            self.model_name,device_map='auto',
            torch_dtype=torch.bfloat16,
            quantization_config=qconfig,
            attn_implementation="sdpa",
            trust_remote_code=True,
            )
        self.student_model = PeftModel.from_pretrained(self.base,args.lora_path,is_trainable=True)
        return self.student_model
    def init_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
                            self.model_name,
                            trust_remote_code=True, # 避免模型使用自带的 tokenizer 导致兼容性问题   
                            use_fast=True, # 加速tokenizer的编码和解码过程，尤其是在处理大量文本时
                            padding_side="right",  # 右侧填充，符合生成式模型习惯
                            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.pad_token = self.tokenizer.eos_token
        return self.tokenizer

class LLMPromptDataset(Dataset):
    def __init__(self, jsonl_file: str, tokenizer: AutoTokenizer, max_length: int = 512):
        self.data = pd.read_json(jsonl_file, lines=True).fillna("")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]  #  pandas库按数字序号（索引）来提取表格中的行或列
        message = [
            {'role':'system','content':'你是一个机器学习专家，正在进行知识蒸馏，请根据以下指令和输入，生成详细的推导过程并给出最终答案'},
            {'role':'user','content':row.get("instruction","")},            
        ]
        
        prompt = self.tokenizer.apply_chat_template(
            message,
            tokenize=False, # 不要立即转换成 token id，先保留文本形式，方便后续添加生成提示词
            add_generation_prompt=True, # 生成提示词，告诉模型接下来要生成内容了<im_start>，符合生成式模型习惯
        )


        # 利用tokenizer将文本转换为模型所需的ID序列：
        encoded = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        # tokenizer 返回的 encoded 是一个字典，包含 input_ids 和 attention_mask 等键，
        # 每个键对应一个张量，形状通常是 [1, max_length]，
        # 因为我们设置了 return_tensors="pt" 
        # 和 padding="max_length"。
        '''
        encoded形状：
        {
            'input_ids': tensor([[151644, 8948, 198, ..., 151645, 151643, 151643]]), 
            'attention_mask': tensor([[1, 1, 1, ..., 1, 0, 0]])
        }
        '''
        # 因此，我们需要使用 squeeze(0) 来去掉第一个维度，使其变成 [max_length] 的一维张量，
        # 或者保持为 [1, max_length] 的二维张量，
        # 根据模型输入要求来调整。
        # [1,512] 类似这样的二维向量

        input_ids = encoded["input_ids"].squeeze(0) # 删去大小为一的维度
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone() # 复制一个副本，防止元数据（input_ids）被污染
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,# 注意力掩码，告诉模型哪里是真实的输入，那些是padding部分内容
            "labels": labels,
            "query": row.get("instruction", ""),
            "output": row.get("output", "")
        }# 前三个是必要的模型输入，后两个是为了后续分析和调试方便而保留的原始文本数据


def create_dataloader(jsonl_path: str, tokenizer: AutoTokenizer, batch_size: int, max_length: int):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = LLMPromptDataset(jsonl_file=jsonl_path, tokenizer=tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)


def kd_loss(student_logits, teacher_logits, attention_mask, temperature: float):
    s_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    t_probs = F.softmax(teacher_logits / temperature, dim=-1)

    # KL 按 token 求和，再根据有效 token 做平均
    token_kl = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1)
    active_loss = token_kl * attention_mask
    loss = active_loss.sum() / attention_mask.sum()
    return loss * (temperature**2)


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 初始化教师和学生模型
    teacher_model = Teacher_model(TEACHER_MODEL).init_teacher_model().to(device)
    teacher_tokenizer = Teacher_model(TEACHER_MODEL).init_tokenizer()
    student_model = Student_model(STUDENT_MODEL).init_student_model().to(device)
    student_tokenizer = Student_model(STUDENT_MODEL).init_tokenizer()
    # 加载数据集
    # with open('./prompt_json.jsonl', 'r', encoding='utf-8') as f:

    # 假设输入的SCSV文件路径
    scsv_path = "./input.csv"
    jsonl_path = "./input.jsonl"

    batch_size = 4
    max_length = MAX_LENGTH
    
    # 获取数据集
    dataLoader = create_dataloader(jsonl_path,teacher_tokenizer,batch_size,max_length)
    '''
    这里数据集的字典类型与dataset是一样的，但是input_ids和attention_mask已经被叠加了一个batch维度，变成了 [batch_size, max_length] 的形状。
    例如，如果 batch_size=4，max_length=512，那么 input_ids 的形状就是 [4, 512]，attention_mask 的形状也是 [4, 512]
    '''
    
    
    teacher_model.eval()
    student_model.train()

    alpha = 0.4
    T = TEMPERATURE
    epochs = EPOCHS
    lr = LR

    optimizer = torch.optim.AdamW(student_model.parameters(),lr=lr)
    
    for epoch in range(epochs):
        for batch in dataLoader:
            '''
            每次 for 循环执行一步，DataLoader 就在后台默默完成了：
            “随机挑4个数字 -> 找Dataset要这4条数据 
            -> 把4条数据拼成2D张量 -> 交给你” 这整套复杂的动作。
            直到索引用完，才会结束一个 epoch。
            '''
            input_ids = batch['input_ids'].to(device)
            true_labels = batch['labels'].to(device)
            with torch.no_grad():
                teacher_outputs = teacher_model(input_ids=input_ids)
                teacher_logits = teacher_outputs.logits  # [batch_size, seq_len, vocab_size]
            
            student_outputs = student_model(input_ids)
            student_logits = student_outputs.logits  # [batch_size, seq_len, vocab_size]

            # 计算硬标签 的loss
            hard_loss = F.cross_entropy(student_logits,true_labels)

            # 计算 KL散度  soft loss
            attention_mask = batch['attention_mask'].to(device)
            soft_loss = kd_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                attention_mask=attention_mask,
                temperature=T,
            )

            # 得到标准的distilling loss函数
            loss = alpha * hard_loss +(1-alpha)*soft_loss*T*T

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1}/{epoch} 完成 Loss {loss.item():.4f}')
        # 1. 定义你要保存的最终目录
    final_save_path = "./qwen_student_lora_final"
    os.makedirs(final_save_path, exist_ok=True)
    
    # 2. 保存 Student 模型 (只保存 LoRA 权重，通常只有几十MB)
    student_model.save_pretrained(final_save_path)
    
    # 3. 保存对应的 Tokenizer (极其重要，防止以后词表丢失)
    student_tokenizer.save_pretrained(final_save_path)
    
    print(f" 模型和分词器已成功保存至：{final_save_path}")
if __name__ =='__main__':
    train()