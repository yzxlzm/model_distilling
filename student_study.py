import argparse
import os
import torch
import json
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, PeftModel, prepare_model_for_kbit_training

# 使用环境变量登录，避免把 token 写进代码：
#   PowerShell: $env:HF_TOKEN="你的token"
#   或先运行: huggingface-cli login
_hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
if _hf_token:
    import huggingface_hub
    huggingface_hub.login(token=_hf_token)

# ---------- 8GB 单卡友好默认（可按显存再调）----------
MAX_LENGTH = 384  # 512 若 OOM 可改为 256
MICRO_BATCH_SIZE = 1  # 每步实际前向的 batch，越小越省显存
GRADIENT_ACCUMULATION_STEPS = 8  # 有效 batch ≈ MICRO_BATCH_SIZE * 此值
NUM_WORKERS = 0  # Windows 上多进程 DataLoader 易出问题，保持 0 更稳

# 两套 LoRA：分别对应「机器学习问答」与「通用问答」数据；路径可按需修改
TASK_CONFIG = {
    "ml": {
        "jsonl_path": "./cot_dataset.jsonl",
        "output_dir": "./qwen_lora_ml",
    },
    "general": {
        "jsonl_path": "./cot_dataset_general.jsonl",
        "output_dir": "./qwen_lora_general",
    },
}

class STU_DATASET(Dataset):
    def __init__(self,json_path,tokenizer,max_length=512):
        self.data = []
        with open(json_path,'r',encoding='utf-8') as file:
            for row in file:
                if row.strip():
                    self.data.append(json.loads(row))
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,index):
        
        # 获取一个Q&A
        item = self.data[index]
        
        # 将Q&A转为Qwen模型可以理解的格式
        # text = f"<|im_start|>user\n{item['instruction']}<|im_end|>\n<|im_start|>assistant\n{item['output']}<|im_end|>"
        prompt_messages = [
            {'role' : 'user','content' : item['instruction']},
        ]
        
        # 得到提示词部分
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, # 问题
            tokenize = False,
            add_generation_prompt = True,
        )
        
        prompt_ids = self.tokenizer(prompt_text,add_special_tokens = False)
        prompt_len = len(prompt_ids['input_ids']) # 提示词部分长度
        
        full_messages = [
            {'role':'user','content':item['instruction']},
            {'role':'assistant','content':item['output']}
        ] 
        
        full_text = self.tokenizer.apply_chat_template(
            full_messages,
            tokenize = False,
            add_generation_prompt = False
        )
        
        encodings = self.tokenizer(
            full_text, # 对应文本
            truncation = True,  # 需要文本截断 防止异常文本过长
            max_length = self.max_length, # 设置最长
            padding = 'max_length',  # 不足最长的文本补足到最长
            return_tensors = 'pt'  # 设置返回格式为 pytorch
        )

        input_ids = encodings['input_ids'][0]
        attention_mask = encodings['attention_mask'][0]
        
        # 标签就是inpts的复制：即teacher模型的输出
        labels = input_ids.clone()
        
        actual_prompts_len = min(prompt_len,self.max_length)
        labels[:actual_prompts_len] = -100 # 将prompt部分labels设置为-100 在计算loss时忽略，防止student模型学习到提示词部分
        
        # 将padding部分设置为-100 在计算loss时忽略
        labels[attention_mask == 0] = -100
        
        return {
            'input_ids' : input_ids,
            'attention_mask':attention_mask,
            'labels':labels
        }
        
def get_stu_model(model_name: str):
    model_id = model_name
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,                  # 开启 4-bit 加载
        bnb_4bit_compute_dtype=torch.float16, # 计算时仍然保持 16-bit 以保证精度
        bnb_4bit_quant_type="nf4",          # 使用 QLoRA 标准的 nf4 量化类型
        bnb_4bit_use_double_quant=True      # 开启双重量化，进一步压榨显存
    )
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        torch_dtype=torch_dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    stu_model = get_peft_model(model, lora_config)
    stu_model.gradient_checkpointing_enable()
    stu_model.print_trainable_parameters()
    return stu_model, tokenizer


def train(model: PeftModel, tokenizer, jsonl_path: str, save_path: str):
    os.makedirs(save_path, exist_ok=True)
    dataset = STU_DATASET(jsonl_path, tokenizer, max_length=MAX_LENGTH)
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # FP16 混合精度下用 GradScaler 更稳；BF16 一般不需要
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    model.train()
    epochs = 3
    lr = 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr)
    optimizer.zero_grad(set_to_none=True)

    step_losses = []
    epoch_avg_losses = []
    global_step = 0

    for epoch in range(epochs):
        total_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")

        for step, batch in enumerate(progress_bar):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            loss = output.loss / GRADIENT_ACCUMULATION_STEPS

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (step + 1) == len(dataloader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step_loss = output.loss.detach().item()
            total_loss += step_loss
            step_losses.append(
                {
                    "global_step": global_step,
                    "epoch": epoch + 1,
                    "step_in_epoch": step,
                    "loss": step_loss,
                }
            )
            global_step += 1
            progress_bar.set_postfix({"loss": f"{step_loss:.4f}"})

        avg_loss = total_loss / len(dataloader)
        epoch_avg_losses.append({"epoch": epoch + 1, "avg_loss": avg_loss})
        print(f"Epoch {epoch + 1} 结束，平均 Loss {avg_loss:.4f}")

    history_path = os.path.join(save_path, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "micro_batch_size": MICRO_BATCH_SIZE,
                "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                "epochs": epochs,
                "lr": lr,
                "max_length": MAX_LENGTH,
                "step_losses": step_losses,
                "epoch_avg_losses": epoch_avg_losses,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"训练指标已写入 {history_path}，可用 plot_training.py 作图")

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"训练完成，LoRA 权重保存至 {save_path}")
            


def parse_args():
    p = argparse.ArgumentParser(
        description="SFT：按任务训练不同 LoRA（机器学习 / 通用问答）。每种任务单独跑一遍，得到各自权重目录。"
    )
    p.add_argument(
        "--task",
        choices=("ml", "general"),
        default="ml",
        help="ml=机器学习问答；general=通用问答（需准备对应 jsonl）",
    )
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B", help="基座模型 ID 或本地路径")
    p.add_argument("--jsonl", type=str, default=None, help="覆盖该任务默认的 JSONL 数据路径")
    p.add_argument("--output-dir", type=str, default=None, help="覆盖该任务默认的 LoRA 保存目录")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = TASK_CONFIG[args.task]
    jsonl_path = args.jsonl or cfg["jsonl_path"]
    save_path = args.output_dir or cfg["output_dir"]

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(
            f"找不到训练数据: {jsonl_path}\n"
            f"请准备每行一条 JSON，字段含 instruction、output（与现有 cot 格式一致）。\n"
            f"通用任务默认文件为 {TASK_CONFIG['general']['jsonl_path']}，可自行复制/拆分数据后命名。"
        )

    stu_model, stu_tokenizer = get_stu_model(args.model)
    train(stu_model, stu_tokenizer, jsonl_path=jsonl_path, save_path=save_path)