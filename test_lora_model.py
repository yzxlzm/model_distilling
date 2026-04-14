"""
加载 Hugging Face 基座模型并挂载 LoRA 权重，做一次最短生成测试。
用法示例：
  python test_lora_model.py --lora-path ./qwen_lora_ml
  python test_lora_model.py --base-model Qwen/Qwen3.5-4B --lora-path ./qwen_lora_general --prompt "什么是过拟合？"
显存紧张可加：--load-in-4bit（与 student_study.py 训练时量化方式一致）
"""
import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
if _hf_token:
    import huggingface_hub

    huggingface_hub.login(token=_hf_token)


def parse_args():
    p = argparse.ArgumentParser(description="测试挂载 LoRA 后的 HF 因果语言模型生成")
    p.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-4B", help="基座模型 ID 或本地路径")
    p.add_argument(
        "--lora-path",
        type=str,
        default="./qwen_lora_ml",
        help="LoRA 权重目录（含 adapter_config.json 等）",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default="用一两句话解释什么是梯度消失。",
        help="用户问题（单轮对话）",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help="4bit 加载基座（省显存，与 QLoRA 训练环境一致）",
    )
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.lora_path):
        raise FileNotFoundError(f"找不到 LoRA 目录: {args.lora_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if args.load_in_4bit:
        qconfig = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=qconfig,
            torch_dtype=torch_dtype,
            device_map={"": 0} if torch.cuda.is_available() else None,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base, args.lora_path)
    model.eval()

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        '''
        得到输入的token id
        tokenizer的输出格式：
        {
            "input_ids": [1, 2, 3, 4, 5],
            "attention_mask": [1, 1, 1, 1, 1]
        }
        '''

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature if args.temperature > 0 else None,
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 只解码新增部分（可选：整段解码）
    new_tokens = out_ids[0, inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    print("--- 用户 ---")
    print(args.prompt)
    print("--- 模型 ---")
    print(reply)


if __name__ == "__main__":
    main()
