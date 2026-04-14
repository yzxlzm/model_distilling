from datasets import load_dataset
import dataset

# 传入数据集在 HF 上的“仓库名”
dataset_repo = "iamtarun/python_code_instructions_18k_alpaca"

# 加载整个数据集对象（包含所有 split）
dataset_dict = load_dataset(dataset_repo)
print(dataset_dict) 

# 或者：直接精准加载其中的“训练集”
train_dataset = load_dataset(dataset_repo, split="train")
print(train_dataset)
dataset_dict.save_to_disk("./my_offline_dataset_folder")