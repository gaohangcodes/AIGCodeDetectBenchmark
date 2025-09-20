import torch
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import logging as tflog
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
import pandas as pd
from tqdm import tqdm
import warnings
import logging
import os
import random
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, message='overflowing')
tflog.set_verbosity_error()

from datetime import datetime
import os

# 获取当前时间
now = datetime.now()
folder_name = 'project_CEISEE2025/checkpoints/' + now.strftime('%Y-%m-%d_%H-%M-%S')
# 创建文件夹
try:
    os.makedirs(folder_name, exist_ok=True)  # 如果文件夹已经存在，则不会报错
    print(f"文件夹 '{folder_name}' 创建成功")
except Exception as e:
    print(f"创建文件夹时出错: {e}")

current_ck_path = folder_name
#current_ck_path = 'project_CEISEE2025/checkpoints/2025-07-12_22-53-32'

# current_ck_path = 'project_CEISEE2025/checkpoints/bert_java'
# logger.info('当前数据集:' + temp_Testdataroot)
# current_ck_path = 'project_CEISEE2025/checkpoints/2025-07-02_10-09-52'
def seed_torch(seed=1029):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)  # 为CPU设置随机种子
    torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # 为所有GPU设置随机种子
    random.seed(seed)
    np.random.seed(seed)


def setup_logger(path):
    # 创建一个logger对象
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)  # 设置最低的日志级别

    # 创建一个文件处理器，并设置其日志格式
    file_handler = logging.FileHandler(os.path.join(path, 'logger.txt'), mode='a', encoding='utf-8')  # 'a' 表示追加模式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    # 将处理器添加到logger
    logger.addHandler(file_handler)

    return logger


logger = setup_logger(current_ck_path)

path_list = [
    'aig code dataset1/processed files/merged_data.tsv'
]

train_id = 0
save_path = current_ck_path + "/bert_finetuned"
# 读取CSV文件
df = pd.read_csv(path_list[train_id])  # 修改为你的CSV文件路径

# 获取句子列和标签
question0 = df['Problem_'+str(train_id)].tolist()
#a = question[0]
#print(len(a),a[-1],'***',a[-2])
answer_n = df['Python Code'].tolist()
answer_p = df['GPT Answer_'+str(train_id)].tolist()

data_idx = [i for i in range(len(question0))]
random.seed(0)
random.shuffle(data_idx)
train_idx = data_idx[:int(len(question0)*0.7)]
valid_idx = data_idx[int(len(question0)*0.7):int(len(question0)*0.8)]
test_idx = data_idx[int(len(question0)*0.8):]




train_answer_n = [answer_n[idx] for idx in train_idx]
val_answer_n = [answer_n[idx] for idx in valid_idx]

train_answer_p = [answer_p[idx] for idx in train_idx]
val_answer_p = [answer_p[idx] for idx in valid_idx]

train_sentences = train_answer_n + train_answer_p
val_sentences = val_answer_n + val_answer_p
train_labels = [0] * len(train_answer_n) + [1]*len(train_answer_p)
val_labels = [0] * len(val_answer_n) + [1] * len(val_answer_p)

# 设置模型参数
MAX_LEN = 512
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 1e-5

# print(len(question), len(answer), len(labels))
from sklearn.metrics import average_precision_score, precision_recall_curve, accuracy_score
from tqdm import tqdm


def train_epoch(model, data_loader, optimizer):
    total_loss = 0
    correct_predictions = 0

    model.train()
    total_loss = 0
    for batch in tqdm(data_loader):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=1)  # .cpu().numpy()
        correct_predictions += torch.sum(predictions == labels)
        # break

    return total_loss / len(data_loader), correct_predictions.double() / len(data_loader.dataset)


from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix


def eval_epoch(model, data_loader):
    model.eval()
    total_loss = 0
    correct_predictions = 0
    y_pred = []
    y_true = []
    with torch.no_grad():
        for batch in tqdm(data_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            y_pred.extend(torch.argmax(logits, dim=1).cpu().numpy())
            # loss = outputs.loss
            total_loss += 0  # loss.item()

            # outputs = nn.Sigmoid()(outputs)

            y_true.extend(labels.cpu().numpy())
            # break

        y_true, y_pred = np.array(y_true), np.array(y_pred)
        acc = accuracy_score(y_true, y_pred)
        ap = average_precision_score(y_true, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        tpr = tp / (tp + fn)  # TPR 或 Recall
        tnr = tn / (tn + fp)  # TNR

    return total_loss / len(data_loader), acc, ap, tpr, tnr

import torch.nn as nn

train_path = 'project_CEISEE2025/CodeGPTSensor-main/dataset/java/train.jsonl'
valid_path = 'project_CEISEE2025/CodeGPTSensor-main/dataset/java/valid.jsonl'
test_path = 'project_CEISEE2025/CodeGPTSensor-main/dataset/java/test.jsonl'

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.nn import functional as F
import torch
import random

import json


# 定义数据集类
class CodeDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer):
        
        self.labels = labels
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_len = 512

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        x = self.sentences[idx]
        x = str(x)
        encoded = self.tokenizer(
            x,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        label = self.labels[idx]

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class TestDataset(Dataset):
    def __init__(self, directory, tokenizer):

        sentences = []
        labels = []
        for filename in os.listdir(directory):
            # label = int(filename.split('_')[0])
            with open(os.path.join(directory, filename), 'r') as f:
                code = f.read()
                sentences.append(code)
                if 'nankai' in os.path.join(directory, filename):
                    labels.append(0)
                else:
                    label = int(filename.split('_')[0])
                    labels.append(label)
                # self.samples.append((code, label))

        self.labels = labels
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_len = 512

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        x = self.sentences[idx]
        encoded = self.tokenizer(
            str(x),
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        label = self.labels[idx]

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset, Dataset
import torch
from sklearn.metrics import accuracy_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "roberta-base"
tokenizer = RobertaTokenizer.from_pretrained(model_name)
model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
model.to(device)

train_sentences = train_answer_n + train_answer_p
val_sentences = val_answer_n + val_answer_p
train_labels = [0] * len(train_answer_n) + [1]*len(train_answer_p)
val_labels = [0] * len(val_answer_n) + [1] * len(val_answer_p)

train_path = 'project_CEISEE2025/GPTSniffer-master/DATASETS/RQ1/C1/CONF/training_data'
valid_path = 'project_CEISEE2025/GPTSniffer-master/DATASETS/RQ1/C1/CONF/testing_data'
train_dataset = CodeDataset(train_sentences, train_labels, tokenizer)
valid_dataset = CodeDataset(val_sentences, val_labels, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=True)
#test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)

path_list = [
    'aig code dataset1/variant_1_full.csv',
    'aig code dataset1/variant_2_full.csv',
    'aig code dataset1/variant_3_full.csv',
    'aig code dataset1/variant_4_full.csv',
    'aig code dataset1/variant_5_full.csv',
    'aig code dataset1/variant_6_full.csv',
    'aig code dataset1/variant_7_full.csv',
    'aig code dataset1/variant_8_full.csv',
    'aig code dataset1/variant_9_full.csv',
    'aig code dataset1/variant_10_full.csv',
    'aig code dataset1/variant_11_full.csv',
    'aig code dataset1/variant_12_full.csv',
    'aig code dataset1/variant_13_full.csv',
]

for seed in [0]:
    seed_torch(seed)
    LEARNING_RATE = 1e-5
    # detector = MyNetwork(model)
    # model = myModel(model_base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    tempsavepath = current_ck_path + '/' + str(seed)
    logger.info('当前seed:' + str(seed))
    # 6. 开始训练
    epochs = 100
    max_valid_acc = 0
    early_stop_counter = 0
    for epoch in range(epochs):
        logger.info(f"Epoch: {epoch}")
        train_loss, train_acc = train_epoch(model, train_loader, optimizer)
        logger.info(f"Train loss: {train_loss}, Train accuracy: {train_acc}")

        val_loss, val_acc, val_ap, _, _ = eval_epoch(model, valid_loader)
        logger.info(f"Validation loss: {val_loss}, Validation accuracy: {val_acc}")

        if val_acc > max_valid_acc:
            max_valid_acc = val_acc
            early_stop_counter = 0
            torch.save(model.state_dict(), tempsavepath)
        else:
            early_stop_counter += 1
            if early_stop_counter == 5:
                print('早停')
                break
    model.load_state_dict(torch.load(tempsavepath))
    results = []
    for i in range(13):
        
        if i != train_id:
            
            #question = df['Problem'].tolist()
            tempanswer_n = df['Python Code'].tolist()
            tempanswer_p = df['GPT Answer_'+str(i)].tolist()

            test_question = [question0[idx] for idx in test_idx]
            test_tempanswer_n = [tempanswer_n[idx] for idx in test_idx]
            test_tempanswer_p = [tempanswer_p[idx] for idx in test_idx]
            

            
            templabels = [0] * len(test_question) + [1] * len(test_question)
            #question = test_question * 2
            answer = test_tempanswer_n + test_tempanswer_p

            test_dataset = CodeDataset(answer, templabels, tokenizer)
            
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
            

            test_loss, test_acc, test_ap, test_tpr, test_tnr = eval_epoch(model, test_loader)
            logger.info('当前测试id'+str(i))
            logger.info(f"Test loss: {test_loss}, Test accuracy: {test_acc}, test_tpr:{test_tpr},test_tnr:{test_tnr}")
            results.append(test_acc)
        logger.info('当前均值'+str(sum(results)/12))