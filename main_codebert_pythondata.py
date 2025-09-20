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
#current_ck_path = 'project_CEISEE2025/checkpoints/codebert'


# logger.info('当前数据集:' + temp_Testdataroot)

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
    model.train()
    total_loss = 0
    correct_predictions = 0

    for batch in tqdm(data_loader):
        source_ids,source_mask,y = batch
        source_ids = source_ids.to(device)
        source_mask = source_mask.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        
        '''s1 = torch.stack(s1,0)
        s2 = torch.stack(s2,0)
        labels = torch.stack(labels,0)
        print(s1.shape,s2.shape,labels.shape)'''
        outputs = model(source_ids,source_mask)
        
        loss = nn.CrossEntropyLoss()(outputs,y)
        #print(outputs)
        #print(labels)
        #loss = nn.BCEWithLogitsLoss()(outputs.squeeze(-1),y.float())
        #logits = outputs.logits
        logits = outputs

        total_loss += loss.item()

        # 计算预测结果
        #predictions = torch.argmax(logits, dim=1)
        predictions = F.softmax(outputs,-1)[:,1] > 0.5#nn.Sigmoid()(outputs.squeeze(-1)) > 0.5
        correct_predictions += torch.sum(predictions == y)

        # 反向传播
        loss.backward()
        optimizer.step()
        #break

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
            source_ids,source_mask,y = batch
            source_ids = source_ids.to(device)
            source_mask = source_mask.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            
            '''s1 = torch.stack(s1,0)
            s2 = torch.stack(s2,0)
            labels = torch.stack(labels,0)
            print(s1.shape,s2.shape,labels.shape)'''
            outputs = model(source_ids,source_mask)
            
            #loss = nn.BCEWithLogitsLoss()(outputs.squeeze(-1),y.float())
            loss = nn.CrossEntropyLoss()(outputs,y)
            #logits = outputs.logits
            logits = outputs

            total_loss += loss.item()

            outputs = F.softmax(outputs,-1)[:,1]
            y_pred.extend(outputs.flatten().tolist())
            y_true.extend(y.flatten().tolist())
            #break

        y_true, y_pred = np.array(y_true), np.array(y_pred)
        acc = accuracy_score(y_true, y_pred > 0.5)
        ap = average_precision_score(y_true, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred>0.5).ravel()
        
        tpr = tp / (tp + fn)  # TPR 或 Recall
        tnr = tn / (tn + fp)  # TNR

    return total_loss / len(data_loader), acc, ap, tpr, tnr


import torch.nn as nn
class myModel(nn.Module):
    def __init__(self,model):
        super(myModel,self).__init__()
        
        self.model = model

        self.fc = nn.Linear(768,2)
    
    def forward(self,source_ids,source_mask):
        
        x = self.model(source_ids,source_mask)[1]

        #print(x.shape)
        
        x = self.fc(x)
        return x

train_path = 'project_CEISEE2025/CodeGPTSensor-main/dataset/python/train.jsonl'
valid_path = 'project_CEISEE2025/CodeGPTSensor-main/dataset/python/valid.jsonl'
test_path = 'project_CEISEE2025/CodeGPTSensor-main/dataset/python/test.jsonl'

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
        self.max_length = 512
    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        x = self.sentences[idx]
        x = str(x)
        source_tokens = tokenizer.tokenize(x)[:self.max_length-2]
        source_tokens =[tokenizer.cls_token]+source_tokens+[tokenizer.sep_token]
        source_ids =  tokenizer.convert_tokens_to_ids(source_tokens) 
        source_mask = [1] * (len(source_tokens))
        padding_length = self.max_length - len(source_ids)
        source_ids+=[tokenizer.pad_token_id]*padding_length
        source_mask+=[0]*padding_length
        label = self.labels[idx]

        label= torch.tensor(self.labels[idx], dtype=torch.long)
        #x=tokenizer.convert_tokens_to_ids(x)
        #x = torch.tensor(x).to(device).squeeze(0)
        source_ids = torch.tensor(source_ids).to(device)
        source_mask = torch.tensor(source_mask).to(device)
        return source_ids,source_mask,label
    

class TestDataset(Dataset):
    def __init__(self, directory, tokenizer):
        sentences = []
        labels = []
        sentences = []
        labels = []
        for filename in os.listdir(directory):
            
            with open(os.path.join(directory, filename), 'r') as f:
                code = f.read()
                sentences.append(code)
                if 'nankai' in os.path.join(directory, filename):
                    labels.append(0)
                else:
                    label = int(filename.split('_')[0])
                    labels.append(label)
                #self.samples.append((code, label))
        self.labels = labels
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_length = 512
    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        x = self.sentences[idx]
        source_tokens = tokenizer.tokenize(x)[:self.max_length-2]
        source_tokens =[tokenizer.cls_token]+source_tokens+[tokenizer.sep_token]
        source_ids =  tokenizer.convert_tokens_to_ids(source_tokens) 
        source_mask = [1] * (len(source_tokens))
        padding_length = self.max_length - len(source_ids)
        source_ids+=[tokenizer.pad_token_id]*padding_length
        source_mask+=[0]*padding_length
        label = self.labels[idx]

        label= torch.tensor(self.labels[idx], dtype=torch.long)
        #x=tokenizer.convert_tokens_to_ids(x)
        #x = torch.tensor(x).to(device).squeeze(0)
        source_ids = torch.tensor(source_ids).to(device)
        source_mask = torch.tensor(source_mask).to(device)
        return source_ids,source_mask,label
    
import torch
from transformers import RobertaTokenizer, RobertaConfig, RobertaModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = RobertaTokenizer.from_pretrained("codebert-base")
model_base = RobertaModel.from_pretrained("codebert-base")
model_base.to(device)
#model.to(device)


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

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=True)
#test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
for seed in [0]:
    seed_torch(seed)
    LEARNING_RATE = 1e-5
    
    model = myModel(model_base)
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

        val_loss, val_acc, val_ap,_,_ = eval_epoch(model, valid_loader)
        logger.info(f"Validation loss: {val_loss}, Validation accuracy: {val_acc}")

        if val_acc > max_valid_acc:
            max_valid_acc = val_acc
            early_stop_counter = 0
            torch.save(model.state_dict(),tempsavepath)
        else:
            early_stop_counter += 1
            if early_stop_counter == 5:
                print('早停')
                break

    model.load_state_dict(torch.load(tempsavepath))
    #model.load_state_dict(torch.load(tempsavepath))
    #test_loss, test_acc, test_ap = eval_epoch(model, test_loader)
    #logger.info(f"Test loss: {test_loss}, Test accuracy: {test_acc}")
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