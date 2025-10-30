import time
import yaml
import copy
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from sklearn.metrics import roc_auc_score, mean_absolute_error, accuracy_score, r2_score
from model_node import Specformer
from utils import count_parameters, init_params, seed_everything, get_split
import matplotlib.pyplot as plt
import seaborn as sns

def get_label_embs_k_shot(y, embs, mode, train, nclass):
    # first get all the training data according to each class
    embs = embs[train]
    labels = y[train]
    label_embs = torch.zeros((nclass, embs.shape[1]))
    # mode means k in k-shot, if mode == 'full' means use all the data
    if mode == 'full':
        for class_idx in range(nclass):
            mask = (labels == class_idx) 
            mean_feature = embs[mask].mean(dim=0).reshape(1, -1)
            mean_feature = F.normalize(mean_feature, p=2, dim = 1)
            label_embs[class_idx] = mean_feature.reshape(-1)
        return label_embs
    else:
        # use k-shot for each class
        top_k = mode
        for class_idx in range(nclass):
            mask = (labels == class_idx) 
            true_indices = torch.where(mask)[0]
            sampled_indices = true_indices[torch.randint(0, len(true_indices), (top_k,))]
            # print(f'class {class_idx} sampled indices: {sampled_indices}')
            mean_feature = embs[sampled_indices].mean(dim=0).reshape(1, -1)
            mean_feature = F.normalize(mean_feature, p=2, dim = 1)
            label_embs[class_idx] = mean_feature.reshape(-1)
        return label_embs

def get_label_embs(dataset):
    label_embs = torch.load(f'label/{dataset}/llm_y.pt')
    return label_embs

def evaluation(logits, labels):
    preds = torch.argmax(logits, dim=1)
    acc = accuracy_score(labels.detach().cpu().numpy(), preds.detach().cpu().numpy())
    return acc

def load_dataset(dataset):
    label_embs = get_label_embs(dataset)
    label_embs = F.normalize(label_embs, p=2, dim = 1)

    e, u, x, y = torch.load('data/{}.pt'.format(dataset))
    x = x.float()
    nclass = torch.max(y).item() + 1
    train, valid, test = get_split(dataset, y, nclass, args.seed) 
    train, valid, test = map(torch.LongTensor, (train, valid, test))
    label_embs = get_label_embs_k_shot(y, x, 5, train, nclass)
    x = torch.mm(x, label_embs.t())
    x = x/0.05
    print(x.shape)
    e, u, x, y = e.cuda(), u.cuda(), x.cuda(), y.cuda()

    if len(y.size()) > 1:
        if y.size(1) > 1:
            y = torch.argmax(y, dim=1)
        else:
            y = y.view(-1)


    train, valid, test = train.cuda(), valid.cuda(), test.cuda()

    return e,u,x,y,label_embs,train,valid,test

def train_one_epoch(epoch, dataset, e, u, x, y, label_embs, train, valid, net, optimizer,  device):
    net.train()
    # label_embs = get_label_embs_k_shot(y, logits, 10, train, nclass).to(device)
    label_embs = label_embs.detach().to(device)

    logits = net(e, u, x)
    # get label embeddings w/ k-shot
    logits = F.normalize(logits, p=2, dim = 1)
    # nclass = torch.max(y).item() + 1

    # logits = torch.mm(logits, label_embs.transpose(1, 0))
    # logits = torch.div(logits, 0.05) # temperature
    loss = F.cross_entropy(logits[train], y[train]) 
    val_acc = evaluation(logits[valid], y[valid])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch}:{dataset}\'s Train Loss: {loss.item():.4f}, Valid Acc: {val_acc:.4f}')
    return

def validate(dataset, e, u, x, y, label_embs, valid, net, device):
    net.eval()
    label_embs = label_embs.detach().to(device)
    logits = net(e, u, x)
    logits = F.normalize(logits, p=2, dim = 1)
    # nclass = torch.max(y).item() + 1
    # # label_embs = get_label_embs_k_shot(y, logits, 5, train, nclass).to(device)
    # logits = torch.mm(logits, label_embs.transpose(1, 0))
    # logits = torch.div(logits, 0.05) # temperature
    val_loss = F.cross_entropy(logits[valid], y[valid]).item()
    val_acc = evaluation(logits[valid], y[valid])
    print(f'{dataset}\'s Validation Loss: {val_loss:.4f}, Valid Acc: {val_acc:.4f}')
    return val_loss, val_acc

# def plot_heatmap(matrix, title, save_path):
#     """
#     绘制热力图。
#     Args:
#         matrix (torch.Tensor): 输入矩阵，形状为 [N, C]。
#         title (str): 图的标题。
#         save_path (str): 保存路径。
#     """
#     matrix = matrix.detach().cpu().numpy()  # 转换为 NumPy 数组
#     plt.figure(figsize=(12, 10))  # 调整图像大小
#     sns.heatmap(
#         matrix,
#         cmap='viridis',
#         cbar=True,
#         square=True,  # 方形方格
#         linewidths=0.5,  # 增加方格之间的间隔线
#         annot=True,  # 如果需要显示数值，可以设置为 True
#         fmt=".2f"
#     )
#     plt.title(title, fontsize=16)  # 调整标题字体大小
#     plt.xlabel('Classes', fontsize=14)  # 调整 x 轴标签字体大小
#     plt.ylabel('Samples', fontsize=14)  # 调整 y 轴标签字体大小
#     plt.xticks(fontsize=12)  # 调整 x 轴刻度字体大小
#     plt.yticks(fontsize=12)  # 调整 y 轴刻度字体大小
#     plt.savefig(save_path, dpi=300)  # 增加分辨率
#     plt.close()

# def validate_and_save_heatmap(e, u, x, y, label_embs, samples, net, device, save_path):
#     """
#     验证并保存 logits 和 label_embs 的热力图。
#     """
#     net.eval()
#     label_embs = label_embs.detach().to(device)
#     logits = net(e, u, x)
#     logits = F.normalize(logits, p=2, dim=1)
#     logits = logits[samples] 
#     logits = torch.mm(logits, label_embs.transpose(1, 0))  # 计算 logits 和 label_embs 的相似性
#     logits = torch.div(logits, 0.05)  # temperature scaling
#     plot_heatmap(logits, "Logits Heatmap", save_path)
#     return logits

def main_worker(args, config):
    print(args, config)
    seed_everything(args.seed)
    device = 'cuda:{}'.format(args.cuda)
    torch.cuda.set_device(args.cuda)

    epoch = config['epoch']
    lr = config['lr']
    weight_decay = config['weight_decay']
    nlayer = config['nlayer']
    hidden_dim = config['hidden_dim']
    num_heads = config['num_heads']
    tran_dropout = config['tran_dropout']
    feat_dropout = config['feat_dropout']
    prop_dropout = config['prop_dropout']
    norm = config['norm']
    

    min_loss = 100.0
    max_acc = 0
    counter = 0
    # evaluation = torchmetrics.Accuracy(task='multiclass', num_classes=nclass)
    e_trains = []
    u_trains = []
    x_trains = []
    y_trains = []
    train_trains = []
    valid_trains = []
    for dataset in args.datasets:
        e_train, u_train, x_train, y_train, label_embs_train, train_train, valid_train,_ = load_dataset(dataset)
        e_trains.append(e_train)
        u_trains.append(u_train)
        x_trains.append(x_train)
        y_trains.append(y_train)
        train_trains.append(train_train)
        valid_trains.append(valid_train)
    e_valid, u_valid, x_valid, y_valid, label_embs_valid, train_valid, valid_valid, _ = load_dataset(args.valid)

    # nfeat = x_trains[0].shape[-1]
    net = Specformer(nlayer, hidden_dim, num_heads, tran_dropout, feat_dropout, prop_dropout, norm).cuda()
    net.apply(init_params)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    print(count_parameters(net))

    print('x shape:', x_train.shape)
    # samples_train = random.sample(range(x_train.shape[0]), 10)
    # samples_valid = random.sample(range(x_valid.shape[0]), 10)
    # validate_and_save_heatmap(e_train, u_train, x_train, y_train, label_embs_train, samples_train, net, device, f"{args.dataset}_train_heatmap_before.png")
    # validate_and_save_heatmap(e_valid, u_valid, x_valid, y_valid, label_embs_valid, samples_valid, net, device, f"{args.valid}_valid_heatmap_before.png")
    for idx in range(epoch):
        for i,dataset in enumerate(args.datasets):
             train_one_epoch(idx, dataset,e_trains[i], u_trains[i], x_trains[i], y_trains[i], label_embs_train, train_trains[i], valid_trains[i], net, optimizer, device)
        # train_one_epoch(e_train, u_train, x_train, y_train, label_embs_train, train_train, valid_train, net, optimizer, device)
        val_loss, val_acc = validate(args.valid, e_valid, u_valid, x_valid, y_valid, label_embs_valid, valid_valid, net, device)
        if val_loss < min_loss:
            min_loss = val_loss
            max_acc = val_acc
            counter = 0
            best_state = copy.deepcopy(net.state_dict())
            torch.save(best_state, f"checkpoints/{args.valid}_best.pt")
            print(f"✅ Saved best model (epoch={idx}, {args.valid}'s val_loss={val_loss:.4f}, val_acc={val_acc:.4f})")
        else:
            counter += 1

        if counter == 100:
            print(max_acc)
            break

    print(max_acc)
    # 保存训练后的热力图
    net.load_state_dict(best_state, strict=True)
    # print("Saving final heatmaps...")
    # validate_and_save_heatmap(e_train, u_train, x_train, y_train, label_embs_train, samples_train, net, device, f"{args.dataset}_train_heatmap_after.png")
    # validate_and_save_heatmap(e_valid, u_valid, x_valid, y_valid, label_embs_valid, samples_valid, net, device, f"{args.valid}_valid_heatmap_after.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', type=int, default=2)
    parser.add_argument('--datasets',type=str, nargs='+', default=['cora'])
    parser.add_argument('--valid',type=str, default='cora')
    parser.add_argument('--image', type=int, default=0)

    args = parser.parse_args()
    
    config = yaml.load(open('config.yaml'), Loader=yaml.SafeLoader)[args.datasets[0]]

    main_worker(args, config)

