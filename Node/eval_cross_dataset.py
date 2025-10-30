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

def get_k_shot_mask(y, mode, train):
    # mode means k in k-shot, if mode == 'full' means use all the data
    if mode == 'full':
        return train
    else:
        # use k-shot for each class
        top_k = mode
        selected_indices = []
        labels = y[train]
        nclass = torch.max(y).item() + 1
        for class_idx in range(nclass):
            mask = (labels == class_idx) 
            true_indices = torch.where(mask)[0]
            sampled_indices = true_indices[torch.randint(0, len(true_indices), (top_k,))]
            selected_indices.append(train[sampled_indices])
        selected_indices = torch.cat(selected_indices, dim=0)
        return selected_indices

def main_worker(args, config):
    print(args, config)
    seed_everything(args.seed)
    device = 'cuda:{}'.format(args.cuda)
    torch.cuda.set_device(args.cuda)

    epoch = config['epoch']
    lr = config['lr']
    weight_decay = config['weight_decay']
    nclass = config['nclass']
    nlayer = config['nlayer']
    hidden_dim = config['hidden_dim']
    num_heads = config['num_heads']
    tran_dropout = config['tran_dropout']
    feat_dropout = config['feat_dropout']
    prop_dropout = config['prop_dropout']
    norm = config['norm']
    label_embs = get_label_embs(args.valid)
    label_embs = F.normalize(label_embs, p=2, dim = 1)
    if 'signal' in args.valid:
        e, u, x, y, m = torch.load('data/{}.pt'.format(args.valid))
        
        e, u, x, y, m = e.cuda(), u.cuda(), x.cuda(), y.cuda(), m.cuda()
        mask = torch.where(m == 1)
        x = x[:, args.image].unsqueeze(1)
        y = y[:, args.image]
    else:
        e, u, x, y = torch.load('data/{}.pt'.format(args.valid))
        x = x.float()
        print("e:", e.shape)
        print("u:", u.shape)
        print("x:", x.shape)
        if len(y.size()) > 1:
            if y.size(1) > 1:
                y = torch.argmax(y, dim=1)
            else:
                y = y.view(-1)

        train, valid, test = get_split(args.valid, y, nclass, args.seed) 
        train, valid, test = map(torch.LongTensor, (train, valid, test))
    

    label_embs = get_label_embs_k_shot(y, x, 3, train, nclass)
    x = torch.mm(x, label_embs.t())
    x = x/0.05
    e, u, x, y = e.cuda(), u.cuda(), x.cuda(), y.cuda()
    train, valid, test = train.cuda(), valid.cuda(), test.cuda()
    label_embs = label_embs.detach().to(device)
    nfeat = x.size(1)
    net = Specformer(nlayer, hidden_dim, num_heads, tran_dropout, feat_dropout, prop_dropout, norm).cuda()
    state_dict = torch.load(f'checkpoints/{args.dataset}_best.pt')
    net.load_state_dict(state_dict, strict=True)  # strict=False以防万一特征维不完全匹配
    print(count_parameters(net))

    res = []
    # evaluation = torchmetrics.Accuracy(task='multiclass', num_classes=nclass)
    
    # add few-shot evaluation
    for idx in range(epoch):
        net.train()

    net.eval()
    logits = net(e, u, x)
    print('e shape:', e.shape)
    print('e max:', e.max().item(), 'e min:', e.min().item())
    print('any nan:', torch.isnan(e).any().item(), 'any inf:', torch.isinf(e).any().item())
    print('inf indices:', torch.where(torch.isinf(e)))

    logits = F.normalize(logits, p=2, dim = 1)

    if 'signal' in args.valid:
        logits = logits.view(y.size())
        r2 = r2_score(y[mask].data.cpu().numpy(), logits[mask].data.cpu().numpy())
        sse = torch.square(logits[mask] - y[mask]).sum().item()
        print(r2, sse)
    else:
        # label_embs = get_label_embs_k_shot(y, logits, 5, train, nclass).to(device)

        print(torch.isnan(logits).any(), torch.isnan(label_embs).any())
        # logits = torch.mm(logits, label_embs.transpose(1, 0))
        # logits = torch.div(logits, 1) # temperature
        print(torch.isnan(logits).any(), torch.isinf(logits).any())

        total_loss = F.cross_entropy(logits, y).item()

        total_acc = evaluation(logits, y)
        res.append([total_loss, total_acc])

        print(total_loss, total_acc)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', type=int, default=2)
    parser.add_argument('--dataset', default='cora')
    parser.add_argument('--valid', default='cora')
    parser.add_argument('--image', type=int, default=0)
    parser.add_argument('--mode', type=str, default='full', help='full or k-shot')

    args = parser.parse_args()
    
    if 'signal' in args.valid:
        config = yaml.load(open('config.yaml'), Loader=yaml.SafeLoader)['signal']
    else:
        config = yaml.load(open('config.yaml'), Loader=yaml.SafeLoader)[args.valid]

    main_worker(args, config)