import sys
import os
import math
import time
import pickle as pkl
import scipy as sp
from scipy import io
import numpy as np
import pandas as pd
import networkx as nx
import dgl
import torch
from sklearn.preprocessing import label_binarize
from ogb.nodeproppred.dataset_dgl import DglNodePropPredDataset
from numpy.linalg import eig, eigh
from scipy.sparse import csr_matrix, lil_matrix, vstack, coo_matrix, diags, eye
from scipy.sparse.linalg import eigsh
import warnings
from utils import seed_everything



def generate_signal_data():
    data = io.loadmat('node_raw_data/2Dgrid.mat')
    A = data['A']
    x = data['F'].astype(np.float32)
    m = data['mask']

    A = coo_matrix(A).todense()

    D_vec = np.sum(A, axis=1).A1
    D_vec_invsqrt_corr = 1 / np.sqrt(D_vec)
    D_invsqrt_corr = np.diag(D_vec_invsqrt_corr)
    L = np.eye(10000) - D_invsqrt_corr @ A @ D_invsqrt_corr

    e, u = eigh(L)

    y_low  = u @ np.diag(np.array([math.exp(-10*(ee-0)**2) for ee in e])) @ u.T @ x
    y_high = u @ np.diag(np.array([1 - math.exp(-10*(ee-0)**2) for ee in e])) @ u.T @ x
    y_band = u @ np.diag(np.array([math.exp(-10*(ee-1)**2) for ee in e])) @ u.T @ x
    y_rej  = u @ np.diag(np.array([1 - math.exp(-10*(ee-1)**2) for ee in e])) @ u.T @ x
    y_comb = u @ np.diag(np.array([abs(np.sin(ee*math.pi)) for ee in e])) @ u.T @ x

    e = torch.FloatTensor(e)
    u = torch.FloatTensor(u)
    x = torch.FloatTensor(x)
    m = torch.LongTensor(m).squeeze()
    y_low = torch.FloatTensor(y_low)
    y_high = torch.FloatTensor(y_high)
    y_band = torch.FloatTensor(y_band)
    y_rej = torch.FloatTensor(y_rej)
    y_comb = torch.FloatTensor(y_comb)

    torch.save([e, u, x, y_low, m],  'data/signal_low.pt')
    torch.save([e, u, x, y_high, m], 'data/signal_high.pt')
    torch.save([e, u, x, y_band, m], 'data/signal_band.pt')
    torch.save([e, u, x, y_rej, m],  'data/signal_rej.pt')
    torch.save([e, u, x, y_comb, m], 'data/signal_comb.pt')

def parse_index_file(filename):
    """Parse index file."""
    index = []
    for line in open(filename):
        index.append(int(line.strip()))
    return index


def feature_normalize(x):
    x = np.array(x)
    rowsum = x.sum(axis=1, keepdims=True)
    rowsum = np.clip(rowsum, 1, 1e10)
    return x / rowsum

def eig_dgl_adj_sparse(g, sm=0, lm=0):
    A = g.adj(scipy_fmt='csr')
    deg = np.array(A.sum(axis=0)).flatten()
    D_ = diags(deg ** -0.5)

    A_ = D_.dot(A.dot(D_))
    L_ = eye(g.num_nodes()) - A_

    if sm > 0:
        e1, u1 = eigsh(L_, k=sm, which='SM', tol=1e-5)
        e1, u1 = map(torch.FloatTensor, (e1, u1))

    if lm > 0:
        e2, u2 = eigsh(L_, k=lm, which='LM', tol=1e-5)
        e2, u2 = map(torch.FloatTensor, (e2, u2))

    if sm > 0 and lm > 0:
        return torch.cat((e1, e2), dim=0), torch.cat((u1, u2), dim=1)
    elif sm > 0:
        return e1, u1
    elif lm > 0:
        return e2, u2
    else:
        pass


def load_fb100_dataset():
    mat = io.loadmat('node_raw_data/Penn94.mat')
    A = mat['A']
    metadata = mat['local_info']

    edge_index = A.nonzero()
    metadata = metadata.astype(int)
    label = metadata[:, 1] - 1  # gender label, -1 means unlabeled

    # make features into one-hot encodings
    feature_vals = np.hstack((np.expand_dims(metadata[:, 0], 1), metadata[:, 2:]))
    features = np.empty((A.shape[0], 0))
    for col in range(feature_vals.shape[1]):
        feat_col = feature_vals[:, col]
        feat_onehot = label_binarize(feat_col, classes=np.unique(feat_col))
        features = np.hstack((features, feat_onehot))

    node_feat = torch.tensor(features, dtype=torch.float)
    num_nodes = metadata.shape[0]
    label = torch.LongTensor(label)

    g = dgl.graph((edge_index[0], edge_index[1]), num_nodes=num_nodes)

    return g, node_feat, label


def normalize_graph(g):
    g = g + g.T
    g[g > 0.] = 1.0
    deg = g.sum(axis=1).reshape(-1)
    deg[deg == 0.] = 1.0 # avoid div 0
    deg = np.diag(deg ** -0.5)
    adj = np.dot(np.dot(deg, g), deg)
    L = np.eye(g.shape[0]) - adj
    return L

# 全部整合到eigen_decompositon中
def eigen_decomposition(adj):
    "The normalized (unit “length”) eigenvectors, "
    "such that the column v[:,i] is the eigenvector corresponding to the eigenvalue w[i]."
    adj = adj.toarray()
    adj = normalize_graph(adj)
    e, u = eigh(adj)
    e_low = e[:1000]
    e_high = e[-1000:]
    u_low = u[:, :1000]
    u_high = u[:, -1000:]
    e = np.concatenate((e_low, e_high), axis=0)
    u = np.concatenate((u_low, u_high), axis=1)
    return e, u

def eigen_decomposition_mini(g):
    g = normalize_graph(g)
    e, u = eigh(g)
    return e, u

def eigen_decomposition_dense(adj, add_self_loop=True, regularize=1e-6):
    num_nodes = adj.shape[0]
    adj = adj.toarray()
    if add_self_loop:
        adj = adj + np.eye(adj.shape[0])
    adj = adj + adj.T
    adj[adj > 0.] = 1.0 # binarize
    deg = np.sum(adj, axis=1).flatten()
    deg_safe = np.maximum(deg, regularize)
    D_inv_sqrt = np.diag(np.power(deg_safe, -0.5))
    adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt
    L = np.eye(num_nodes) - adj_norm
    # regularize
    e, u = eigh(L)
    e = np.clip(e, 0.0, None)
    k = 1000
    if num_nodes > 2 * k:
        e_sm = e[:k]
        u_sm = u[:, :k]
        e_lm = e[-k:]
        u_lm = u[:, -k:]
        e_out = np.concatenate((e_sm, e_lm), axis=0)
        u_out = np.concatenate((u_sm, u_lm), axis=1)
    else:
        e_out, u_out = e, u

    return e_out, u_out

def eigen_decomposition_sparse(adj, add_self_loop=True, regularize=1e-6):
    num_nodes = adj.shape[0]
    adj = adj.tocsr()
    
    adj = adj.maximum(adj.T) 
    adj.setdiag(0)  
    adj.eliminate_zeros()

    if add_self_loop:
        adj.setdiag(1)

    adj.data[:] = 1.0
    deg = np.array(adj.sum(axis=1)).flatten()
    deg_safe = np.maximum(deg, regularize)
    D_inv_sqrt = diags(np.power(deg_safe, -0.5))
    adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt
    L = eye(num_nodes) - adj_norm
    # regularize
    L = L + regularize * eye(num_nodes)
    e_sm, u_sm = eigsh(L, k=1000, which='SM', tol=1e-5)
    print("Computed small eigenvalues/vectors.")
    e_lm, u_lm = eigsh(L, k=1000, which='LM', tol=1e-5)
    print("Computed large eigenvalues/vectors.")
    e = np.concatenate((e_sm, e_lm), axis=0)
    u = np.concatenate((u_sm, u_lm), axis=1)
    e = np.clip(e, 0.0, None)
    return e, u

def load_data(dataset):
    """
    Loads input data from cora/citeseer
    """
    if dataset in ['cornell', 'texas', 'wisconsin', 'washington']:
        dgl_graph = dgl.load_graphs(f'./node_raw_data/{dataset}/{dataset.capitalize()}.pt')[0][0]
        edge_index = torch.stack(dgl_graph.edges())
        labels = dgl_graph.ndata['label']
    else:
        data = torch.load(f'./node_raw_data/{dataset}/processed_data.pt')
        edge_index = data.edge_index
        labels = data.y

    num_nodes = labels.size(0)

    # build sparse adj matrix
    adj = coo_matrix(
        (np.ones(edge_index.shape[1]),  
        (edge_index[0], edge_index[1])), 
        shape=(num_nodes, num_nodes)
    )
    
    return adj, labels

def generate_node_data(dataset):
    print(f'Generating data for {dataset}...')
    adj, y = load_data(dataset)
    print('adj:',adj.shape)
    print('y:',y.shape)
    if y.shape[0] < 50000:
        e, u = eigen_decomposition_dense(adj)
    else:
        e, u = eigen_decomposition_sparse(adj)

    e = torch.FloatTensor(e)
    u = torch.FloatTensor(u)
    y = torch.LongTensor(y)
    x = torch.load('node_raw_data/{}/llmicl_class_aware_x.pt'.format(dataset))
    print('x:',x.shape)
    print('e:',e.shape)
    print('u:',u.shape)
    
    torch.save([e, u, x, y],  'data/{}.pt'.format(dataset))

if __name__ == '__main__':
    seed_everything(42)
    # generate_node_data('cora')
    # generate_node_data('citeseer')
    # generate_node_data('bookhis')
    # generate_node_data('pubmed')
    # generate_node_data('wikics')
    # generate_node_data('cornell')
    # generate_node_data('texas')
    # generate_node_data('washington')
    # generate_node_data('wisconsin')
    # generate_node_data('bookchild')
    # generate_node_data('sportsfit')
    # add
    # generate_node_data('amazon_ratings')
    # generate_node_data('computers')
    # generate_node_data('dblp')
    # generate_node_data('tolokers')
    # generate_node_data('photo')
    # generate_node_data('arxiv')
    # generate_node_data('arxivyear')
    # generate_node_data('products')
    #generate_node_data('chameleon')
    #generate_node_data('squirrel')
    # generate_node_data('actor')
    # generate_node_data('penn')
    # generate_node_data('arxiv')

