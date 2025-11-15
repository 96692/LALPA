import networkx as nx
import numpy as np
from math import log
import motifcluster.motifadjacency as motif
# from opt_einsum.backends import torch

# from position_encoding import DeepWalk
import time
import copy

from position_encoding import DeepWalk

maxd = 64


def get_features_dw(adj, dw_walk_length, dw_num_walks, workers=1, dw_window_size=5, dw_iter=1, dw_emb_size=1):
    G = nx.Graph(adj)

    model_emb = DeepWalk(G, walk_length=dw_walk_length, num_walks=dw_num_walks, workers=1)
    model_emb.train(window_size=dw_window_size, iter=dw_iter, embed_size=dw_emb_size)

    emb = model_emb.get_embeddings()  # get embedding vectors
    embeddings = []
    for i in range(len(emb)):
        G.add_node(i, embed=emb[i])
        # embeddings.append(emb[i])
    # embeddings = np.array(embeddings)
    # embeddings = torch.tensor(embeddings, dtype=torch.float32).to(device)
    return G


def get_G(filename, flag=0):
    G_node = set()
    G_edge1 = []
    G_edge2 = []
    with open(filename) as f:
        G = nx.Graph()
        # for node in range(1490):
        # G.add_node(node, label=node)
        for line in f:
            # u, v = map(int, line.split(','))
            line = line.split('\t')
            u = int(line[0])
            v = int(line[1])
            u = u - 1  # 从1开始要-1
            v = v - 1
            G_node.add(u)
            G_edge1.append(u)
            G_node.add(v)
            G_edge2.append(v)
    f.close()
    G_node = list(G_node)
    G_node = sorted(G_node)
    G_node = np.array(G_node)
    for n in range(len(G_node)):
        if flag == 0:
            G.add_node(n, label=n)
        else:
            G.add_node(n)
    for e in range(len(G_edge1)):
        index1 = np.where(G_node == G_edge1[e])[0][0]
        index2 = np.where(G_node == G_edge2[e])[0][0]
        G.add_edge(index1, index2)
    # for n in range(len(G_node)):
    #     # G.add_node(G_node[n], embed=(np.random.random(maxd)-0.5)*2)
    #     G.add_node(G_node[n], embed=(np.random.random(maxd)-0.5)*2)
    #
    # for e in range(len(G_edge1)):
    #     G.add_edge(G_edge1[e], G_edge2[e])
    return G


def get_G_LFR(filename):
    G_node = set()
    G_edge1 = []
    G_edge2 = []
    with open(filename) as f:
        G = nx.Graph()
        for line in f:
            # u, v = map(int, line.split(','))
            line = line.split('\t')
            u = int(line[0]) - 1
            v = int(line[1]) - 1
            u = u  # 从1开始要-1
            v = v
            G_node.add(u)
            G_edge1.append(u)
            G_node.add(v)
            G_edge2.append(v)
    f.close()
    G_node = list(G_node)
    G_node = sorted(G_node)
    G_node = np.array(G_node)
    for n in range(len(G_node)):
        G.add_node(n, label=n)

    for e in range(len(G_edge1)):
        index1 = np.where(G_node == G_edge1[e])[0][0]
        index2 = np.where(G_node == G_edge2[e])[0][0]
        G.add_edge(index1, index2)

    return G


def get_adjMatrix_LFR(filename):
    G = get_G_LFR(filename)
    print("构建图网络完毕")
    matrix = nx.adjacency_matrix(G)

    print("构建邻接矩阵完毕")
    return G, matrix


def get_adjMatrix(filename):
    G = get_G(filename, 0)
    print("构建图网络完毕")
    matrix = nx.adjacency_matrix(G)
    # G = get_features_dw(matrix, 50, 5, 1, 5, 1, maxd)

    print("构建邻接矩阵完毕")
    return G, matrix


def detect_motif33(matrix):
    # 检测全连接的motif，特点是邻接矩阵全为1，只需要判断上三角
    motif_matrix = np.zeros_like(matrix)
    for i in range(len(matrix) - 2):
        x = np.where(matrix[i] == 1)[0]
        indexs = np.where(x > i)[0]
        for index in range(len(indexs)):
            j = x[indexs[index]]
            for index_z in range(index + 1, len(indexs)):
                z = x[indexs[index_z]]
                if matrix[j][z] == 1:
                    motif_matrix[i][j] += 1
                    motif_matrix[i][z] += 1
                    motif_matrix[j][z] += 1
                    motif_matrix[j][i] += 1
                    motif_matrix[z][i] += 1
                    motif_matrix[z][j] += 1
    return motif_matrix


def detect_motif32(matrix):
    # 检测3,2的motif，x,y x,z y,z仅存在一个0
    motif_matrix = np.zeros_like(matrix)
    for i in range(len(matrix) - 2):
        for x in range(i + 1, len(matrix[i])):
            if matrix[i][x] == 0:
                # 若x为0了，则y,z都必须为1
                ys = np.where(matrix[i] == 1)[0]
                indexs = np.where(ys > x)[0]
                for index_y in range(len(indexs)):
                    y = ys[indexs[index_y]]
                    if matrix[x][y] == 1:
                        motif_matrix[x][y] += 1
                        motif_matrix[y][x] += 1
                        motif_matrix[i][y] += 1
                        motif_matrix[y][i] += 1
                        motif_matrix[i][x] += 1
                        motif_matrix[x][i] += 1
            else:  # x为1，则y,z存在一个为0
                ys = np.where(matrix[i] == 1)[0]
                indexs = np.where(ys > x)[0]
                for index_y in range(len(indexs)):  # y也为1
                    y = ys[indexs[index_y]]
                    if matrix[x][y] == 0:
                        motif_matrix[i][x] += 1
                        motif_matrix[x][i] += 1
                        motif_matrix[i][y] += 1
                        motif_matrix[y][i] += 1
                        motif_matrix[y][x] += 1
                        motif_matrix[x][y] += 1
                ys = np.where(matrix[i] == 0)[0]  # y为0，则z必须为1
                indexs = np.where(ys > x)[0]
                for index_y in range(len(indexs)):
                    y = ys[indexs[index_y]]
                    if matrix[x][y] == 1:
                        motif_matrix[x][y] += 1
                        motif_matrix[y][x] += 1
                        motif_matrix[i][x] += 1
                        motif_matrix[x][i] += 1
                        motif_matrix[i][y] += 1
                        motif_matrix[y][i] += 1
    return motif_matrix


def get_newMatrix(filename):  # t:超参数，用于调和低阶与高阶矩阵的融合
    print("计算motif矩阵开始！")
    time_begin = time.time()
    G, matrix = get_adjMatrix(filename)
    print("邻接矩阵构造完毕")
    motif_matrix = motif.build_motif_adjacency_matrix(matrix, "M3", "func", "mean")
    # motif_matrix = detect_motif33(matrix)
    # motif_matrix = detect_motif32(matrix)
    m = matrix + motif_matrix
    return m, G, time.time() - time_begin


def normalizaion_arctan(array):
    """反正切归一化，反正切函数的值域就是[-pi/2,pi/2]
       公式：反正切值 * (2 / pi)
       :return 值域[-1,1]，原始大于0的数被映射到[0,1]，小于0的数被映射到[-1,0]
       """
    return np.arctan(array) * (2 / np.pi)


def get_acceptance(newMatrix, u, v):
    # 计算pu<-v 考虑新网络的边权重
    kv = np.sum(newMatrix[v])
    ku = np.sum(newMatrix[u])
    if (log(1 + ku) + log(1 + kv) == 0):
        return 1
    return log(1 + kv) / (log(1 + ku) + log(1 + kv))


def normalizaion_Matrix(matrix):
    newMatrix = np.zeros_like(matrix, dtype=float)
    for i in range(len(matrix)):
        newMatrix[i] = matrix[i] / sum(matrix[i])
    return newMatrix


def get_acceptance_matrix(newMatrix):
    print("计算接受度矩阵开始！")
    matrixtmp = np.array(newMatrix)
    matrix = np.zeros_like(matrixtmp, dtype=float)

    for i in range(len(matrixtmp)):
        for j in range(len(matrixtmp[i])):
            # test = get_acceptance(newMatrix,i,j)
            if matrixtmp[i][j] != 0:
                matrix[i][j] = get_acceptance(newMatrix, i, j)
    print("计算接受度矩阵结束！")
    return matrix


def normalize_vector(vector_map):
    vector = list(vector_map.values())
    min_value = np.min(vector)
    max_value = np.max(vector)

    for i in vector_map.keys():
        vector_map[i] = 0.5 + 0.5 * (vector_map[i] - min_value) / (max_value - min_value)
    return vector_map


def get_importance_matrix(G):
    vector = {}

    for i in G.nodes():
        NI_i = 0
        for j in G.neighbors(i):
            nei_i = set(G.neighbors(i))
            nei_j = set(G.neighbors(j))
            if len(nei_i) < len(nei_j):
                temp = nei_i
                nei_i = nei_j
                nei_j = temp
            inter_ij = len(nei_i.intersection(nei_j))
            union_ij = len(nei_i.union(nei_j))
            minus_ij = len(nei_j - nei_i)

            NI_i += ((inter_ij) / (inter_ij + union_ij)) * ((inter_ij) / (1 + minus_ij))
        vector[i] = NI_i

    vector = normalize_vector(vector)
    return vector


def get_order_matrix(vector):
    return sorted(vector.items(), key=lambda x: x[1], reverse=False)
