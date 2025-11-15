from sklearn import metrics
from sklearn.cluster import KMeans
import random
from matrix import *
import copy
import matplotlib.pyplot as plt
import os


def cal_Q(G, label):  # 计算Q

    Gnodes = list(G.nodes())
    tmp = dict()
    for i in range(len(label)):
        if label[i] not in tmp.keys():
            com = []
            com.append(Gnodes[i])
            tmp[label[i]] = com
        else:
            tmp[label[i]].append(Gnodes[i])
    partition = list(tmp.values())
    m = len(G.edges(None, False))  # 如果为真，则返回3元组（u、v、ddict）中的边缘属性dict。如果为false，则返回2元组（u，v）
    # print(G.edges(None,False))
    # print("=======6666666")
    a = []
    e = []
    for community in partition:  # 把每一个联通子图拿出来
        t = 0.0
        for node in community:  # 找出联通子图的每一个顶点
            t += len([x for x in G.neighbors(node)])  # G.neighbors(node)找node节点的邻接节点
        a.append(t / (2 * m))
    #             self.zidian[t/(2*m)]=community
    for community in partition:
        t = 0.0
        for i in range(len(community)):
            for j in range(len(community)):
                if (G.has_edge(community[i], community[j])):
                    t += 1.0
        e.append(t / (2 * m))

    q = 0.0
    for ei, ai in zip(e, a):
        q += (ei - ai ** 2)
    return q


def get_real_label(filename):
    file_read = open(filename, "r")
    real_label1 = dict()
    real_label = []

    for line in file_read:
        line = line.split('\t')
        real_label1[int(line[0])] = int(line[len(line) - 1].split("\n")[0])

    test_data_1 = sorted(real_label1.items(), key=lambda x: x[0])
    for i in range(len(test_data_1)):
        real_label.append(test_data_1[i][1])
    real_label = np.array(real_label, dtype=int)

    return real_label


def get_real_label_LFR(filename):
    file_read = open(filename, "r")
    real_label1 = dict()
    real_label = []

    for line in file_read:
        line = line.split('\t')
        real_label1[int(line[0]) - 1] = int(line[len(line) - 1].split("\n")[0]) - 1

    test_data_1 = sorted(real_label1.items(), key=lambda x: x[0])
    for i in range(len(test_data_1)):
        real_label.append(test_data_1[i][1])
    real_label = np.array(real_label, dtype=int)

    return real_label


def workNoOverlapping(data, thres, G, IA, nodes, NI, W):
    import time
    begin = time.time()
    times = []
    nmis = []
    aris = []
    f1s = []
    qs = []
    for t in range(20):
        flag = 0
        for i in range(len(nodes)):
            node = nodes[i][0]
            totalIA = {}
            totalNumbers = {}  # key为邻居节点标签  value是邻居节点属于该标签的IA总值
            tempNeis = {}  # key为邻居节点标签  value是邻居节点属于该标签的最大分数
            for nei in G.neighbors(node):  # 初始化
                totalIA[G.nodes[nei]['label']] = 0
                totalNumbers[G.nodes[nei]['label']] = 0
                tempNeis[G.nodes[nei]['label']] = 0
            for nei in G.neighbors(node):
                totalIA[G.nodes[nei]['label']] = totalIA[G.nodes[nei]['label']] + IA[node][nei] * NI[nei]
                totalNumbers[G.nodes[nei]['label']] = totalNumbers[G.nodes[nei]['label']] + 1

            tempMax = 0
            beforeLabel = copy.copy(G.nodes[node]['label'])
            # 计算每个节点的分数，存储i节点邻居所属各个标签的最大分数，记录最大分数
            for nei in G.neighbors(node):
                # tempNei = thres * totalNumbers[G.nodes[nei]['label']] + (1 - thres) * totalIA[G.nodes[nei]['label']]
                # tempNei = thres * totalNumbers[G.nodes[nei]['label']] + (1 - thres) * IA[node][nei]*NI[nei]
                tempNei = thres * IA[node][nei] * NI[nei] + (1 - thres) * totalIA[G.nodes[nei]['label']]
                tempNeis[G.nodes[nei]['label']] = max(tempNei, tempNeis[G.nodes[nei]['label']])
                tempMax = max(tempMax, tempNei)

            nums = []  # 存储所属最大分数的标签
            for key, value in tempNeis.items():
                if value == tempMax:
                    nums.append(key)

            # 若标签不唯一，则随机选择标签
            if len(nums) == 0:
                continue
            if len(nums) == 1:
                G.nodes[node]['label'] = nums[0]
            else:
                G.nodes[node]['label'] = nums[random.randint(0, len(nums) - 1)]

            # 若标签存在变化，则继续迭代
            if beforeLabel != G.nodes[node]['label']:
                flag = 1

        # 计算指标
        label = []
        for node in G.nodes():
            label.append(G.nodes[node]['label'])

        end = time.time()
        times.append(end - begin)

        # real_label = get_real_label("./Data/" + data + "_labels.txt")

        print("开始计算Q:")
        result_q = cal_Q(G, label)
        print("Q:" + str(result_q))
        qs.append(result_q)

        print("迭代了" + str(t + 1) + "次")
        if flag == 0:
            print("迭代了" + str(t) + "次，迭代结束！")
            break
    ##数据存储
    return max(qs), times[qs.index(max(qs))]
    # resultPath = "./result/" + data + "_" + str(thres) + ".txt"
    # file = open(resultPath,'w')
    # file.write(str(max(nmis)) + "\t")
    # file.write(str(max(aris)) + "\t")
    # file.write(str(max(qs)))
    # file.write(str(times[nmis.index(max(nmis))]))
    #
    # file.close()


def work_mainNoOverlapping():
    datas = ["lesmis"]

    for i in range(len(datas)):
        G, matrix = get_adjMatrix("./Data/" + datas[i] +"_edges"+ ".txt")
        print("邻接矩阵构造完毕")

        motif_matrix = motif.build_motif_adjacency_matrix(matrix, "M3", "func", "mean")
        W = matrix + motif_matrix

        # influence acceptance
        IA = get_acceptance_matrix(W.todense())

        # node importance
        NI = get_importance_matrix(G)

        # update order nodes[0] = 节点 ，nodes[1] = 重要程度
        nodes = get_order_matrix(NI)

        # 开始更新标签
        thres = 0

        resultPath = "./result/" + datas[i] + ".txt"
        file = open(resultPath, 'w')

        qs = []
        times = []
        for alpha in range(1):
            thres = 0.1
            file.write(str(thres) + "\t")

            print("当前进度：" + datas[i] + "\t" + str(thres) + "\n")

            G1 = copy.copy(G)

            q, time = workNoOverlapping(datas[i], thres, G1, IA, nodes, NI, np.array(W.todense()))
            qs.append(format(q, '.4f'))
            times.append(time)

        file.write("\n")
        file.write("\n")
        for rol in range(len(qs)):
            file.write(str(qs[rol]) + "\t")
        file.write("\n")
        for rol in range(len(times)):
            file.write(str(times[rol]) + "\t")
        file.write("\n")

if __name__ == '__main__':
    work_mainNoOverlapping()
