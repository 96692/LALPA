from sklearn import metrics
from sklearn.cluster import KMeans
import random
from matrix_large import *
import copy
import matplotlib.pyplot as plt
import os
import gc  # Import garbage collection module for memory optimization
from concurrent.futures import ProcessPoolExecutor  # Support parallel computation
import scipy.sparse as sp  # Support sparse matrix operations
import networkx as nx
import numpy as np


def cal_Q(G, label):  # Calculate Q using optimized algorithm
    """Most efficient modularity Q value calculation, suitable for large-scale graphs, minimizing computational complexity"""
    # Get node list
    node_list = list(G.nodes())
    n = len(node_list)
    
    # Ensure label length matches node count
    if len(label) < n:
        # If labels are insufficient, get remaining node labels from the graph
        full_label = label.copy()
        for node in node_list[len(label):]:
            full_label.append(G.nodes[node]['label'])
        label = full_label
    
    # Get total number of edges
    m = G.number_of_edges()
    if m == 0:
        return 0.0
    
    # Create direct node-to-community mapping to avoid index lookup
    node_to_comm = {}
    for i, node in enumerate(node_list):
        node_to_comm[node] = label[i]
    
    # Calculate degree sum for each community
    community_degrees = {}
    for node in node_list:
        comm = node_to_comm[node]
        if comm not in community_degrees:
            community_degrees[comm] = 0
        community_degrees[comm] += G.degree(node)
    
    # Calculate a_i squared terms (optimization: one-time traversal)
    q = 0.0
    two_m = 2 * m
    for comm_degree in community_degrees.values():
        a_i = comm_degree / two_m
        q -= a_i * a_i  # Using multiplication instead of square, may be faster
    
    # Efficiently calculate e_ij (intra-community edges)
    # Only traverse all edges once, which is O(E) complexity instead of previous O(N²)
    intra_edges = 0
    # G.edges.data() can directly get edge data, but here we only need u and v
    for u, v in G.edges():
        # Quick check if two nodes are in the same community
        if node_to_comm.get(u) == node_to_comm.get(v):
            intra_edges += 1
    
    # Add e_ij part
    q += intra_edges / m
    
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
    """Optimized community detection algorithm, processing all nodes, calculating Q value in each iteration"""
    import time
    begin = time.time()
    times = []
    q_values = []
    
    print("Starting workNoOverlapping function execution")
    print(f"Input parameter check - Graph nodes: {G.number_of_nodes()}, IA type: {type(IA)}")
    
    # Initialize node labels, exactly as in matrix.py
    try:
        for node in G.nodes():
            G.nodes[node]['label'] = node  # Use node ID as label, consistent with matrix.py
        print(f"Initialized labels for all {G.number_of_nodes()} nodes")
    except Exception as e:
        print(f"Error initializing labels: {e}")
    
    # Precompute IA and NI products
    IA_NI_product = {}
    print("Starting precomputation of IA and NI products (processing all nodes)")
    
    try:
        valid_nodes = list(G.nodes())
        total_nodes = len(valid_nodes)
        print(f"Number of valid nodes: {total_nodes}")
        
        for idx, node in enumerate(valid_nodes):
            if idx % 1000000 == 0:
                print(f"Precomputation progress: {idx}/{total_nodes} ({idx/total_nodes*100:.1f}%)")
                
            if node in NI:
                try:
                    IA_NI_product[node] = {}
                    for nei in G.neighbors(node):
                        if nei in NI:
                            IA_NI_product[node][nei] = 0.5 * NI[nei]
                except Exception:
                    continue
    except Exception as e:
        print(f"Error precomputing IA and NI products: {e}")
    
    print(f"Precomputation completed, processed {len(IA_NI_product)} nodes")
    
    # Iterate up to 20 times
    print("Starting node processing iterations (processing all nodes)")
    for t in range(20):
        print(f"Iteration: {t+1}/20")
        flag = 0
        
        try:
            # Create label dictionary
            node_labels = {}
            for node in G.nodes():
                if 'label' in G.nodes[node]:
                    node_labels[node] = G.nodes[node]['label']
                else:
                    node_labels[node] = 0
        except Exception as e:
            print(f"Error creating label dictionary: {e}")
            continue
        
        # Process all nodes
        total_nodes_to_process = len(nodes)
        for i, (node, importance) in enumerate(nodes):
            if i % 1000000 == 0:
                print(f"Processing progress: {i}/{total_nodes_to_process} ({i/total_nodes_to_process*100:.1f}%)")
                
            if node not in G or node not in node_labels:
                continue
                
            label_info = {}
            try:
                for nei in G.neighbors(node):
                    if nei not in node_labels:
                        continue
                        
                    nei_label = node_labels[nei]
                    if nei_label not in label_info:
                        label_info[nei_label] = {'total_ia': 0.0, 'count': 0, 'max_score': 0.0}
                    
                    ia_ni = IA_NI_product.get(node, {}).get(nei, 0.5)
                    label_info[nei_label]['total_ia'] += ia_ni
                    label_info[nei_label]['count'] += 1
                    
                    score = thres * ia_ni + (1 - thres) * label_info[nei_label]['total_ia']
                    if score > label_info[nei_label]['max_score']:
                        label_info[nei_label]['max_score'] = score
            except Exception:
                continue
            
            # Find best label
            tempMax = -1
            best_labels = []
            for label, info in label_info.items():
                if info['max_score'] > tempMax:
                    tempMax = info['max_score']
                    best_labels = [label]
                elif info['max_score'] == tempMax:
                    best_labels.append(label)
            
            # Update label
            if best_labels:
                try:
                    before_label = node_labels[node]
                    if len(best_labels) == 1:
                        new_label = best_labels[0]
                    else:
                        new_label = random.choice(best_labels)
                    
                    if before_label != new_label:
                        node_labels[node] = new_label
                        G.nodes[node]['label'] = new_label
                        flag = 1
                except Exception:
                    continue
        
        # Calculate Q value for current iteration
        try:
            current_labels = [G.nodes[node]['label'] for node in G.nodes()]
            current_q = cal_Q(G, current_labels)
            q_values.append(current_q)
            print(f"Iteration {t+1}, current Q value: {current_q:.6f}")
        except Exception as e:
            print(f"Error calculating Q value in iteration {t+1}: {e}")
            q_values.append(0.0)
        
        # Record time
        end = time.time()
        times.append(end - begin)
        
        print(f"Iterated {t + 1} times")
        
        # Check for early termination
        if flag == 0:
            print(f"Iterated {t+1} times, no label changes, iteration ended!")
            break
    
    # Get final Q value (return the maximum Q value during iterations)
    print("Getting final Q value:")
    if q_values:
        max_q = max(q_values)
        max_q_index = q_values.index(max_q)
        print(f"Maximum Q value: {max_q:.6f} (achieved at iteration {max_q_index + 1})")
        return max_q, times[-1]  # Still return total time
    else:
        # If no Q values were calculated, try to calculate once
        try:
            final_node_labels = {}
            for node in G.nodes():
                if 'label' in G.nodes[node]:
                    final_node_labels[node] = G.nodes[node]['label']
                else:
                    final_node_labels[node] = 0
            
            final_label = [final_node_labels[node] for node in G.nodes() if node in final_node_labels]
            final_q = cal_Q(G, final_label)
            print(f"Final Q value: {final_q:.6f}")
            return final_q, times[-1] if times else 0.0
        except Exception as e:
            print(f"Error calculating final Q value: {e}")
            return 0.0, times[-1] if times else 0.0
    # resultPath = "./result/" + data + "_" + str(thres) + ".txt"
    # file = open(resultPath,'w')
    # file.write(str(max(nmis)) + "\t")
    # file.write(str(max(aris)) + "\t")
    # file.write(str(max(qs)))
    # file.write(str(times[nmis.index(max(nmis))]))
    #
    # file.close()


def work_mainNoOverlapping(datas=None, thres=None, name="results"):
    """Optimized main function for processing multiple datasets and performing community detection, improving large-scale data processing efficiency"""
    import numpy as np
    import time
    import os
    from sklearn.metrics import normalized_mutual_info_score
    import pandas as pd
    import gc
    
    # Default parameter handling
    if datas is None:
        datas = ["amazon.graph"]
    if thres is None:
        thres = 0.1
    
    # Initialize array to store results
    results = []
    
    # Ensure results directory exists
    os.makedirs('./result', exist_ok=True)
    
    for i in range(len(datas)):
        print(f"Processing dataset: {datas[i]}")
        start_time = time.time()
        
        try:
            # Get adjacency matrix and graph
            print("Getting adjacency matrix...")
            G, matrix = get_adjMatrix("./Data/" + datas[i] + ".txt")
            print(f"Adjacency matrix retrieved successfully, number of nodes: {G.number_of_nodes()}, number of edges: {G.number_of_edges()}")
            
            # Generate Motif matrix
            print("Generating Motif matrix...")
            motif_matrix = motif.build_motif_adjacency_matrix(matrix, "M3", "func", "mean")
            W = matrix + motif_matrix
            print("Motif matrix generated successfully")
            
            # Calculate acceptance matrix
            print("Calculating acceptance matrix...")
            IA = get_acceptance_matrix(W)
            print("Acceptance matrix calculated successfully")
            
            # Calculate node importance - Enable GPU acceleration
            print("Calculating node importance...")
            NI = get_importance_matrix(G, use_gpu_acceleration=True)
            print("Node importance calculation successful")
            
            # Sort nodes by importance
            nodes = get_order_matrix(NI)
            
            # Call optimized workNoOverlapping for community detection
            print(f"Performing community detection (threshold={thres})...")
            G1 = copy.copy(G)
            
            # Preprocessing: ensure all nodes have labels, exactly as in matrix.py
            for node in G1.nodes():
                G1.nodes[node]['label'] = node  # Use node ID as label, consistent with matrix.py
            
            # Preprocessing: filter nodes that may cause index issues
            max_node_id = max(G1.nodes()) if G1.nodes() else 0
            print(f"Maximum node ID in graph: {max_node_id}")
            
            # Ensure all nodes in nodes list are in the graph
            filtered_nodes = []
            for node, importance in nodes:
                if node in G1:
                    filtered_nodes.append((node, importance))
            
            print(f"Number of nodes after filtering: {len(filtered_nodes)}")
            
            try:
                q_value, detect_time = workNoOverlapping(datas[i], thres, G1, IA, filtered_nodes, NI, W)
                print(f"Q: {q_value:.6f}")
            except Exception as e:
                print(f"Error during community detection: {e}")
                q_value, detect_time = 0.0, 0.0
            
            total_time = time.time() - start_time
            print(f"Processing completed, total time: {total_time:.2f} seconds")
            
            # Store results
            results.append({
                'data': datas[i],
                'Q': q_value,
                'detect_time': detect_time,
                'total_time': total_time
            })
            
            # Clean up memory promptly
            print("Releasing memory...")
            del G
            del G1
            del matrix
            del motif_matrix
            del W
            del IA
            del NI
            del nodes
            gc.collect()
            
        except Exception as e:
            print(f"Error processing dataset {datas[i]}: {e}")
            # Record even if there's an error to avoid interrupting the entire process
            results.append({
                'data': datas[i],
                'Q': None,
                'detect_time': None,
                'total_time': None
            })
            gc.collect()
    
    # Save results to file
    print("Saving results to file...")
    df = pd.DataFrame(results)
    df.to_csv(f'./result/{name}.csv', index=False)
    
    # Also maintain the original txt format output
    for result in results:
        if result['Q'] is not None:
            resultPath = "./result/" + result['data'] + ".txt"
            with open(resultPath, 'w') as file:
                file.write(str(thres) + "\t\n\n")
                file.write(format(result['Q'], '.4f') + "\t\n")
                file.write(str(result['detect_time']) + "\t\n")
    
    # Calculate average results (filtering out None values)
    valid_qs = [r['Q'] for r in results if r['Q'] is not None]
    valid_times = [r['detect_time'] for r in results if r['detect_time'] is not None]
    
    avg_q = np.mean(valid_qs) if valid_qs else 0
    avg_time = np.mean(valid_times) if valid_times else 0
    
    print(f"\nAverage results:")
    print(f"Average Q value: {avg_q:.6f}")
    print(f"Average detection time: {avg_time:.2f} seconds")
    
    return avg_q, avg_time

if __name__ == '__main__':
    work_mainNoOverlapping()
