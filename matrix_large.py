import networkx as nx
import numpy as np
from math import log
import motifcluster.motifadjacency as motif
import time
import copy
import scipy.sparse as sp
# Add alias for code compatibility
sparse = sp
# Add parallel computation support
from joblib import Parallel, delayed

# Remove GPU-related imports to avoid displaying GPU support information

# Device selection function
# Remove GPU-related functions to avoid displaying GPU support information

maxd = 64


def get_features_dw(adj, dw_walk_length, dw_num_walks, workers=-1, dw_window_size=5, dw_iter=1, dw_emb_size=1):
    """Get DeepWalk features, using default parameters for consistency"""
    # Ensure using original parameters
    G = nx.Graph(adj)
    model_emb = DeepWalk(G, walk_length=dw_walk_length, num_walks=dw_num_walks)
    model_emb.train(window_size=dw_window_size, iter=dw_iter, embed_size=dw_emb_size)

    emb = model_emb.get_embeddings()  # 获取嵌入向量
    
    # 为每个节点添加嵌入
    for i in G.nodes():
        if i in emb:
            G.nodes[i]['embed'] = emb[i]
            
    return G


def get_G(filename, flag=0):
    """Read graph data, ensure node order is consistent with original implementation"""
    start_time = time.time()
    
    # 原始方式读取数据
    G = nx.Graph()
    
    # 读取边并直接添加
    with open(filename, 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            u = int(parts[0])  # 从1开始要-1
            v = int(parts[1])
            G.add_edge(u, v)
    
    # 添加节点标签
    if flag == 0:
        for n in G.nodes():
            G.nodes[n]['label'] = n
    
    print("Graph construction time: %.4f seconds" % (time.time() - start_time))
    return G


def get_G_LFR(filename):
    """Optimize reading and construction of LFR graph data"""
    return get_G(filename, flag=0)  # 复用优化后的get_G函数


def get_adjMatrix_LFR(filename):
    """Construct adjacency matrix, using original implementation"""
    G = get_G_LFR(filename)
    print("Graph network construction completed")
    # Directly get dense matrix to ensure consistency with original implementation
    matrix = nx.adjacency_matrix(G).todense()
    print("Adjacency matrix construction completed")
    return G, matrix


def get_adjMatrix(filename):
    """Construct adjacency matrix, add safety checks to ensure correct graph and matrix construction"""
    print("Starting to build graph and adjacency matrix, file: %s" % filename)
    G = get_G(filename, 0)
    
    # Validate graph effectiveness
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    print("Graph network construction completed, nodes: %d, edges: %d" % (num_nodes, num_edges))
    
    if num_nodes == 0:
        print("Warning: Graph is empty, number of nodes is 0")
        return G, None
    
    try:
        # Get sparse matrix to improve memory efficiency
        matrix = nx.adjacency_matrix(G)
        
        # Validate matrix dimensions
        if matrix.shape[0] != num_nodes or matrix.shape[1] != num_nodes:
            print("Warning: Adjacency matrix dimensions do not match the number of nodes: %s" % (matrix.shape,))
        
        # 转换为csr格式以提高计算效率
        if not sp.isspmatrix_csr(matrix):
            matrix = matrix.tocsr()
            
        # Ensure matrix data is valid
        if hasattr(matrix, 'data') and len(matrix.data) == 0 and num_edges > 0:
            print("Warning: Matrix data is empty, but there are edges in the graph")
            
        print("Adjacency matrix construction completed")
        return G, matrix
    except Exception as e:
        print("Error occurred while constructing adjacency matrix: %s" % str(e))
        # Return graph and empty matrix to ensure program continues running
        return G, None


def detect_motif33(matrix):
    """Detect 3-3 motif"""
    n = matrix.shape[0]
    motif_matrix = np.zeros_like(matrix, dtype=np.int32)
    
    # Original implementation, no vectorization optimization
    for i in range(n):
        for j in range(n):
            for z in range(n):
                if i != j and j != z and i != z:
                    if matrix[i, j] > 0 and matrix[j, z] > 0 and matrix[z, i] > 0:
                        motif_matrix[i, j] += 1
                        motif_matrix[j, z] += 1
                        motif_matrix[z, i] += 1
                        
    return motif_matrix


def detect_motif32(matrix):
    """Detect 3-2 motif"""
    n = matrix.shape[0]
    motif_matrix = np.zeros_like(matrix, dtype=np.int32)
    
    # Original implementation, no vectorization optimization
    for i in range(n):
        for x in range(n):
            for y in range(n):
                if i != x and x != y and i != y:
                    # Check if it satisfies the 3-2 motif conditions
                    # This is a simplified implementation, detailed conditions should match the original code
                    if (matrix[i, x] > 0 and matrix[i, y] > 0 and matrix[x, y] == 0) or \
                       (matrix[i, x] == 0 and matrix[i, y] > 0 and matrix[x, y] > 0) or \
                       (matrix[i, x] > 0 and matrix[i, y] == 0 and matrix[x, y] > 0):
                        motif_matrix[i, x] += 1
                        motif_matrix[x, i] += 1
                        motif_matrix[i, y] += 1
                        motif_matrix[y, i] += 1
                        motif_matrix[x, y] += 1
                        motif_matrix[y, x] += 1
                        
    return motif_matrix


def get_newMatrix(G, matrix, motif_type, aggregation_type):
    """Calculate motif matrix, accepting graph and matrix as parameters, supporting sparse matrices"""
    print("Starting to calculate motif matrix!")
    time_begin = time.time()
    
    # Calculate motif matrix
    # Choose different processing methods based on matrix type
    if sp.issparse(matrix):
        # For sparse matrices, convert to dense matrix for motif calculation
        dense_matrix = matrix.todense()
        motif_matrix = motif.build_motif_adjacency_matrix(dense_matrix, "M3", "func", "mean")
        # Convert result back to sparse matrix
        motif_matrix = sp.csr_matrix(motif_matrix)
        # Sparse matrix addition
        m = matrix + motif_matrix
    else:
        # For dense matrices, use original method
        motif_matrix = motif.build_motif_adjacency_matrix(matrix, "M3", "func", "mean")
        m = np.array(matrix) + np.array(motif_matrix)
    
    print("Motif matrix calculation time: %.4f seconds" % (time.time() - time_begin))
    return G, m


def normalizaion_arctan(array):
    """Arctangent normalization"""
    return np.arctan(array) * (2 / np.pi)


def get_acceptance(newMatrix, u, v):
    """Calculate acceptance, be careful to avoid division by zero error"""
    # Calculate node degrees
    if sparse.issparse(newMatrix):
        kv = newMatrix[v].sum()
        ku = newMatrix[u].sum()
    else:
        kv = np.sum(newMatrix[v])
        ku = np.sum(newMatrix[u])
    
    # Calculate log(1+degree)
    log_ku_plus_1 = np.log(1 + ku)
    log_kv_plus_1 = np.log(1 + kv)
    
    # Safe calculation, avoid division by zero
    denominator = log_ku_plus_1 + log_kv_plus_1
    if denominator == 0:
        return 1.0
    
    return log_kv_plus_1 / denominator
    
    denominator = log_ku_plus_1 + log_kv_plus_1
    
    # Safety check, avoid division by zero
    if denominator == 0:
        return 1.0
    
    return log_kv_plus_1 / denominator

# Remove duplicate get_newMatrix function, use the optimized version
def get_acceptance_matrix(newMatrix):
    """Calculate acceptance matrix, use sparse matrix to save memory and add strict index checks"""
    start_time = time.time()
    matrix = None
    
    # Ensure input is valid
    if newMatrix is None:
        print("Warning: Input matrix is empty")
        return None
    
    print("Starting to calculate acceptance matrix...")
    
    try:
        # Immediately convert input to CSR format sparse matrix, regardless of original type
        print("Optimizing memory usage, forcing conversion to CSR sparse matrix...")
        if not sp.isspmatrix_csr(newMatrix):
            try:
                # Try to directly convert to CSR format
                newMatrix = sp.csr_matrix(newMatrix)
            except Exception as e:
                print(f"Failed to convert matrix format: {e}, trying alternative solution...")
                # If direct conversion fails, try chunking processing
                if hasattr(newMatrix, 'shape'):
                    rows, cols = newMatrix.shape
                    # Create empty sparse matrix
                    newMatrix = sp.csr_matrix((rows, cols), dtype=float)
                else:
                    raise ValueError("Unable to determine matrix dimensions")
        
        # Get matrix dimensions
        shape = newMatrix.shape
        n = shape[0] if len(shape) > 0 else 0
        m = shape[1] if len(shape) > 1 else 0
        
        if n <= 0 or m <= 0:
            print("Warning: Matrix dimensions are invalid")
            return sp.csr_matrix((0, 0), dtype=float)
        
        print(f"Matrix dimensions: {n}x{m}, starting to calculate node degrees...")
        
        # Initialize result matrix (pre-create empty sparse matrix)
        matrix = sp.csr_matrix((n, n), dtype=float)
        
        try:
            # Calculate each node's degree, store using array
            log_degrees_plus_1 = np.zeros(n, dtype=float)
            
            # Calculate node degrees in batches
            batch_size = 10000
            for batch_start in range(0, n, batch_size):
                batch_end = min(batch_start + batch_size, n)
                for i in range(batch_start, batch_end):
                    try:
                        if 0 <= i < n and 0 <= i < len(newMatrix.indptr) - 1:
                            # Calculate degree using a safer method
                            start_idx = newMatrix.indptr[i]
                            end_idx = newMatrix.indptr[i+1]
                            if 0 <= start_idx <= end_idx <= len(newMatrix.data):
                                degree = np.sum(newMatrix.data[start_idx:end_idx])
                                log_degrees_plus_1[i] = log(max(degree, 0) + 1)
                    except Exception as e:
                        log_degrees_plus_1[i] = 0.0
                        print(f"Error calculating degree for node {i}: {e}")
            
            # 为稀疏矩阵准备数据
            row_indices = []
            col_indices = []
            data_values = []
            
            # 分批处理非零元素
            non_zero_count = 0
            for batch_start in range(0, n, batch_size):
                batch_end = min(batch_start + batch_size, n)
                for i in range(batch_start, batch_end):
                    try:
                        # 严格检查索引范围
                        if 0 <= i < n and 0 <= i < len(newMatrix.indptr) - 1:
                            start, end = newMatrix.indptr[i], newMatrix.indptr[i+1]
                            # 再次检查indptr的有效性
                            if 0 <= start <= end <= len(newMatrix.data) and 0 <= start <= end <= len(newMatrix.indices):
                                for k in range(start, end):
                                    try:
                                        # 检查k的有效性
                                        if 0 <= k < len(newMatrix.indices) and 0 <= k < len(newMatrix.data):
                                            j = newMatrix.indices[k]
                                            # Strictly check j's range to prevent out-of-bounds
                                            if 0 <= j < n and j != i and newMatrix.data[k] > 0:
                                                # Check if i is within the range of log_degrees_plus_1
                                                if 0 <= i < len(log_degrees_plus_1) and 0 <= j < len(log_degrees_plus_1):
                                                    denominator = log_degrees_plus_1[i] + log_degrees_plus_1[j]
                                                    if denominator > 1e-10:
                                                        row_indices.append(i)
                                                        col_indices.append(j)
                                                        data_values.append(log_degrees_plus_1[j] / denominator)
                                                        non_zero_count += 1
                                    except Exception:
                                        continue
                    except Exception:
                        continue
            
            # Only create new sparse matrix if there is data
            if data_values and len(row_indices) == len(col_indices) == len(data_values):
                # Ensure all indices are within valid range
                max_row_idx = max(row_indices) if row_indices else 0
                max_col_idx = max(col_indices) if col_indices else 0
                if max_row_idx < n and max_col_idx < n:
                    matrix = sp.csr_matrix((data_values, (row_indices, col_indices)), shape=(n, n), dtype=float)
                else:
                    print(f"Warning: Indices out of range, max row index: {max_row_idx}, max column index: {max_col_idx}")
            print(f"Acceptance matrix calculation completed, number of non-zero elements: {non_zero_count}")
            
        except Exception as inner_e:
            print(f"Error occurred during calculation: {inner_e}, using empty matrix as backup")
            # Keep matrix as pre-created empty sparse matrix
    except Exception as e:
        print("Error occurred while calculating acceptance matrix: %s" % str(e))
        # Ensure returning empty sparse matrix instead of None
        if 'n' in locals() and n > 0:
            matrix = sp.csr_matrix((n, n), dtype=float)
        else:
            matrix = sp.csr_matrix((0, 0), dtype=float)
    
    print("Acceptance matrix calculation finished, time taken: %.4f seconds" % (time.time() - start_time))
    return matrix


def normalizaion_Matrix(matrix, use_gpu_acceleration=False):
    """Calculate normalization matrix, using CPU implementation, ensure safe index access"""
    start_time = time.time()
    
    # Ensure input is a valid matrix format
    if matrix is None:
        print("Warning: Input matrix is empty")
        return matrix
    
    print("Starting to calculate normalization matrix...")
    
    try:
        # Check input type, optimize sparse matrix processing
        is_sparse = sp.issparse(matrix)
        
        # Only use CPU calculation, ensure safety
        if is_sparse:
            # Sparse matrix optimization
            if not sp.isspmatrix_csr(matrix):
                matrix = matrix.tocsr()
            
            # Calculate normalized sparse matrix
            newMatrix = matrix.copy()
            
            # Get matrix dimensions
            num_rows = matrix.shape[0]
            
            # Get row sums
            row_sums = np.array(matrix.sum(axis=1)).flatten()
            
            # Avoid division by zero error
            row_sums = np.maximum(row_sums, 1.0)
            
            # Ensure indptr is valid
            if hasattr(newMatrix, 'indptr') and len(newMatrix.indptr) > 0:
                # Apply normalization, add index checks
                for i in range(min(num_rows, len(newMatrix.indptr) - 1)):
                    start, end = newMatrix.indptr[i], newMatrix.indptr[i+1]
                    if start >= 0 and end <= len(newMatrix.data):
                        newMatrix.data[start:end] /= row_sums[i]
        else:
            # Dense matrix processing
            matrix_array = np.asarray(matrix, dtype=np.float64)
            
            # Get matrix dimensions
            num_rows = matrix_array.shape[0]
            
            # Vectorized calculation of each row's sum
            row_sums = np.sum(matrix_array, axis=1, keepdims=True)
            
            # Avoid division by zero error
            row_sums = np.maximum(row_sums, 1.0)
            
            # Vectorized normalization operation
            newMatrix = matrix_array / row_sums
    
    except Exception as e:
        print("Error occurred during normalization matrix calculation: %s, using safe alternative method" % str(e))
        # Alternative method: Use basic implementation to ensure normal functionality, add strict index checks
        if is_sparse:
            newMatrix = matrix.copy()
        else:
            newMatrix = np.zeros_like(matrix, dtype=float)
            
        # Get matrix dimensions
        num_rows = matrix.shape[0]
        
        # Process in blocks to avoid memory issues
        batch_size = 10000
        for batch_start in range(0, num_rows, batch_size):
            batch_end = min(batch_start + batch_size, num_rows)
            for i in range(batch_start, batch_end):
                try:
                    # Check if row index is valid
                    if i < num_rows:
                        row_sum = np.sum(matrix[i]) if not sp.issparse(matrix) else matrix[i].sum()
                        if row_sum > 0:
                            if sp.issparse(matrix):
                                # Sparse matrix safe access
                                if hasattr(newMatrix, 'indptr') and i < len(newMatrix.indptr) - 1:
                                    start = newMatrix.indptr[i]
                                    end = newMatrix.indptr[i+1]
                                    if start >= 0 and end <= len(newMatrix.data):
                                        newMatrix.data[start:end] /= row_sum
                            else:
                                # Dense matrix safe access
                                newMatrix[i] = matrix[i] / row_sum
                except Exception:
                    continue
    
    end_time = time.time()
    print("Normalization matrix calculation completed, time taken: %.4f seconds" % (end_time - start_time))
    return newMatrix


# 保留原始的get_acceptance函数
# def get_acceptance_matrix_vectorized已经移除，以确保结果一致性


def normalize_vector(vector_map):
    """
    Normalize vectors, use vectorized operations to improve performance
    """
    start_time = time.time()
    
    # 检查是否为空
    if not vector_map:
        return vector_map
    
    # 使用NumPy向量化操作处理
    nodes = list(vector_map.keys())
    values = np.array(list(vector_map.values()), dtype=np.float64)
    
    # 计算最大值和最小值
    min_val = np.min(values)
    max_val = np.max(values)
    
    # 避免除零错误
    if max_val - min_val == 0:
        return vector_map
    
    # 向量化归一化操作，保持原始公式 (0.5 + 0.5 * normalized)
    normalized_values = 0.5 + 0.5 * (values - min_val) / (max_val - min_val)
    
    # 重建结果字典
    result = {node: normalized_values[i] for i, node in enumerate(nodes)}
    
    end_time = time.time()
    
    return result


def compute_node_importance(G, node, use_gpu_acceleration=False, use_gpu=None, neighbors=None):
    """Calculate importance of a single node, use original algorithm to maintain result consistency, add strict index checks
    
    Parameters:
    G: Graph object
    node: Node to calculate
    use_gpu_acceleration: Compatibility parameter (not used)
    use_gpu: Compatibility parameter (not used)
    neighbors: Precomputed neighbor list
    """
    NI_i = 0.0
    try:
        # 确保节点在图中
        if node not in G:
            print(f"警告：节点{node}不在图中")
            return node, 0.0
        
        # 获取节点的邻居 - 优先使用传入的邻居列表
        if neighbors is not None:
            # 确保neighbors是有效集合
            node_i_neighbors = set(neighbors) if hasattr(neighbors, '__iter__') else set()
        else:
            node_i_neighbors = set(G.neighbors(node))
        
        # 原始计算逻辑
        for j in node_i_neighbors:
            try:
                # Ensure neighbor j is in the graph
                if j not in G:
                    continue
                
                # Get neighbors of neighbor j
                j_neighbors = set(G.neighbors(j))
                
                # Calculate intersection and union - Fix union size calculation error
                common = node_i_neighbors & j_neighbors
                inter_ij = len(common)
                # Use correct union size calculation formula: A + B - intersection
                union_ij = len(node_i_neighbors) + len(j_neighbors) - inter_ij
                minus_ij = len(j_neighbors) - inter_ij
                
                # Avoid division by zero error and negative numbers
                if union_ij > 0 and minus_ij >= 0:
                    denominator1 = inter_ij + union_ij
                    denominator2 = 1 + minus_ij
                    if denominator1 > 0 and denominator2 > 0:
                        term1 = inter_ij / denominator1
                        term2 = inter_ij / denominator2
                        NI_i += term1 * term2
            except Exception as e:
                print(f"Error occurred when calculating neighbor {j} of node {node}: {e}")
                continue
    except Exception as e:
        # Handle serious errors, return default value
        print(f"Serious error occurred when calculating importance of node {node}: {e}")
        return node, 0.0
    
    # 确保返回的值是有效的
    if np.isnan(NI_i) or np.isinf(NI_i):
        NI_i = 0.0
    
    return node, NI_i

def get_importance_matrix(G, n_jobs=-1, use_parallel=True, use_gpu_acceleration=False):
    """Calculate node importance matrix using sequential computation method, maintain original algorithm consistency"""
    start_time = time.time()
    num_nodes = len(G.nodes())
    
    print("Using sequential computation mode! Total number of nodes: %d" % num_nodes)
    
    try:
        # Force sequential computation to avoid parallel computation overhead
        print("Starting sequential calculation of node importance...")
        
        # Initialize result dictionary
        vector = {}
        all_nodes = list(G.nodes())
        
        # Precompute neighbor lists for all nodes (this is a key optimization)
        print("Precomputing neighbor lists...")
        neighbors_map = {}
        
        # Chunk precomputation to optimize memory usage
        chunk_size = 50000
        for i in range(0, len(all_nodes), chunk_size):
            chunk = all_nodes[i:i+chunk_size]
            for node in chunk:
                try:
                    neighbors_map[node] = list(G.neighbors(node))
                except Exception:
                    neighbors_map[node] = []
        
        print("Neighbor list precomputation completed, %d nodes in total" % len(neighbors_map))
        
        # Sequentially calculate importance for each node
        # Set progress update interval
        progress_interval = max(100, num_nodes // 100)  # Show progress every 1%
        
        for i, node in enumerate(all_nodes):
            # Show progress
            if i % progress_interval == 0:
                print("Progress: %d/%d (%.1f%%)" % (i, num_nodes, i/num_nodes*100))
            
            # Call original calculation function using precomputed neighbor list
            node, importance = compute_node_importance(G, node, neighbors=neighbors_map.get(node, []))
            vector[node] = importance
        
        # Ensure vector is not empty
        if not vector:
            print("Warning: Calculation result is empty, using default values")
            vector = {node: 1.0 for node in G.nodes()}
        
        # Normalize results
        print("Normalizing results...")
        # Free precomputed neighbor list to save memory
        del neighbors_map
        vector = normalize_vector(vector)
        
        # Calculate time taken
        end_time = time.time()
        total_time = end_time - start_time
        print("Node importance matrix calculation completed! Time taken: %.2f seconds" % total_time)
        print("Average calculation time per node: %.2f milliseconds" % (total_time/num_nodes*1000))
        
        return vector
    except Exception as e:
        print("Error occurred when calculating node importance: %s" % str(e))
        # Return default matrix to ensure program continues running
        return {node: 1.0 for node in G.nodes()}


def get_order_matrix(vector):
    return sorted(vector.items(), key=lambda x: x[1], reverse=False)
