# LALPA

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the official implementation of the **Label Acceptance based Label Propagation Algorithm (LALPA)** for community detection in complex networks, as presented in our paper.

## 🚀 Quick Start

### For Small to Medium Networks
```bash
python newMethod.py
```

Runs LALPA on the included `lesmis` dataset.

### For Large-scale Networks

```python
python newMethod_large.py
```

Optimized version for large-scale networks like Amazon dataset(334,863 nodes, 925,872 edges).