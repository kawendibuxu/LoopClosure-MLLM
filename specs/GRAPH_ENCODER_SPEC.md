# Graph Encoder Spec

> **Module**: `SceneGraphEncoder`  
> **File**: `src/models/scene_graph_encoder.py`  
> **Stage**: 2  
> **Related**: `specs/DATA_SPEC.md`（SceneGraphBatch）、`specs/CROSS_INTERACTION_SPEC.md`（下游）、`specs/TRAINING_SPEC.md`（Loss 细节）

---

## Module

| 项 | 值 |
|---|---|
| **Module** | `SceneGraphEncoder` |
| **作用** | 将 Scene Graph 编码为 **Scene Representation**（Scene Tokens），不做分类 |
| **Input** | `SceneGraphBatch` |
| **Output** | `dict`：`scene_tokens` `[B, 64, 512]` + 可选 `global_embedding` `[B, 512]` |

```
SceneGraphBatch
       ↓
SceneGraphEncoder
       ↓
{
  "scene_tokens":      [B, 64, 512],
  "global_embedding":  [B, 512]       ← 可选，供 Scene Tokens vs Global Embedding 消融
}
```

---

## Input / Output

### Input — `SceneGraphBatch`

| 字段 | Shape | dtype | 说明 |
|------|-------|-------|------|
| `node_features` | `[B, N, feature_dim+7]` | float32 | 连续特征（见 DATA_SPEC）；v1 默认 **775** |
| `label_ids` | `[B, N]` | int64 | → NodeEncoder `Embedding`；0 = pad |
| `node_mask` | `[B, N]` | bool | `True` = 有效节点 |
| `edge_index` | `[B, 2, E]` | int64 | `[source, target]` |
| `edge_mask` | `[B, E]` | bool | `True` = 有效边 |
| `direction_ids` | `[B, E]` | int64 | EdgeEncoder 输入 |
| `relative_pos` | `[B, E, 3]` | float32 | `(dx, dy, dz)` |
| `distance` | `[B, E, 1]` | float32 | 欧氏距离 |
| `feature_dim` | int | — | 与 Config / JSON 一致；v1 默认 768 |

默认 padding：`N = 64`，`E = 256`。

> **`node_input_dim` = `feature_dim + 7`**（Config 可写 `feature_dim: 768` 自动推导，勿写死 785）。

> **v1 不使用** `support` / `overlap`（留作 v2 消融，见文末）。

### Output

| 字段 | Shape | dtype | 说明 |
|------|-------|-------|------|
| `scene_tokens` | `[B, 64, 512]` | float32 | 主输出，Scene Representation |
| `global_embedding` | `[B, 512]` | float32 | 可选；由 `scene_tokens` 池化得到，供对照实验 |

**`global_embedding` 计算方式**（由 config `global_pool` 决定）：

| `global_pool` | 公式 |
|---------------|------|
| `mean`（默认） | `scene_tokens.mean(dim=1)` |
| `cls` | `scene_tokens[:, 0, :]`（第一个 learnable query slot） |

---

## Forward

```
NodeEncoder
       ↓
EdgeEncoder
       ↓
PyG TransformerConv × 6        ← 使用 PyG 现成层，禁止自写 Attention
       ↓
AttentionPooling
       ↓
LayerNorm
       ↓
scene_tokens [B, 64, 512]
       ↓
global_embedding [B, 512]      ← 可选池化
```

---

## Sub-modules（逐层展开）

### 1. NodeEncoder

**不用 one-hot**；`label_ids` → `Embedding(num_labels, 128)`。

```
node_features  [B, N, feature_dim+7]
label_ids      [B, N]
       ↓
Linear(node_input_dim → 384)     # node_input_dim = feature_dim + 7
       ↓
Concat with Embedding(label_ids) → [B, N, 384+128=512]
  label_emb = Embedding(num_labels, 128)(label_ids)
       ↓
LayerNorm(512)
       ↓
GELU
       ↓
Dropout        p = 0.1
       ↓
Output         [B, N, 512]   ← node_tokens
```

v1 默认：`feature_dim=768` → `node_input_dim=775`。

---

### 2. EdgeEncoder（v1 精简版）

**v1 只用三个字段**：`direction` + `relative_pos` + `distance`。

```
direction_ids  [B, E]        → Embedding(num_directions=10, 64)  → [B, E, 64]
relative_pos   [B, E, 3]     → Linear(3, 32)                     → [B, E, 32]
distance       [B, E, 1]     → Linear(1, 32)                     → [B, E, 32]
       ↓
Concat         64 + 32 + 32 = 128
       ↓
LayerNorm      128
       ↓
GELU
       ↓
Output         edge_attr  [B, E, 128]
```

> `support` / `overlap` **不在 v1 实现**。v2 消融时再加 Linear(1,16) 各一支。

---

### 3. Graph Backbone × 6 — PyG `TransformerConv`（v1 默认）

**原则：禁止自行实现 Edge-aware Multihead Attention。**  
论文创新不在这里，第一版求稳定，直接用 PyTorch Geometric 现成层。

#### v1 默认：`torch_geometric.nn.TransformerConv`

```python
from torch_geometric.nn import TransformerConv

TransformerConv(
    in_channels=512,
    out_channels=64,       # heads=8 → 64×8=512
    heads=8,
    edge_dim=128,
    dropout=0.1,
    concat=True,
)
```

#### 每层包装（FFN 用标准 nn，Attention 交给 PyG）

```
Input          node_tokens [num_nodes_total, 512]    ← PyG Batch 展平后
               edge_index  [2, num_edges_total]
               edge_attr   [num_edges_total, 128]
       ↓
TransformerConv                           ← PyG 内置，含 edge 条件 attention
       ↓
Dropout + Residual + LayerNorm
       ↓
FFN（标准 MLP，非自写 attention）
  Linear  512 → 2048
  GELU
  Dropout
  Linear  2048 → 512
       ↓
Dropout + Residual + LayerNorm
       ↓
Output         node_tokens [num_nodes_total, 512]
```

堆叠 **6 层**，层间结构相同。

#### Batch 图 → PyG Batch

`SceneGraphBatch` 在进入 Graph Backbone 前，须转为 PyG `Batch`：

```python
# helper: src/data/scene_graph_batch.py 或 encoder 内部
pyg_batch = scene_graph_batch_to_pyg(batch)
# 返回: x, edge_index, edge_attr, batch_vector
```

> 实现细节见 **`specs/DATA_SPEC.md`**。禁止在 encoder 里手写 sparse attention mask。

#### v2 可选（非 v1 范围）

| 选项 | 说明 |
|------|------|
| `GraphGPS` | 替换 TransformerConv 堆叠，作 backbone 消融 |
| 自研 Edge-aware Attention | **不做**，除非 v2 有充分理由 |

---

### 4. AttentionPooling

```
64 Learnable Queries     [64, 512]  （nn.Parameter，× batch 扩展为 [B, 64, 512]）
       ↓
CrossAttention           nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
  Q ← learnable queries
  K, V ← node_tokens [B, N, 512]   ← 从 PyG 输出 scatter 回 [B, N, 512]
  key_padding_mask ← ~node_mask
       ↓
Residual + LayerNorm
       ↓
Output                   [B, 64, 512]
```

---

### 5. Output LayerNorm + Global Pooling

```
scene_tokens [B, 64, 512]
       ↓
LayerNorm
       ↓
scene_tokens [B, 64, 512]          ← 主输出
       ↓
global_embedding [B, 512]          ← mean 或 cls（见 Config）
```

---

## Loss（训练上下文）

Graph Encoder **不单独算 loss**，与 Cross-Scene Interaction 联合训练。

```
out_q = encoder(query_graph)     → out_q["scene_tokens"]  [B, 64, 512]
out_p = encoder(positive_graph)  → out_p["scene_tokens"]
out_n = encoder(negative_graph)  → out_n["scene_tokens"]
       ↓
CrossSceneInteraction(out_q["scene_tokens"], out_p["scene_tokens"])
       ↓
cross_attention_score  [B, 1]
       ↓
L_bce  +  λ · L_contrast (InfoNCE)
```

> v1 训练主路径只用 `scene_tokens`。`global_embedding` 不参与 loss，仅供推理/消融（如 Global Embedding + Cosine baseline）。

完整训练流程见 **`specs/TRAINING_SPEC.md`**。

---

## Config

```yaml
encoder:
  type: transformer_conv
  backend: pyg
  feature_dim: 768                  # 与 Builder / DATA config 一致
  node_input_dim: auto              # feature_dim + 7；或显式 775
  label_embed_dim: 128
  num_labels: 512                   # Embedding 表大小（≥ registry max id + 1）
  edge_embed_dim: 128
  num_directions: 10
  hidden_dim: 512
  num_layers: 6
  num_heads: 8
  ffn_dim: 2048
  dropout: 0.1
  num_scene_tokens: 64
  pooling_type: attention
  return_global_embedding: true
  global_pool: mean
  max_nodes: 64
  max_edges: 256
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `feature_dim` | 768 | 与 JSON `feature_dim` 一致 |
| `node_input_dim` | `feature_dim+7` | 连续 node 特征维；**勿写死 785** |
| `label_embed_dim` | 128 | `label_id` Embedding 维 |
| `num_labels` | 512 | Embedding 词表大小 |

配置文件：`configs/train_representation.yaml`

---

## 接口

```python
# src/models/scene_graph_encoder.py

from typing import TypedDict
import torch
from torch import Tensor

class EncoderOutput(TypedDict):
    scene_tokens: Tensor       # [B, num_scene_tokens, hidden_dim]
    global_embedding: Tensor   # [B, hidden_dim]，当 return_global_embedding=True

class SceneGraphEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        ...

    def forward(self, batch: SceneGraphBatch) -> EncoderOutput:
        """
        Args:
            batch: SceneGraphBatch

        Returns:
            {
                "scene_tokens":     [B, 64, 512],
                "global_embedding": [B, 512],   # if config.return_global_embedding
            }
        """
        ...
```

---

## 单元测试

文件：`tests/test_scene_graph_encoder.py`

| 测试 | 断言 |
|------|------|
| `test_output_shape` | `scene_tokens` → `(1, 64, 512)`；`global_embedding` → `(1, 512)` |
| `test_empty_graph` | 0 node → 无 NaN |
| `test_gradient_flow` | `loss.backward()` 不报错 |
| `test_batch` | B=4, 变长 node → shape 正确 |
| `test_global_pool_mean` | `global_embedding ≈ scene_tokens.mean(1)` |
| `test_global_pool_cls` | `global_embedding == scene_tokens[:, 0]` |
| `test_pyg_backend` | 确认使用 `TransformerConv`，无自定义 attention 模块 |

---

## 消融变体

### v1 默认（只实现这些）

| 项 | 值 |
|---|---|
| Graph backbone | PyG `TransformerConv` × 6 |
| EdgeEncoder | direction + relative_pos + distance |
| 主输出 | `scene_tokens` [B, 64, 512] |
| 辅输出 | `global_embedding` [B, 512] |

### v2+ 可选（暂不实现）

| 变体 | Config Key | 说明 |
|------|------------|------|
| GraphGPS backbone | `encoder.type: graphgps` | 替换 TransformerConv |
| Edge + support/overlap | `encoder.use_support_overlap: true` | EdgeEncoder 扩展 |
| GCN / GAT baseline | `encoder.type: gcn \| gat` | 弱 baseline |
| Token 数 | `encoder.num_scene_tokens` | {16, 32, 64, 128} |
| Pooling | `encoder.pooling_type` | {attention, mean, cls} |
| Global vs Tokens 实验 | 下游用 `global_embedding` + cosine | 对照 Scene Tokens 主路径 |

---

*End of Graph Encoder Spec.*
