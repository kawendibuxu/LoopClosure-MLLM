# Data Spec

> **作用**：[`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md) JSON → PyTorch  
> **下游**：[`GRAPH_ENCODER_SPEC.md`](GRAPH_ENCODER_SPEC.md) 消费 `SceneGraphBatch`

---

## 1. 数据流

```
{scene_graph_root}/{sequence_id}/{frame_id:06d}.json
              ↓
      SceneGraphDataset          ← 路径由 Config 解析，非 Pair 文件硬编码
              ↓
         SceneGraph (dict)
              ↓
      collate_scene_graphs()
              ↓
       SceneGraphBatch
              ↓
      SceneGraphEncoder
```

---

## 2. 路径解析（Centralized）

**禁止**在 Pair JSONL 里存 `*_graph_path`。

```python
def resolve_scene_graph_path(
    scene_graph_root: str,   # config: cache/scene_graphs
    sequence_id: str,
    frame_id: int,
) -> Path:
    return Path(scene_graph_root) / sequence_id / f"{frame_id:06d}.json"
```

缓存目录变更 → **只改 Config**，Pair 文件仍然有效。

---

## 3. SceneGraphDataset

```python
class SceneGraphDataset(Dataset):
    def __init__(
        self,
        scene_graph_root: str,
        sequence_id: str,
        frame_ids: list[int] | None = None,
        validate_schema: bool = True,
    ): ...

    def __getitem__(self, idx: int) -> dict:
        path = resolve_scene_graph_path(self.root, self.sequence_id, frame_ids[idx])
        ...
```

读取后校验：`len(node["feature"]) == graph["feature_dim"]`。

---

## 4. PairDataset

### 4.1 Pair JSONL 格式（无路径）

每行一条：

```json
{
  "sequence_id": "00",
  "query_frame_id": 1234,
  "candidate_frame_id": 567,
  "label": 1,
  "source": "positive_gt"
}
```

| 字段 | 说明 |
|------|------|
| `sequence_id` | 序列 ID |
| `query_frame_id` | query 帧 |
| `candidate_frame_id` | candidate 帧 |
| `label` | 0 / 1 |
| `source` | `positive_gt` \| `random_negative` \| `retrieval_top50` |

**不含** `query_graph_path` / `candidate_graph_path`。

### 4.2 Dataset 加载逻辑

```python
class PairDataset(Dataset):
    def __init__(
        self,
        pairs_path: str,
        scene_graph_root: str,    # from config
        validate_schema: bool = True,
    ): ...

    def __getitem__(self, idx: int) -> dict:
        row = self.pairs[idx]
        q = load_graph(self.root, row["sequence_id"], row["query_frame_id"])
        c = load_graph(self.root, row["sequence_id"], row["candidate_frame_id"])
        return {
            "query_graph": q,
            "candidate_graph": c,
            "label": row["label"],
            "sequence_id": row["sequence_id"],
            "query_frame_id": row["query_frame_id"],
            "candidate_frame_id": row["candidate_frame_id"],
        }
```

---

## 5. `node_features` 与 `label_ids`（分离）

**不用 one-hot。** `label_id` 单独张量，由 Encoder `Embedding` 处理。

### 5.1 `node_features`（连续特征）

```
D_node = feature_dim + 3 + 3 + 1 = feature_dim + 7
```

| 片段 | 维数 | 来源 |
|------|------|------|
| visual feature | `feature_dim` | `node["feature"]`（= graph `feature_dim`） |
| center normalized | 3 | `(center3d - scene_center) / 20.0` |
| size log | 3 | `log1p(size3d)` |
| score | 1 | `node["score"]` |

**v1 默认** `feature_dim=768` → **`D_node = 775`**  
换 DINOv2-L → Config `feature_dim=1024` → **`D_node=1031`**，Schema 不变。

### 5.2 `label_ids`（离散，不进 node_features）

```python
label_ids[i] = node["label_id"]   # int, >= 1 for valid nodes
# padding nodes: label_id = 0
```

Encoder：`nn.Embedding(num_labels, label_embed_dim=128)`（见 ENCODER_SPEC）。

---

## 6. 边字段

| Batch 字段 | JSON 来源 |
|------------|-----------|
| `edge_index` | `src`, `dst` |
| `relative_pos` | `dx`, `dy`, `dz` |
| `distance` | `distance` |
| `direction_ids` | `DIRECTION_VOCAB[direction]` |

```python
DIRECTION_VOCAB = [
    "<pad>", "overlap", "left_of", "right_of", "front_of", "behind",
]
```

---

## 7. `SceneGraphBatch`

```python
@dataclass
class SceneGraphBatch:
    # Nodes
    node_features: Tensor       # [B, N, feature_dim + 7]   float32
    label_ids: Tensor           # [B, N]                    int64
    node_mask: Tensor           # [B, N]                    bool

    # Edges
    edge_index: Tensor          # [B, 2, E]                 int64
    edge_mask: Tensor           # [B, E]                    bool
    direction_ids: Tensor       # [B, E]                    int64
    relative_pos: Tensor        # [B, E, 3]                 float32
    distance: Tensor            # [B, E, 1]                 float32

    # Metadata
    feature_dim: int            # 本 batch 特征维（各 graph 须一致）
    num_nodes: Tensor           # [B]
    num_edges: Tensor           # [B]
    frame_ids: Tensor | None    # [B]
    sequence_ids: list[str] | None
```

| 常量 | 值 |
|------|-----|
| `N_MAX` | 64 |
| `E_MAX` | 256 |

**Batch 内所有 graph 的 `feature_dim` 必须相同**；否则 collate 报错（或按 config 固定维训练）。

---

## 8. `collate_scene_graphs`

```python
def collate_scene_graphs(
    graphs: list[dict],
    max_nodes: int = 64,
    max_edges: int = 256,
    expected_feature_dim: int | None = None,  # from config; validate if set
) -> SceneGraphBatch:
    ...
```

Padding：

| 张量 | Padding |
|------|---------|
| `node_features` | 0 |
| `label_ids` | 0 |
| `node_mask` | False |
| `edge_*` | 同 v1 |

---

## 9. `collate_pairs`

```python
def collate_pairs(batch: list[dict]) -> dict:
    return {
        "query_batch": collate_scene_graphs([b["query_graph"] for b in batch]),
        "candidate_batch": collate_scene_graphs([b["candidate_graph"] for b in batch]),
        "labels": torch.tensor([b["label"] for b in batch]),
        ...
    }
```

---

## 10. Config

```yaml
data:
  scene_graph_root: cache/scene_graphs    # 唯一 root；Pair 不存绝对路径
  pairs_dir: data/pairs
  feature_dim: 768                        # 与 Builder config 一致；校验用
  max_nodes: 64
  max_edges: 256
  scene_center_scale: 20.0
  validate_schema: true
```

---

## 11. 与 Encoder 对接

| Encoder 需要 | DATA_SPEC 提供 |
|--------------|----------------|
| `node_features [B,N,D_node]` | §5.1，`D_node=feature_dim+7` |
| `label_ids [B,N]` | §5.2 |
| `node_mask`, `edge_*` | §7 |

`node_input_dim` in Encoder config = **`feature_dim + 7`**（或由 `feature_dim` 自动推导）。

---

## 12. 单元测试

| 测试 | 断言 |
|------|------|
| `test_feature_dim_validation` | `len(feature)==feature_dim` |
| `test_node_dim_768` | feature_dim=768 → node_features last dim **775** |
| `test_label_ids_separate` | `label_ids` 存在；不在 `node_features` 内 |
| `test_pair_no_paths` | JSONL 无 path；Dataset 用 root+sequence+frame 加载 |
| `test_path_resolver` | 改 root config → 仍能加载 |

---

## 13. Spec 链

```
GRAPH_SCHEMA.md → GRAPH_BUILDER_SPEC.md → DATA_SPEC.md → GRAPH_ENCODER_SPEC.md
```

---

*End of Data Spec.*
