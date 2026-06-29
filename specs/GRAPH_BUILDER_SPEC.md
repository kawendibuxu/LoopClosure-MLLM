# Graph Builder Spec

> **Module**: Graph Builder（可替换实现）  
> **Stage**: 0 → 1  
> **地位**：**非创新**；输出必须符合 [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md)  
> **论文表述**：*Our method is decoupled from the specific graph construction pipeline.*

---

## 1. Builder is Replaceable（核心设计）

Graph 构建与下游 **Schema / Dataset / Encoder 解耦**。  
换感知栈 **只换 Builder 实现**，JSON 协议不变。

```
GraphBuilder (Interface)
       │
       ├── GroundingDINOBuilder    ← v1 默认
       ├── Open3DISBuilder         ← 备选
       └── YOLOWorldBuilder        ← 备选
       │
       ▼
  SceneGraph.json  (GRAPH_SCHEMA v1.0)
```

### 1.1 接口

```python
# src/scene_graph/builder/base.py

from abc import ABC, abstractmethod

class GraphBuilder(ABC):
    """All builders must output GRAPH_SCHEMA v1.0 JSON."""

    @abstractmethod
    def build_frame(
        self,
        sequence_id: str,
        frame_id: int,
        rgb_path: str,
        depth_path: str,
        calib_path: str,
        pose: dict,
    ) -> dict:
        """Returns SceneGraph dict; writes masks; sets feature_dim + label_id."""
        ...

    @abstractmethod
    def build_sequence(self, dataset_root: str, sequence_id: str) -> None:
        ...
```

### 1.2 v1 实现类

| 类 | 文件 | 状态 |
|----|------|------|
| `GroundingDINOBuilder` | `src/scene_graph/builder/grounding_dino_builder.py` | **v1 实现** |
| `Open3DISBuilder` | `src/scene_graph/builder/open3dis_builder.py` | stub |
| `YOLOWorldBuilder` | `src/scene_graph/builder/yolo_world_builder.py` | stub |

工厂：

```python
def build_graph_builder(config) -> GraphBuilder:
    if config.builder.type == "grounding_dino":
        return GroundingDINOBuilder(config)
    ...
```

---

## 2. v1 Pipeline — `GroundingDINOBuilder`

```
RGB + Depth
     ↓
GroundingDINO        → bbox2d, label, score
     ↓
SAM2                 → mask
     ↓
Depth + Intrinsics   → center3d, size3d
     ↓
DINOv2 (Config)      → feature[float], feature_dim=768
     ↓
LabelRegistry        → label_id
     ↓
Graph Constructor    → nodes + edges
     ↓
{frame_id:06d}.json
```

| 步骤 | 工具 | 说明 |
|------|------|------|
| Detection | **GroundingDINO** | 固定，不让 Codex 自选 |
| Segmentation | **SAM2** | 固定 |
| Feature | **DINOv2-base** | 维数由 **Config** `feature_dim: 768` 决定，写入 JSON 顶层 |
| 3D | **Depth + Intrinsics** | 不用 LiDAR |
| Label ID | **LabelRegistry** | 字符串 `label` → 稳定 `label_id` |

> 以后换 DINOv2-L (1024) 或 SigLIP (1152)：**只改 Config**，JSON 仍用 `feature` + `feature_dim`。

---

## 3. Input

| 输入 | 说明 |
|------|------|
| RGB | `sequences/{seq}/image_2/{frame:06d}.png` |
| Depth | RGB-D depth（米） |
| Intrinsics | `calib.txt` |
| Pose GT | `poses/{seq}.txt` → JSON `pose` |

```bash
python scripts/build_scene_graphs.py \
  --config configs/build_scene_graph.yaml \
  --dataset_root /path/to/kitti \
  --sequence_id 00
```

---

## 4. Object Detection — GroundingDINO

| 输出 | 写入 JSON |
|------|-----------|
| `bbox2d` | ✓ |
| `label` | ✓ 小写+下划线 |
| `score` | ✓ |

静态类 prompt + 动态类过滤（person, car… 丢弃）。

---

## 5. Segmentation — SAM2

Mask → `masks/{frame_id:06d}/{node_id:03d}.png`，`mask_path` 写相对路径。

---

## 6. Visual Feature — DINOv2（维数来自 Config）

```yaml
feature:
  model: facebook/dinov2-base
  dim: 768                    # → JSON feature_dim；换 1024/1152 只改这里
```

```python
feat = dinov2(crop).cls_token          # [feature_dim]
graph["feature_dim"] = config.feature.dim
node["feature"] = feat.tolist()
assert len(node["feature"]) == graph["feature_dim"]
```

**不用 CLIP**（v1）。

---

## 7. LabelRegistry — `label_id` 分配

文件：`cache/scene_graphs/{sequence_id}/label_registry.json`

```json
{
  "next_id": 15,
  "labels": {
    "1": "pole",
    "2": "traffic_sign",
    "11": "chair"
  }
}
```

规则：

- Builder 见新 `label` 字符串 → 分配递 increment `label_id`
- 写入 node：`label_id` + `label`
- **不用 one-hot**；Encoder 侧 `nn.Embedding(num_labels, 128)`

---

## 8. 3D — Depth + Intrinsics

`center3d`：mask 内有效 depth 反投影，取中位数。  
`size3d`：3D AABB，各维 ≥ 0.01 m。

---

## 9. Graph Constructor — 边

v1 字段：`src`, `dst`, `direction`, `dx`, `dy`, `dz`, `distance`。

`direction`：`left_of` | `right_of` | `front_of` | `behind` | `overlap`  
**不含** support / overlap。

---

## 10. Output

| 输出 | 路径 |
|------|------|
| Scene Graph | `{output_root}/{sequence_id}/{frame_id:06d}.json` |
| Label registry | `{output_root}/{sequence_id}/label_registry.json` |
| Masks | `{output_root}/{sequence_id}/masks/...` |

必须含顶层 **`feature_dim`** 与 node **`label_id`**。

---

## 11. Config

```yaml
builder:
  type: grounding_dino          # grounding_dino | open3dis | yolo_world

scene_graph:
  output_root: cache/scene_graphs
  max_nodes: 64
  max_edges: 256
  feature:
    model: facebook/dinov2-base
    dim: 768                    # NOT hardcoded in Schema
  label:
    embed_dim: 128              # Encoder 用；Schema 不存
    registry_path: auto         # per-sequence label_registry.json
  detection:
    model: grounding_dino
  segmentation:
    model: sam2
```

---

## 12. 方案调研（v1 已选 GroundingDINO + SAM2）

| 方法 | RGB-D | Open Vocab | TUM 适配 | v1 |
|------|:-----:|:----------:|:--------:|:--:|
| **GroundingDINO + SAM2** | ✅ | ✅ | ⭐⭐⭐⭐⭐ | **采用** |
| Open3DIS | ✅ | ✅ | ⭐⭐⭐ | 接口预留 |
| YOLO-World + SAM2 | ✅ | ✅ | ⭐⭐⭐⭐ | 接口预留 |

换 Open3DIS → 新 Builder 类，**Schema / DATA_SPEC / Encoder 零改动**。

---

## 13. Checklist

- [ ] `src/scene_graph/builder/base.py` — `GraphBuilder` 接口
- [ ] `src/scene_graph/builder/grounding_dino_builder.py` — v1
- [ ] `src/scene_graph/label_registry.py`
- [ ] `src/scene_graph/schema.py`
- [ ] `scripts/build_scene_graphs.py`

---

*End of Graph Builder Spec.*
