# Graph Builder Framework Spec

> **Version**: v1.0（Frozen）  
> **地位**：Graph Builder **框架层** Spec（接口 + 编排 + 目录）；不实现具体感知模型  
> **输出协议**：必须严格符合 [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md)  
> **实现细节**：感知工具链选型见 [`GRAPH_BUILDER_SPEC.md`](GRAPH_BUILDER_SPEC.md)  
> **论文表述**：*Our method is decoupled from the specific graph construction pipeline.*

---

## 1. Purpose

Graph Builder Framework 定义统一接口：将原始 **RGB-D** 观测转换为 **Scene Graph**。

| 框架负责 | 框架不负责 |
|----------|------------|
| 编排完整 Pipeline | 实现感知模型本身 |
| 定义模块接口与目录 | Graph Encoder / Training / MLLM |

**每个 Builder 的输出必须严格遵循 [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md)。**

---

## 2. Pipeline（固定顺序）

每个 Graph Builder **必须且只能** 按以下顺序执行；**不得跳过或重排**任何阶段。

```
RGB Image
      │
      ▼
Object Detection
      │
      ▼
Instance Segmentation
      │
      ▼
Depth Projection
      │
      ▼
Feature Extraction
      │
      ▼
Graph Construction
      │
      ▼
SceneGraph
      │
      ▼
JSON
```

---

## 3. Directory Structure

```
src/graph_builder/
├── base_builder.py
├── builder.py
├── builder_factory.py
├── groundingdino_detector.py
├── sam2_segmenter.py
├── depth_projector.py
├── dinov2_extractor.py
└── graph_constructor.py
```

| 文件 | 职责 |
|------|------|
| `base_builder.py` | 抽象基类 `BaseGraphBuilder` |
| `builder.py` | `GraphBuilder` 编排完整 pipeline |
| `builder_factory.py` | 按 config 创建 builder 实例 |
| `groundingdino_detector.py` | 检测模块 |
| `sam2_segmenter.py` | 分割模块 |
| `depth_projector.py` | Depth → 3D 几何 |
| `dinov2_extractor.py` | 视觉特征提取 |
| `graph_constructor.py` | 感知输出 → `SceneGraph` |

---

## 4. Responsibilities

### 4.1 `BaseGraphBuilder`

- 定义标准接口
- **必须是** Abstract Base Class（ABC）
- **不得** 实现感知算法

**Required interface**:

```python
# src/graph_builder/base_builder.py

from abc import ABC, abstractmethod


class BaseGraphBuilder(ABC):
    """All builders orchestrate the same pipeline stages."""

    @abstractmethod
    def detect(self):
        """Object detection stage."""
        ...

    @abstractmethod
    def segment(self):
        """Instance segmentation stage."""
        ...

    @abstractmethod
    def project_depth(self):
        """Depth projection stage."""
        ...

    @abstractmethod
    def extract_features(self):
        """Feature extraction stage."""
        ...

    @abstractmethod
    def construct_graph(self):
        """Graph construction stage."""
        ...

    @abstractmethod
    def save_graph(self):
        """Persist SceneGraph to JSON (+ optional masks)."""
        ...

    def build(self):
        """Run full pipeline in fixed order (see §4.2)."""
        ...
```

---

### 4.2 `GraphBuilder`

`GraphBuilder` 编排完整 pipeline。

`build()` **必须且只能** 按以下顺序调用：

```
detect()
      ↓
segment()
      ↓
project_depth()
      ↓
extract_features()
      ↓
construct_graph()
      ↓
save_graph()
```

**不允许** 在此之外增加额外处理步骤。

---

### 4.3 `GroundingDINODetector`

| 项 | 规格 |
|---|---|
| **Input** | RGB image |
| **Output** | Bounding Boxes, Labels, Detection Scores |

- 仅做 **object detection**
- **不得** 调用 SAM2
- **不得** 使用 depth

---

### 4.4 `SAM2Segmenter`

| 项 | 规格 |
|---|---|
| **Input** | RGB image, Bounding Boxes |
| **Output** | Instance Masks |

- 仅做 **segmentation**
- **不得** 做 feature extraction

---

### 4.5 `DepthProjector`

| 项 | 规格 |
|---|---|
| **Input** | Depth image, Mask, Camera Intrinsics |
| **Output** | `center3d`, `size3d` |

- 仅做几何反投影
- **不得** 做语义处理

---

### 4.6 `DINOv2FeatureExtractor`

| 项 | 规格 |
|---|---|
| **Input** | RGB Crop, Mask |
| **Output** | Visual Feature（维度来自 **Config**，写入 JSON `feature_dim`） |

- **不得** 感知 graph 结构
- 维数由 `configs/builder.yaml` 配置，**不写死在 Schema**

---

### 4.7 `GraphConstructor`

| 项 | 规格 |
|---|---|
| **Input** | Bounding Boxes, Masks, 3D Centers, Features |
| **Output** | `SceneGraph`（符合 [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md)） |

- 将感知输出组装为 `SceneGraph` dataclass / dict
- 分配 `label_id`（见 `GRAPH_BUILDER_SPEC.md` LabelRegistry）
- 构造 `edges`（direction, dx, dy, dz, distance）

---

## 5. Builder Factory

必须提供 **Builder Factory**。

```python
# src/graph_builder/builder_factory.py

builder = BuilderFactory.create(builder_type="groundingdino")
```

**Future builders**（须继承 `BaseGraphBuilder`）：

| Builder | 状态 |
|---------|------|
| `GroundingDINOBuilder`（默认） | v1 |
| `Open3DISBuilder` | 预留 |
| `YOLOWorldBuilder` | 预留 |
| `CustomBuilder` | 预留 |

**下游模块（Dataset / Encoder / Training / MLLM）不得知道当前使用的是哪个 Builder。**

---

## 6. Configuration

配置文件：**`configs/builder.yaml`**

```yaml
builder:
  detector: groundingdino
  segmenter: sam2
  feature_extractor: dinov2
  graph_constructor: default
  save_json: true
  save_masks: false

  feature:
    model: facebook/dinov2-base
    dim: 768                    # → JSON feature_dim

  output_root: cache/scene_graphs
```

- **禁止** 硬编码路径
- 所有路径由 config 提供

---

## 7. Input

### Required

| 输入 | 说明 |
|------|------|
| RGB | 彩色图像 |
| Depth | 深度图（米） |
| Camera Intrinsics | 相机内参 |
| Frame ID | 与 `{frame_id:06d}.json` 一致 |
| Sequence ID | 如 `"00"` |

### Optional

| 输入 | 说明 |
|------|------|
| Pose | 写入 JSON `pose`（通常来自 GT） |
| Timestamp | 写入 JSON `timestamp` |

---

## 8. Output

### 目录布局

```
{output_root}/{sequence_id}/
├── 000001.json
├── 000002.json
├── label_registry.json
└── masks/{frame_id:06d}/{node_id:03d}.png
```

- 每个 JSON **必须** 通过 `GRAPH_SCHEMA.md` 校验
- 使用已有 `src/scene_graph/schema.py` 的 `save_scene_graph` / `validate_scene_graph`

---

## 9. Dependency Rules

### Graph Builder **CAN** depend on

- GroundingDINO
- SAM2
- DINOv2
- OpenCV
- NumPy

### Graph Builder **MUST NOT** depend on

| 禁止依赖 | 原因 |
|----------|------|
| Graph Encoder | 解耦表示学习 |
| Dataset | 解耦数据加载 |
| Training | 解耦训练循环 |
| MLLM | 解耦推理模块 |

---

## 10. Error Handling

每个 stage **自行检查** 输出。

| 失败场景 | 行为 |
|----------|------|
| Detection 失败 | **Skip frame** |
| Segmentation 失败 | **Skip frame** |
| Feature extraction 失败 | **Skip frame** |

- 错误必须 **logging** 记录
- Builder 必须 **继续处理** 剩余帧（batch 不中断）

---

## 11. Logging

每一帧处理完成后必须 log：

| 字段 | 说明 |
|------|------|
| Frame ID | 当前帧 |
| Number of objects | 检测/保留 node 数 |
| Number of edges | 边数 |
| Processing time | 耗时（秒） |
| Output path | 写入的 JSON 路径 |

使用 Python `logging` 模块；**禁止** 仅 `print`。

---

## 12. Unit Tests

| 测试文件 | 覆盖模块 |
|----------|----------|
| `tests/test_builder_factory.py` | `BuilderFactory` |
| `tests/test_detector.py` | `GroundingDINODetector` |
| `tests/test_segmenter.py` | `SAM2Segmenter` |
| `tests/test_depth_projector.py` | `DepthProjector` |
| `tests/test_feature_extractor.py` | `DINOv2FeatureExtractor` |
| `tests/test_graph_constructor.py` | `GraphConstructor` |
| `tests/test_builder_pipeline.py` | 端到端 `GraphBuilder.build()` |

**每个模块必须可独立测试通过。**

---

## 13. Development Notes

| 原则 | 说明 |
|------|------|
| 本文档 = 框架 | 只规定接口、编排、目录、依赖边界 |
| 感知模型 = 实现细节 | GroundingDINO / SAM2 / DINOv2 可替换 |
| 框架不变 | 换 Detector 不改 `BaseGraphBuilder` 接口 |
| Schema 不变 | 换 Builder 不改 [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md) |
| 新 Builder | 必须继承 `BaseGraphBuilder`，preserve 同一 `build()` 顺序 |

---

## 14. Spec 关系

```
GRAPH_SCHEMA.md                  ← Data Contract（JSON 协议）
       ↑
GRAPH_BUILDER_FRAMEWORK_SPEC.md  ← 本文件（框架：接口 + 编排 + 目录）
       ↑
GRAPH_BUILDER_SPEC.md            ← 实现细节（v1 工具链、LabelRegistry、边规则）
       ↑
DATA_SPEC.md                     ← JSON → SceneGraphBatch
```

**实现顺序建议**：

1. ✅ `GRAPH_SCHEMA.md` + `schema.py`
2. **本框架** → `src/graph_builder/` 骨架 + Factory
3. 各感知模块 stub → 离线 batch 生成 JSON
4. `DATA_SPEC.md` → Dataset

---

*End of Graph Builder Framework Spec — v1.0 Frozen*
