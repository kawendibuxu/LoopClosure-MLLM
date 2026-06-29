# Project Structure

> **Version**: v1.0（Frozen）  
> **地位**：仓库目录、模块职责、依赖边界、PR 开发顺序的 **总规范**  
> **原则**：Spec-Driven Development — 所有实现必须严格遵循 Spec 文档

---

## 1. Design Principles

本项目采用 **Spec-Driven Development（规格驱动开发）**。

- 所有实现 **必须** 严格遵循 `specs/` 下的 Spec 文档
- 项目分层 **固定**，不得绕过 Data Contract

```
Raw RGB-D
    │
    ▼
Graph Builder
    │
    ▼
Scene Graph (JSON)
    │
    ▼
Dataset
    │
    ▼
Graph Encoder
    │
    ▼
Scene Representation
    │
    ▼
Cross Interaction
    │
    ▼
Projector
    │
    ▼
MLLM
```

**上层不得依赖下层的实现细节**（只依赖接口与数据协议）。

---

## 2. Project Directory

```
LoopClosure-MLLM/
├── configs/
│   ├── builder.yaml
│   ├── dataset.yaml
│   ├── encoder.yaml
│   ├── training.yaml
│   └── inference.yaml
│
├── docs/
│   └── DESIGN_SCENE_TOKENS.md          # Architecture Document（总体框架）
│
├── specs/                              # 所有实现 Spec（Frozen v1.0）
│   ├── PROJECT_STRUCTURE.md            # 本文件
│   ├── GRAPH_SCHEMA.md
│   ├── GRAPH_BUILDER_FRAMEWORK_SPEC.md
│   ├── GRAPH_BUILDER_SPEC.md
│   ├── DATA_SPEC.md
│   ├── GRAPH_ENCODER_SPEC.md
│   ├── CROSS_INTERACTION_SPEC.md
│   ├── TRAINING_SPEC.md
│   └── CODING_RULES.md
│
├── data/
│   ├── rgb/
│   ├── depth/
│   ├── poses/
│   ├── scene_graph/                    # 或 cache/scene_graphs/（由 config 指定）
│   └── pairs/
│
├── cache/                              # 运行时生成缓存（可选与 data/ 合并）
│   └── scene_graphs/
│
├── src/
│   ├── scene_graph/
│   │   ├── schema.py                   # ✅ PR1
│   │   ├── validator.py                # ✅ PR1
│   │   ├── io.py
│   │   └── label_registry.py
│   │
│   ├── graph_builder/
│   │   ├── base_builder.py
│   │   ├── builder_factory.py
│   │   ├── groundingdino_detector.py
│   │   ├── sam2_segmenter.py
│   │   ├── depth_projector.py
│   │   ├── dinov2_extractor.py
│   │   ├── graph_constructor.py
│   │   └── builder.py
│   │
│   ├── datasets/
│   │   ├── scene_graph_dataset.py
│   │   ├── pair_dataset.py
│   │   ├── scene_graph_batch.py
│   │   ├── collate.py
│   │   └── transforms.py
│   │
│   ├── models/
│   │   ├── node_encoder.py
│   │   ├── edge_encoder.py
│   │   ├── graph_transformer.py
│   │   ├── attention_pooling.py
│   │   ├── scene_graph_encoder.py
│   │   ├── cross_interaction.py
│   │   ├── projector.py
│   │   └── losses.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   ├── optimizer.py
│   │   └── scheduler.py
│   │
│   ├── inference/
│   │   ├── infer.py
│   │   ├── retrieval.py
│   │   └── reasoning.py
│   │
│   └── utils/
│
├── tests/
│   ├── test_schema.py                   # ✅ PR1
│   ├── test_builder.py
│   ├── test_dataset.py
│   ├── test_encoder.py
│   └── ...
│
├── scripts/
│   ├── build_graph.py
│   ├── train_encoder.py
│   ├── evaluate.py
│   └── inference.py
│
├── requirements.txt
├── pytest.ini
└── README.md
```

> **说明**：Spec 文档统一放在 **`specs/`**（非 `docs/`）。`docs/` 仅保留 Architecture 总览。

---

## 3. Module Responsibilities

### 3.1 `scene_graph/`

**只负责 Scene Graph 协议（Data Contract）。**

| 职责 | 文件 |
|------|------|
| SceneGraph / Node / Edge / Pose dataclass | `schema.py` |
| Schema validation | `validator.py` |
| JSON load / save | `io.py`（或 `schema.py`） |
| Label Registry | `label_registry.py` |

**Must NOT**：

- 调用 GroundingDINO / SAM2 / DINOv2
- 使用 PyTorch
- 包含训练或推理逻辑

Spec：[`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md)

---

### 3.2 `graph_builder/`

**负责 RGB-D → Scene Graph JSON。**

```
RGB
  ↓ GroundingDINO
  ↓ SAM2
  ↓ Depth Projection
  ↓ DINOv2 Feature
  ↓ Graph Constructor
  ↓ SceneGraph.json
```

- 输出 **必须** 符合 [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md)
- **不得** 了解 Graph Encoder

Spec：[`GRAPH_BUILDER_FRAMEWORK_SPEC.md`](GRAPH_BUILDER_FRAMEWORK_SPEC.md)、[`GRAPH_BUILDER_SPEC.md`](GRAPH_BUILDER_SPEC.md)

---

### 3.3 `datasets/`

**负责加载 Scene Graph，转为 Tensor Batch。**

```
SceneGraph.json
  ↓ SceneGraphDataset
  ↓ SceneGraph
  ↓ collate
  ↓ SceneGraphBatch
  ↓ Tensor
```

- **不得** 实现神经网络
- **不得** 调用 GroundingDINO

Spec：[`DATA_SPEC.md`](DATA_SPEC.md)

---

### 3.4 `models/`

**只负责神经网络。**

| 模块 | 文件 |
|------|------|
| NodeEncoder | `node_encoder.py` |
| EdgeEncoder | `edge_encoder.py` |
| GraphTransformer | `graph_transformer.py` |
| AttentionPooling | `attention_pooling.py` |
| SceneGraphEncoder | `scene_graph_encoder.py` |
| CrossInteraction | `cross_interaction.py` |
| Projector | `projector.py` |
| Losses | `losses.py` |

- **不得** 直接读 JSON
- **只能** 接收 Tensor / `SceneGraphBatch`

Spec：[`GRAPH_ENCODER_SPEC.md`](GRAPH_ENCODER_SPEC.md)、`CROSS_INTERACTION_SPEC.md`

---

### 3.5 `training/`

**只负责训练流程。**

| 模块 | 文件 |
|------|------|
| Trainer | `trainer.py` |
| Evaluator | `evaluator.py` |
| Optimizer | `optimizer.py` |
| Scheduler | `scheduler.py` |

- **不得** 包含 model 定义（model 在 `models/`）

Spec：`TRAINING_SPEC.md`

---

### 3.6 `inference/`

**只负责推理。**

| 模块 | 文件 |
|------|------|
| 端到端推理 | `infer.py` |
| 检索 | `retrieval.py` |
| MLLM 推理 | `reasoning.py` |

---

## 4. Dependency Rules

### 4.1 Allowed（允许依赖方向）

```
scene_graph
      ▲
      │
graph_builder

scene_graph
      ▲
      │
datasets

datasets
      ▲
      │
models

models
      ▲
      │
training

models
      ▲
      │
inference
```

### 4.2 Forbidden（禁止）

| 禁止 | 原因 |
|------|------|
| `models` → `graph_builder` | 表示学习不得依赖感知 |
| `models` → 直接读 Scene Graph JSON | 必须经 Dataset / Batch |
| `training` → `graph_builder` | 训练不得触发构图 |
| `datasets` → GroundingDINO | 数据层不得调用感知 |
| GraphEncoder 直接 `open(json)` | 违反 Data Contract 边界 |

---

## 5. Development Order（Frozen）

开发 **必须** 严格按以下 PR 顺序；**每个 PR 独立可运行、测试全绿后** 才能开始下一个。

```
PR1   Scene Graph Schema              ✅ 已完成
  ↓
PR2   Builder Framework
  ↓
PR3   GroundingDINO Detector
  ↓
PR4   SAM2 Segmenter
  ↓
PR5   Depth Projector
  ↓
PR6   DINOv2 Feature Extractor
  ↓
PR7   Graph Constructor
  ↓
PR8   Dataset
  ↓
PR9   Graph Encoder
  ↓
PR10  Cross Interaction
  ↓
PR11  Training
  ↓
PR12  Inference
```

| PR | Spec 参考 | 产出 |
|----|-----------|------|
| PR1 | `GRAPH_SCHEMA.md` | `schema.py`, `validator.py`, `test_schema.py` |
| PR2 | `GRAPH_BUILDER_FRAMEWORK_SPEC.md` | `base_builder.py`, `builder_factory.py`, `builder.py` |
| PR3–PR7 | `GRAPH_BUILDER_SPEC.md` | 各感知子模块 + `build_graph.py` |
| PR8 | `DATA_SPEC.md` | `datasets/*`, `test_dataset.py` |
| PR9 | `GRAPH_ENCODER_SPEC.md` | `models/scene_graph_encoder.py` 等 |
| PR10 | `CROSS_INTERACTION_SPEC.md` | `cross_interaction.py` |
| PR11 | `TRAINING_SPEC.md` | `training/*`, configs |
| PR12 | — | `inference/*`, `scripts/inference.py` |

---

## 6. Coding Rules

每个 PR **必须** 满足：

| 规则 | 要求 |
|------|------|
| Type hints | 所有 public 函数 / 方法 |
| Docstring | Google 风格 |
| Logging | 使用 `logging`，禁止仅 `print` |
| Tests | pytest，覆盖本 PR 模块 |
| Formatting | Black + PEP8 |

- 每个 PR **必须独立可执行**（不依赖未合并的下游 PR）
- 每个 PR **必须全部测试通过** 后才能开始下一 PR

详细规范见 `CODING_RULES.md`（待写）。

---

## 7. Architecture Freeze

- 本目录结构在 **Version 1.0 冻结**
- 未来可 **新增** 模块，但 **不得** 修改核心层级或数据流
- 若需重构层级 / 数据流，必须发布 **Version 2.0 Spec** 后再改代码

---

## 8. Spec 文档索引

| Spec | 路径 | 状态 |
|------|------|------|
| 项目结构 | [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) | ✅ 本文件 |
| Data Contract | [`GRAPH_SCHEMA.md`](GRAPH_SCHEMA.md) | ✅ |
| Builder 框架 | [`GRAPH_BUILDER_FRAMEWORK_SPEC.md`](GRAPH_BUILDER_FRAMEWORK_SPEC.md) | ✅ |
| Builder 实现 | [`GRAPH_BUILDER_SPEC.md`](GRAPH_BUILDER_SPEC.md) | ✅ |
| Dataset | [`DATA_SPEC.md`](DATA_SPEC.md) | ✅ |
| Graph Encoder | [`GRAPH_ENCODER_SPEC.md`](GRAPH_ENCODER_SPEC.md) | ✅ |
| Cross Interaction | `CROSS_INTERACTION_SPEC.md` | 待写 |
| Training | `TRAINING_SPEC.md` | 待写 |
| Coding Rules | `CODING_RULES.md` | 待写 |
| Architecture 总览 | [`../docs/DESIGN_SCENE_TOKENS.md`](../docs/DESIGN_SCENE_TOKENS.md) | ✅ |

---

*End of Project Structure — v1.0 Frozen*
