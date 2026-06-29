# LoopClosure-MLLM

**Scene Representation Learning for Foundation Models**

将场景图编码为 **Scene Tokens**（64×512），经 Cross-Scene Interaction 与 MLLM 融合，用于视觉回环检测与场景理解。

## 文档

| 文档 | 用途 |
|------|------|
| [specs/PROJECT_STRUCTURE.md](specs/PROJECT_STRUCTURE.md) | **目录 / 模块职责 / PR 顺序**（v1.0 Frozen） |
| [docs/DESIGN_SCENE_TOKENS.md](docs/DESIGN_SCENE_TOKENS.md) | Architecture Document（Stage 0–7 总体框架） |
| [specs/GRAPH_SCHEMA.md](specs/GRAPH_SCHEMA.md) | **Data Contract**（最高优先级，所有模块遵守） |
| [specs/GRAPH_BUILDER_FRAMEWORK_SPEC.md](specs/GRAPH_BUILDER_FRAMEWORK_SPEC.md) | Builder 框架（接口 / Pipeline / 目录） |
| [specs/GRAPH_BUILDER_SPEC.md](specs/GRAPH_BUILDER_SPEC.md) | Builder 实现细节（v1 工具链） |
| [specs/DATA_SPEC.md](specs/DATA_SPEC.md) | JSON → SceneGraphBatch |
| [specs/GRAPH_ENCODER_SPEC.md](specs/GRAPH_ENCODER_SPEC.md) | Graph Encoder 实现规格 |

**写代码顺序**：Schema → Builder → DATA_SPEC → Encoder

## Scene Token 是什么

> 一组保持局部空间语义的可学习场景表示（A set of learnable latent tokens preserving local spatial semantics）。

- **A set**：64 个 token × 512 维，不是 1 个 embedding
- **Latent**：语义由模型自行学习（如 Token17 → 家具布局）
- **Local structure**：保留局部场景信息，而非全局压缩

## Pipeline 概览

```
RGB / Depth / Point Cloud
         │
         ▼
Stage 0  Perception（GroundingDINO / SAM2 / Open3DIS，复用）
         ▼
Stage 1  Scene Graph（数据结构，自动生成）
         ▼
Stage 2  Graph Encoder                    ← 创新 ①
         ▼
Stage 3  Scene Tokens [64×512]             ← 创新 ②
         ▼
Stage 4  Cross-Scene Interaction           ← 创新 ③
         ▼
Stage 5  Projector [64×512 → 64×D_llm]   ← 创新 ④
         ▼
Stage 6  Frozen Foundation Model（Qwen / InternVL / Llama）
         ▼
Stage 7  Loop Decision（Graph + Cross-Attn + MLLM 融合）
```

## 快速开始

```bash
pip install -r requirements.txt

# Stage 0: 开放世界感知缓存
python scripts/build_perception_cache.py --dataset_root /path/to/kitti --sequence_id 00

# Stage 1: 构建场景图
python scripts/build_scene_graphs.py --dataset_root /path/to/kitti --sequence_id 00

# 粗检索索引（可选）
python scripts/build_global_index.py --dataset_root /path/to/kitti --sequence_id 00

# Pair 数据集
python scripts/build_pair_dataset.py --config configs/train_representation.yaml

# Phase A: 训练 Graph Encoder + Cross-Scene Interaction
python src/train/train_representation.py --config configs/train_representation.yaml

# 评估
python src/eval/recall_eval.py --checkpoint checkpoints/representation/best.pt --config configs/train_representation.yaml

# Phase B–C: Projector + MLLM（需 Phase A checkpoint）
python src/train/train_projector.py --config configs/train_mllm.yaml
```

## 配置

| 文件 | 用途 |
|------|------|
| `configs/train_representation.yaml` | Phase A：Stage 2–4（Encoder + Cross-Interaction） |
| `configs/train_mllm.yaml` | Phase B–C：Stage 5–6（Projector + Foundation Model） |

## 目录结构

见 [DESIGN_SCENE_TOKENS.md 第 11.4 节](docs/DESIGN_SCENE_TOKENS.md#114-目录结构)
