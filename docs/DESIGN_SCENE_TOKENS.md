# Scene Representation Learning for Foundation Models

> **文档版本**: v2.0 — Architecture Document（总体框架）  
> **实现细节** → 见 [`specs/`](../specs/) 目录下的拆分 Spec  
> **仓库**: `LoopClosure-MLLM`  
> **论文定位**: 核心贡献 = Scene Representation（Scene Tokens）+ Cross-Scene Interaction + MLLM 适配

### Spec 索引

| Spec 文件 | 内容 | 状态 |
|-----------|------|------|
| [`specs/PROJECT_STRUCTURE.md`](../specs/PROJECT_STRUCTURE.md) | **仓库结构 / 依赖 / PR 顺序**（v1.0 Frozen） | ✅ |
| [`specs/GRAPH_SCHEMA.md`](../specs/GRAPH_SCHEMA.md) | **Data Contract** — Scene Graph JSON 唯一协议 | ✅ |
| [`specs/GRAPH_BUILDER_FRAMEWORK_SPEC.md`](../specs/GRAPH_BUILDER_FRAMEWORK_SPEC.md) | Builder 框架（接口 / Pipeline / 目录） | ✅ |
| [`specs/GRAPH_BUILDER_SPEC.md`](../specs/GRAPH_BUILDER_SPEC.md) | Stage 0–1 实现细节（GroundingDINO+SAM2+DINOv2+Depth） | ✅ |
| [`specs/DATA_SPEC.md`](../specs/DATA_SPEC.md) | JSON → SceneGraphBatch / PairDataset | ✅ |
| [`specs/GRAPH_ENCODER_SPEC.md`](../specs/GRAPH_ENCODER_SPEC.md) | Stage 2 Graph Encoder | ✅ |
| `specs/CROSS_INTERACTION_SPEC.md` | Stage 4 Cross-Scene Interaction | 待写 |
| `specs/TRAINING_SPEC.md` | Loss、训练流程、Checkpoint | 待写 |
| `specs/CODING_RULES.md` | 代码规范 | 待写 |

> **写代码顺序**：GRAPH_SCHEMA → Builder → DATA_SPEC → Encoder → …

### 推荐开发顺序

1. `GRAPH_SCHEMA.md` — 数据协议冻结  
2. `GRAPH_BUILDER_SPEC.md` — 实现 Builder，离线生成 `SceneGraph.json`  
3. `DATA_SPEC.md` — Dataset + Collate  
4. `GRAPH_ENCODER_SPEC.md` — Encoder（等第一批 JSON 就绪后）  

---

## 目录

- [第 0 章：核心概念 — Scene Token 定义](#第-0-章核心概念--scene-token-定义)
- [第 1 章：端到端 Pipeline（Stage 0–7）](#第-1-章端到端-pipelinestage-07)
- [第 2 章：Stage 0 — Perception（复用，非创新）](#第-2-章stage-0--perception复用非创新)
- [第 3 章：Stage 1 — Scene Graph（数据结构，非创新）](#第-3-章stage-1--scene-graph数据结构非创新)
- [第 4 章：Stage 2 — Graph Encoder（创新 ①）](#第-4-章stage-2--graph-encoder创新-)
- [第 5 章：Stage 3 — Scene Token Learning（创新 ②）](#第-5-章stage-3--scene-token-learning创新-)
- [第 6 章：Stage 4 — Cross-Scene Interaction（创新 ③）](#第-6-章stage-4--cross-scene-interaction创新-)
- [第 7 章：Stage 5 — Projector（创新 ④）](#第-7-章stage-5--projector创新-)
- [第 8 章：Stage 6 — Foundation Model（冻结）](#第-8-章stage-6--foundation-model冻结)
- [第 9 章：Stage 7 — Final Decision（融合，非 LLM 独断）](#第-9-章stage-7--final-decision融合非-llm-独断)
- [第 10 章：训练策略与 Loss](#第-10-章训练策略与-loss)
- [第 11 章：数据、评估与目录结构](#第-11-章数据评估与目录结构)
- [第 12 章：Codex 实现 Checklist](#第-12-章codex-实现-checklist)
- [附录](#附录)

---

## 第 0 章：核心概念 — Scene Token 定义

**Scene Token** 是一组保持局部空间语义的可学习场景表示：

> *A set of learnable latent tokens preserving local spatial semantics.*

三个关键词：

| 关键词 | 含义 | 与 Graph Embedding 对比 |
|--------|------|-------------------------|
| **A set** | 不是 1 个向量，而是 **64 个** token，每个 512 维 → `[64, 512]` | Graph Embedding: `[1, 768]` 单向量 |
| **Latent** | 不是 "Chair Token" / "Desk Token"，语义由模型自行涌现 | 无人工语义绑定 |
| **Preserving local structure** | 尽量保留局部场景信息，而非全局压缩 | Graph Embedding 将全部信息压进一个向量 |

示例（训练后可能涌现，非人工定义）：

- Token1 → 桌子区域的空间布局
- Token2 → 窗户区域
- Token3 → 左侧开放空间

**它不是 Object，也不是 Pixel，而是局部 Scene。**

Foundation Model 天然处理 **Token 序列**，不是单向量 Embedding。因此本 Pipeline 的输出始终是 **Scene Tokens**，而非单个 scene embedding。

---

## 第 1 章：端到端 Pipeline（Stage 0–7）

### 1.1 总览图

```
RGB / Depth / Point Cloud
         │
         ▼
Stage 0  Open-world Perception          （复用，非创新）
         │  GroundingDINO / SAM2 / Open3DIS
         ▼
Stage 1  Scene Graph                    （数据结构，非创新）
         │
         ▼
Stage 2  Graph Encoder                    （创新 ①）
         │
         ▼
Stage 3  Scene Tokens [64×512]            （创新 ②，Stage 2 的输出形态）
         │
         ▼
Stage 4  Cross-Scene Interaction          （创新 ③）
         │  Enhanced Scene Tokens + Cross-Attention Score
         ▼
Stage 5  Projector [64×512 → 64×D_llm]  （创新 ④）
         │
         ▼
Stage 6  Frozen Foundation Model          （Qwen / InternVL / Llama）
         │  Reason / Confidence / Matched Objects
         ▼
Stage 7  Loop Decision                    （Graph Score + MLLM Confidence + Cross-Attn Score）
```

### 1.2 四代创新对照

| 创新 | Stage | 模块 | 核心思想 |
|------|-------|------|----------|
| ① Graph Encoder | 2 | `scene_graph_encoder.py` | 图 → **Scene Representation**（非 classification head） |
| ② Scene Token Learning | 3 | 同上（输出形态） | 输出 **64×512 tokens**，不是 1×768 embedding |
| ③ Cross-Scene Interaction | 4 | `cross_scene_interaction.py` | Token↔Token Cross-Attention，学 object-level 空间关系 |
| ④ Projector | 5 | `scene_token_projector.py` | Scene Tokens → MLLM token 空间 |

Stage 0/1 一句话带过；Stage 6 冻结 MLLM；Stage 7 多信号融合，**不由 LLM 单独决策**。

### 1.3 实现优先级

| 阶段 | 内容 | 优先级 | 是否含 MLLM |
|------|------|--------|-------------|
| **Phase A** | Stage 0–4：Perception → Graph → Encoder → Cross-Interaction | **P0** | 否 |
| **Phase B** | Stage 5–6：Projector + Frozen MLLM | P1 | 是 |
| **Phase C** | Stage 7：Decision Fusion + 全链路评估 | P1 | 是 |

### 1.4 全局默认超参

| 参数 | 默认值 | Config Key |
|------|--------|------------|
| Scene token 数量 | 64 | `encoder.num_scene_tokens` |
| Scene token 维度 | 512 | `encoder.hidden_dim` |
| 最大节点数 | 64 | `encoder.max_nodes` |
| 最大边数 | 256 | `encoder.max_edges` |
| Cross-interaction layers | 2 | `cross_interaction.num_layers` |
| MLLM hidden dim（示例 Qwen2.5-VL-7B） | 3584 | `foundation_model.hidden_size` |
| MLLM hidden dim（通用占位） | 4096 | `projector.output_dim`（按所选 MLLM 覆盖） |
| Coarse retrieval Top-K | 50 | `retrieval.top_k` |
| Positive GT 距离阈值 | 10 m | `eval.positive_distance_m` |
| Exclusion window | 50 frames | `eval.exclusion_window` |

---

## 第 2 章：Stage 0 — Perception（复用，非创新）

**一句话**：从 RGB / Depth / Point Cloud 提取 open-world 物体级感知结果，完全复用现有方法，**不是本文创新点**。

### 2.1 输入

| 模态 | 说明 |
|------|------|
| RGB | 相机图像 |
| Depth | 深度图（或由 LiDAR / 传感器融合得到） |
| Point Cloud | 3D 点云（如 KITTI velodyne） |

### 2.2 推荐工具链（可替换）

| 模块 | 示例 | 输出 |
|------|------|------|
| 开放词汇检测 | GroundingDINO | 2D boxes + text prompts |
| 分割 | SAM2 | instance masks |
| 3D 实例 | Open3DIS | 3D boxes + semantic labels |

### 2.3 输出（供 Stage 1 使用）

- Objects
- Masks
- 3D Boxes
- Semantic Labels

### 2.4 实现说明

| 项 | 规格 |
|---|---|
| 文件 | `src/perception/open_world_pipeline.py` |
| 模式 | **推理冻结**，预计算缓存 |
| 缓存 | `cache/perception/{seq_id}/{frame:06d}/` |

> 旧版文档中的 OneFormer + DINOv2 crop 方案可作为 fallback baseline，默认以 GroundingDINO + SAM2 + Open3DIS 为准。

---

## 第 3 章：Stage 1 — Scene Graph（数据结构，非创新）

**一句话**：Objects + 3D + 语义 → 图结构；Graph 只是数据结构。

**Data Contract（强制）** → [`specs/GRAPH_SCHEMA.md`](../specs/GRAPH_SCHEMA.md)  
**如何生成** → [`specs/GRAPH_BUILDER_SPEC.md`](../specs/GRAPH_BUILDER_SPEC.md)  
**如何加载** → [`specs/DATA_SPEC.md`](../specs/DATA_SPEC.md)

---

## 第 4 章：Stage 2 — Graph Encoder（创新 ①）

**一句话**：Scene Graph → Scene Tokens `[B, 64, 512]` + 可选 `global_embedding` `[B, 512]`。

```
SceneGraphBatch → NodeEncoder → EdgeEncoder → PyG TransformerConv×6 → AttentionPooling → LayerNorm
```

- Graph backbone：**PyG `TransformerConv`**（v1 禁止自写 attention）
- EdgeEncoder v1：仅 `direction + relative_pos + distance`
- 输出：`{"scene_tokens", "global_embedding"}`

**完整逐层规格** → [`specs/GRAPH_ENCODER_SPEC.md`](../specs/GRAPH_ENCODER_SPEC.md)

---

## 第 5 章：Stage 3 — Scene Token Learning（创新 ②）

Stage 3 不是独立网络模块，而是 **Stage 2 的输出语义重新定义**：

| 旧设计（废弃） | 新设计 |
|----------------|--------|
| Graph Encoder → 1×768 **Embedding** | Graph Encoder → **64×512 Scene Tokens** |
| Query/Candidate 各自 embedding → Cosine | 两场景 **Token 集合** → Cross-Attention |
| 全局压缩 | **保留局部空间语义** |

### 5.1 为什么是 Token 而不是 Vector

Foundation Model（Qwen / InternVL / Llama）的输入接口是 **token 序列**。64 个 512 维 token 比 1 个 768 维向量：

1. 保留更多局部结构（桌子区域、窗户区域、走廊方向…）
2. 与 MLLM 的 soft-prompt / cross-attn 注入方式天然对齐
3. 支持 Stage 4 的 object-level cross-scene 交互

### 5.2 训练目标

- 主任务：**Representation Learning**（对比学习 / 匹配学习）
- 非主任务：node classification、scene classification

---

## 第 6 章：Stage 4 — Cross-Scene Interaction（创新 ③）

### 6.1 设计动机（相对旧版 Matcher 的改动）

**废弃方案**：

```
Query  → Embedding ──┐
                     ├─ Cosine Similarity  （太弱）
Candidate → Embedding ──┘
```

**新方案**：

```
Scene Tokens A  ──→  Cross-Attention  ←──  Scene Tokens B
                         │
                         ▼
              Enhanced Scene Tokens A', B'
              Cross-Attention Score
```

直接在 **token 集合** 之间做 cross-attention，学习 object-level / region-level 空间对应关系。

### 6.2 网络结构

```mermaid
flowchart LR
    QA["Query Tokens B,64,512"] --> CA1[CrossAttnLayer x L]
    CB["Candidate Tokens B,64,512"] --> CA1
    CA1 --> EA["Enhanced Query Tokens"]
    CA1 --> EB["Enhanced Candidate Tokens"]
    EA --> SC[ScoreHead]
    EB --> SC
    SC --> S["cross_attn_score B,1"]
```

```python
class CrossSceneInteraction(nn.Module):
    """
    Bidirectional cross-attention between two scenes' token sets.
    """
    def forward(
        self,
        query_tokens: Tensor,       # [B, 64, 512]
        candidate_tokens: Tensor,   # [B, 64, 512]
    ) -> dict:
        """
        Returns:
          enhanced_query_tokens:   [B, 64, 512]
          enhanced_candidate_tokens: [B, 64, 512]
          cross_attention_score:   [B, 1]   # sigmoid → probability
        """
        ...
```

### 6.3 CrossAttentionBlock

```python
class CrossAttentionBlock(nn.Module):
    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        # query attends to context; residual + FFN
        ...
```

| 参数 | 默认值 | Config Key |
|------|--------|------------|
| Layers | 2 | `cross_interaction.num_layers` |
| Heads | 8 | `cross_interaction.num_heads` |
| Hidden dim | 512 | `cross_interaction.hidden_dim` |
| 对称性 | 双向 cross-attn | — |

### 6.4 模块信息

| 项 | 规格 |
|---|---|
| 文件 | `src/models/cross_scene_interaction.py` |
| 替代 | 旧版 `scene_matcher.py`（已废弃） |

### 6.5 Phase A 推理路径（无 MLLM）

```
Query RGB ──► DINOv2 ──► FAISS Top-50          （粗检索，可选）
     │
     └─► Scene Graph ──► Graph Encoder ──► Scene Tokens [64, 512]
                                                   │
                     For each candidate ◄──────────┘
                              Cross-Scene Interaction
                              → cross_attn_score + enhanced tokens
                              → Rerank Top-50 → Top-1
```

---

## 第 7 章：Stage 5 — Projector（创新 ④）

将 Scene Tokens 映射到 Foundation Model 的 token 嵌入空间。

```
Scene Tokens [64, 512]
        │
        ▼  MLP（默认）或 Q-Former（后续）
MLLM Tokens [64, D_llm]
```

| 项 | 规格 |
|---|---|
| 文件 | `src/models/scene_token_projector.py` |
| 输入 | `[B, 64, 512]` |
| 输出 | `[B, 64, D_llm]`（Qwen-7B: 3584；通用占位 4096） |

```python
class SceneTokenProjector(nn.Module):
    def forward(self, scene_tokens: Tensor) -> Tensor:
        """[B, 64, 512] → [B, 64, output_dim]"""
        ...
```

| 参数 | 默认值 | Config Key |
|------|--------|------------|
| type | mlp | `projector.type` |
| input_dim | 512 | `projector.input_dim` |
| intermediate_dim | 2048 | `projector.intermediate_dim` |
| output_dim | 4096 | `projector.output_dim`（按 MLLM 覆盖） |

---

## 第 8 章：Stage 6 — Foundation Model（冻结）

### 8.1 支持的 MLLM（示例）

| 模型 | hidden_size | 说明 |
|------|-------------|------|
| Qwen2.5-VL-7B | 3584 | 默认 |
| InternVL2 | 按 checkpoint | 需调整 `projector.output_dim` |
| Llama-3.x | 4096 | 需调整 projector |

### 8.2 输入格式

```
[system_prompt]
[query_scene_tokens × 64]      ← projected MLLM tokens，非文本
[candidate_scene_tokens × 64]
[question_text]
```

**Prompt 示例**：

```
Query Scene: <query_scene_tokens>
Candidate Scene: <candidate_scene_tokens>

Question: Are these two scenes captured at the same place? Explain.
```

`<query_scene_tokens>` 在 **embedding 层**替换为 64 个 projected tokens，不是字符串 placeholder。

### 8.3 输出（结构化 JSON）

```json
{
  "match": "yes",
  "confidence": 0.87,
  "reason": "Both scenes share a pole on the left and similar building layout.",
  "matched_objects": ["pole", "building"]
}
```

### 8.4 模块信息

| 项 | 规格 |
|---|---|
| 文件 | `src/models/foundation_model_wrapper.py` |
| 训练 | **默认冻结**；可选 LoRA（P1） |
| 旧文件名 | `qwen_wrapper.py` → 泛化为 `foundation_model_wrapper.py` |

---

## 第 9 章：Stage 7 — Final Decision（融合，非 LLM 独断）

**关键原则**：回环判定 **不由 LLM 单独决定**，而是多信号融合。

### 9.1 融合信号

| 信号 | 来源 | 说明 |
|------|------|------|
| `graph_score` | Cross-Scene Interaction / 可选 handcrafted baseline | 几何+语义匹配分数 |
| `mllm_confidence` | Stage 6 JSON 输出 | MLLM 自报置信度 |
| `cross_attention_score` | Stage 4 ScoreHead | Token-level 交互分数 |

### 9.2 融合公式（默认）

```python
final_score = (
    w_graph   * graph_score
  + w_cross   * cross_attention_score
  + w_mllm    * mllm_confidence
)
# 默认权重: w_graph=0.3, w_cross=0.4, w_mllm=0.3（val set grid search）
loop_detected = final_score >= tau_loop  # default tau_loop=0.5
```

### 9.3 模块信息

| 项 | 规格 |
|---|---|
| 文件 | `src/decision/fusion.py` |
| Config | `decision.fusion_weights`, `decision.loop_threshold` |

```python
@dataclass
class LoopDecision:
    loop_detected: bool
    final_score: float
    graph_score: float
    cross_attention_score: float
    mllm_confidence: float
    reason: str
    matched_objects: list[str]
```

---

## 第 10 章：训练策略与 Loss

### 10.1 Phase A — Encoder + Cross-Interaction（P0）

**联合端到端训练** Stage 2 + Stage 4：

```python
q_tokens = encoder(query_graph)           # [B, 64, 512]
c_tokens = encoder(candidate_graph)     # [B, 64, 512]
out      = cross_interaction(q_tokens, c_tokens)
score    = out["cross_attention_score"] # [B, 1]
loss     = criterion(score, labels)
```

| Loss | 说明 | Config |
|------|------|--------|
| `L_bce` | BCEWithLogits on cross_attention_score | 主 loss |
| `L_contrast` | InfoNCE / in-batch contrastive on enhanced tokens | 可选，`train.contrast_weight=0.5` |
| `L_repr` | Contrastive on scene tokens（Stage 2 表示学习） | 可选 |

```python
L = L_bce + λ_contrast * L_contrast + λ_repr * L_repr
```

### 10.2 Phase B — Projector（P1）

| 冻结 | 训练 |
|------|------|
| Encoder, Cross-Interaction, MLLM | Projector |

```python
L = L_contrast + 0.2 * L_match   # L_match: BCE on MLLM match field
```

### 10.3 Phase C — LoRA（P1，可选）

| 冻结 | 训练 |
|------|------|
| Encoder, Cross-Interaction base | Projector + MLLM LoRA |

```python
L = L_contrast + L_instruction + 0.5 * L_reason
```

### 10.4 Pair 构造

| 类型 | 条件 | Label |
|------|------|-------|
| Positive | 同 sequence，pose ≤ 10 m，\|i-j\| > 50 | 1 |
| Random Negative | pose > 10 m | 0 |
| Hard Negative | Top-50 中非 positive | 0 |

---

## 第 11 章：数据、评估与目录结构

### 11.1 数据集

- 主数据集：KITTI Odometry
- 训练：seq 00（80%）
- 验证：seq 00（20%）或 seq 05

### 11.2 主指标

| 指标 | 说明 |
|------|------|
| Recall@K (coarse) | DINOv2 Top-K 含 GT |
| Recall@K (reranked) | Cross-Interaction rerank 后 **主指标** |
| Precision@1 | Top-1 融合决策准确率 |
| AUC | cross_attention_score ROC |

### 11.3 Baseline 对比

| Method | 描述 |
|--------|------|
| Coarse only | DINOv2 Top-1 |
| Handcrafted graph cosine | 786-d baseline |
| Embedding + Cosine（废弃对照） | 单向量 + cosine |
| **Ours Phase A** | Scene Tokens + Cross-Interaction |
| **Ours Full** | + Projector + MLLM + Fusion |

### 11.4 目录结构

```
LoopClosure-MLLM/
├── configs/
│   ├── train_representation.yaml    # Phase A: Stage 2–4
│   └── train_mllm.yaml              # Phase B–C: Stage 5–6
├── docs/
│   └── DESIGN_SCENE_TOKENS.md
├── src/
│   ├── perception/
│   │   └── open_world_pipeline.py   # Stage 0
│   ├── scene_graph/
│   │   ├── builder.py               # Stage 1
│   │   └── schema.py
│   ├── retrieval/
│   │   └── dinov2_index.py          # 粗检索（可选）
│   ├── models/
│   │   ├── scene_graph_encoder.py   # Stage 2
│   │   ├── cross_scene_interaction.py  # Stage 4
│   │   ├── scene_token_projector.py # Stage 5
│   │   ├── foundation_model_wrapper.py  # Stage 6
│   │   └── handcrafted_baseline.py
│   ├── decision/
│   │   └── fusion.py                # Stage 7
│   ├── data/
│   │   ├── kitti_dataset.py
│   │   ├── pair_dataset.py
│   │   └── scene_graph_batch.py
│   ├── train/
│   │   ├── train_representation.py  # Phase A
│   │   ├── train_projector.py
│   │   └── train_lora.py
│   └── eval/
│       └── recall_eval.py
├── scripts/
│   ├── build_perception_cache.py
│   ├── build_scene_graphs.py
│   ├── build_global_index.py
│   ├── build_pair_dataset.py
│   └── run_inference.py
├── cache/
│   ├── perception/
│   ├── scene_graphs/
│   └── global_embeddings/
└── checkpoints/
```

---

## 第 12 章：Codex 实现 Checklist

### Sprint 1 — Stage 0–1 数据（P0）

- [ ] `src/perception/open_world_pipeline.py` — GroundingDINO + SAM2 + Open3DIS 缓存
- [ ] `src/scene_graph/schema.py` — 新 node/edge schema
- [ ] `src/scene_graph/builder.py` — Stage 1 构图
- [ ] `scripts/build_perception_cache.py`
- [ ] `scripts/build_scene_graphs.py`

### Sprint 2 — Stage 2–4 模型（P0）

- [ ] `src/data/scene_graph_batch.py`
- [ ] `src/models/scene_graph_encoder.py` — 输出 `[B, 64, 512]`
- [ ] `src/models/cross_scene_interaction.py` — enhanced tokens + score
- [ ] `tests/test_scene_graph_encoder.py`
- [ ] `tests/test_cross_scene_interaction.py`

### Sprint 3 — Phase A 训练 + 评估（P0）

- [ ] `src/data/pair_dataset.py`
- [ ] `src/train/train_representation.py`
- [ ] `configs/train_representation.yaml`
- [ ] `src/eval/recall_eval.py`
- [ ] `scripts/run_inference.py`

### Sprint 4 — Stage 5–7 MLLM 链路（P1）

- [ ] `src/models/scene_token_projector.py`
- [ ] `src/models/foundation_model_wrapper.py`
- [ ] `src/decision/fusion.py`
- [ ] `src/train/train_projector.py` / `train_lora.py`
- [ ] `configs/train_mllm.yaml`

---

## 附录

### 附录 A：Direction 离散化

```python
def get_direction(dx: float, dz: float, threshold: float = 1.0) -> str:
    # KITTI: x=right, z=forward
    ...
# Vocab: <pad>, overlap, left, right, front, behind,
#        left_front, left_behind, right_front, right_behind
```

### 附录 B：SceneGraphBatch

```python
@dataclass
class SceneGraphBatch:
    node_features: Tensor    # [B, N_max, D_node]
    node_mask: Tensor        # [B, N_max]
    edge_index: Tensor       # [B, 2, E_max]
    edge_mask: Tensor        # [B, E_max]
    direction_ids: Tensor    # [B, E_max]
    relative_pos: Tensor     # [B, E_max, 3]
    distance: Tensor         # [B, E_max, 1]
    support: Tensor          # [B, E_max, 1]  (optional)
    overlap: Tensor          # [B, E_max, 1]  (optional)
```

### 附录 C：与 v1.0 设计差异

| 维度 | v1.0 | v2.0（本文） |
|------|------|-------------|
| 项目定位 | Loop Closure + Scene Tokens | **Scene Representation Learning for Foundation Models** |
| Perception | OneFormer + DINOv2 | **GroundingDINO + SAM2 + Open3DIS**（复用） |
| Encoder 输出 | Scene Tokens（已有） | 强调 **非 Embedding**，Scene Representation |
| 场景匹配 | SceneMatcher（cross-attn → score） | **CrossSceneInteraction**（enhanced tokens + score） |
| 废弃 | — | Query/Candidate **Embedding + Cosine** |
| MLLM | Qwen only | **Foundation Model** 泛化接口 |
| 最终决策 | Matcher score / LLM | **Graph + Cross-Attn + MLLM 融合** |
| 模块命名 | `scene_matcher.py` | `cross_scene_interaction.py` |

### 附录 D：参数量估算

| 模块 | 参数量 |
|------|--------|
| SceneGraphEncoder | ~13M |
| CrossSceneInteraction | ~5M |
| SceneTokenProjector | ~9M（512→2048→4096） |
| Foundation Model | ~7B（frozen） |

---

*文档结束。请按 Sprint 1 → 2 → 3 → 4 顺序实现；Phase A（Stage 2–4）跑通后再进入 MLLM 链路。*
