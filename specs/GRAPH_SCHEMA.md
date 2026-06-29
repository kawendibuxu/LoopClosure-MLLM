# Graph Schema — Data Contract

> **地位**：整个项目 **唯一的数据协议（Data Contract）**  
> **规则**：任何模块 **不得绕过** 本 Schema；不得私自增删字段或改类型  
> **版本**：v1.0  
> **下游 Spec**：[`GRAPH_BUILDER_SPEC.md`](GRAPH_BUILDER_SPEC.md)、[`DATA_SPEC.md`](DATA_SPEC.md)

---

## 1. 总则

```
所有 Scene Graph 必须且只能存为符合本 Schema 的 JSON 文件。
Graph Builder  → 写入
Dataset/Collate → 读取
Graph Encoder   → 间接消费（经 SceneGraphBatch）
```

**禁止**：

- 在 JSON 里把 `feature` 维度写死为 768（维度由 `feature_dim` 声明）
- 用 one-hot 表达 label（改用 `label_id` + Encoder Embedding）
- Pair 文件里存 JSON 绝对路径（只存 `sequence_id` + `frame_id`）
- v1 使用 `support` / `overlap` 边字段

**维度与模型解耦原则**：

| 概念 | Schema | Config / 代码 |
|------|--------|---------------|
| feature 向量长度 | `feature` 为 `float[]`，长度 = `feature_dim` | `feature.model` → DINOv2=768, DINOv2-L=1024, SigLIP=1152 |
| label 语义 | `label_id` int + 可选 `label` str | Encoder `nn.Embedding`，维数固定 |

换特征提取器 **只改 Config**，**不改 Schema 字段名**。

---

## 2. 顶层结构 — `SceneGraph`

```
SceneGraph
├── schema_version      str
├── sequence_id         str
├── frame_id            int
├── feature_dim         int          ← 本帧 feature 向量长度（与 Config 一致）
├── timestamp           float | null
├── pose                Pose
├── nodes[]             Node
└── edges[]             Edge
```

### 2.1 顶层字段说明

| 字段 | 类型 | 必填 | 谁生成 | 谁使用 | 说明 |
|------|------|------|--------|--------|------|
| `schema_version` | string | ✓ | Builder | Dataset | `"1.0"` |
| `sequence_id` | string | ✓ | Builder | Dataset, Pair, Eval | 如 `"00"` |
| `frame_id` | int | ✓ | Builder | Dataset, Pair, Eval | ≥ 0，与文件名一致 |
| `feature_dim` | int | ✓ | Builder | Dataset, Encoder | 本图所有 node 的 `feature.length`；v1 默认 **768** |
| `timestamp` | float \| null | ✓ | Builder | Eval | 秒；无则 `null` |
| `pose` | object | ✓ | Builder | Pair 构造, Eval | 见 §2.2 |
| `nodes` | array | ✓ | Builder | Dataset → Encoder | 可为 `[]` |
| `edges` | array | ✓ | Builder | Dataset → Encoder | 可为 `[]` |

### 2.2 `Pose`

| 字段 | 类型 | 说明 |
|------|------|------|
| `translation` | `[tx, ty, tz]` | 平移（米） |
| `rotation` | `[qw, qx, qy, qz]` | 单位四元数 |

---

## 3. 节点 — `Node`

```json
{
  "id": 0,
  "label_id": 42,
  "label": "chair",
  "score": 0.91,
  "bbox2d": [120.5, 80.0, 280.0, 420.0],
  "mask_path": "masks/000123/000.png",
  "center3d": [1.02, 0.45, 3.21],
  "size3d": [0.55, 0.82, 0.48],
  "feature": [0.012, -0.034, "... len = feature_dim ..."]
}
```

### 3.1 字段说明

| 字段 | 类型 | 必填 | Builder | Encoder | Interaction | 说明 |
|------|------|------|:-------:|:-------:|:-------------:|------|
| `id` | int | ✓ | ✓ | ✓ | ✓ | 图内唯一，0..N-1 |
| `label_id` | int | ✓ | ✓ | ✓ | ✓ | **整数 ID** → Encoder `Embedding`；0 = pad |
| `label` | string | ✓ | ✓ | × | ✓ | 人类可读类名（开放词汇）；**不进 one-hot** |
| `score` | float | ✓ | ✓ | ✓ | × | 检测置信度 `[0,1]` |
| `bbox2d` | float×4 | ✓ | ✓ | × | × | 像素框；Builder / 可视化 |
| `mask_path` | string | ✓ | ✓ | × | × | 相对 mask PNG 路径 |
| `center3d` | float×3 | ✓ | ✓ | ✓ | ✓ | 相机系 3D 中心（米） |
| `size3d` | float×3 | ✓ | ✓ | ✓ | ✓ | 3D AABB 尺寸（米） |
| `feature` | float[] | ✓ | ✓ | ✓ | ✓ | 视觉特征；**len = 顶层 `feature_dim`** |

**为何 `label_id` 而非 one-hot**：

- 开放词汇（chair, cabinet, desk…）类别数无限增长
- one-hot 维数随类别膨胀；**Embedding 维数固定**（如 128），由 Config 控制
- `label` 字符串保留供 debug / MLLM / 可视化；Encoder 只读 `label_id`

**`label_id` 分配**（Builder + 全局 registry，见 BUILDER_SPEC）：

- `0`：padding / 无效 node（仅 Batch padding 使用，不写入 JSON node）
- `1..K`：开放词汇 registry 中的稳定整数 ID
- 新类首次出现时 registry 分配新 ID

### 3.2 约束

- `nodes.length` ≤ 64
- **`len(node.feature) == graph.feature_dim`**（校验必须检查）
- `id` 连续：`0 .. len(nodes)-1`
- 动态类不写入 JSON

---

## 4. 边 — `Edge`

```json
{
  "src": 0,
  "dst": 1,
  "direction": "left_of",
  "dx": -1.05,
  "dy": -0.12,
  "dz": 0.88,
  "distance": 1.32
}
```

| 字段 | 类型 | 必填 | Builder | Encoder | Interaction |
|------|------|------|:-------:|:-------:|:-------------:|
| `src` | int | ✓ | ✓ | ✓ | ✓ |
| `dst` | int | ✓ | ✓ | ✓ | ✓ |
| `direction` | string | ✓ | ✓ | ✓ | ✓ |
| `dx`, `dy`, `dz` | float | ✓ | ✓ | ✓ | ✓ |
| `distance` | float | ✓ | ✓ | ✓ | ✓ |

### 4.1 `direction` 枚举（v1）

`overlap` | `left_of` | `right_of` | `front_of` | `behind`

> v1 **不含** `support` / `overlap` 边字段 → v2。

---

## 5. 完整 JSON 示例

```json
{
  "schema_version": "1.0",
  "sequence_id": "00",
  "frame_id": 123,
  "feature_dim": 768,
  "timestamp": null,
  "pose": {
    "translation": [128.4, 0.0, 45.2],
    "rotation": [0.998, 0.01, 0.02, 0.05]
  },
  "nodes": [
    {
      "id": 0,
      "label_id": 11,
      "label": "chair",
      "score": 0.91,
      "bbox2d": [120.5, 80.0, 280.0, 420.0],
      "mask_path": "masks/000123/000.png",
      "center3d": [1.02, 0.45, 3.21],
      "size3d": [0.55, 0.82, 0.48],
      "feature": [0.012, -0.034]
    }
  ],
  "edges": [
    {
      "src": 0,
      "dst": 1,
      "direction": "right_of",
      "dx": -0.87,
      "dy": 0.07,
      "dz": -0.41,
      "distance": 0.96
    }
  ]
}
```

> 示例 `feature` 截断；实际 **`len(feature) == feature_dim`**。

---

## 6. 文件存储规范

```
cache/scene_graphs/
└── {sequence_id}/
    ├── 000000.json
    ├── 000001.json
    ├── label_registry.json      ← 全局 label 字符串 ↔ label_id 映射
    └── masks/{frame_id:06d}/{node_id:03d}.png
```

| 规则 | 值 |
|------|-----|
| JSON 文件名 | `{frame_id:06d}.json` |
| 路径解析 | `{scene_graph_root}/{sequence_id}/{frame_id:06d}.json`（由 Config 提供 root） |

**Builder is replaceable** — 换 GroundingDINO / Open3DIS / YOLO-World 实现，**输出 Schema 不变**（见 BUILDER_SPEC §2）。

---

## 7. JSON Schema 校验

校验项：

- `feature_dim` 存在且 > 0
- 每个 node：`len(feature) == feature_dim`
- `label_id >= 1`（JSON 内有效 node）
- `nodes[].id` 连续；`edges` 引用合法
- `direction` ∈ v1 枚举

---

## 8. v2 预留

| 字段 | 说明 |
|------|------|
| Edge.`support` / `overlap` | 关系扩展 |
| Edge.`relative_pose` | 6-DoF |

---

## 9. Spec 依赖

```
GRAPH_SCHEMA.md  →  GRAPH_BUILDER_SPEC.md  →  DATA_SPEC.md  →  GRAPH_ENCODER_SPEC.md
```

---

*End of Graph Schema — v1.0*
