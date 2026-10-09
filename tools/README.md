# tools/ — 本地自测闭环（阶段 0）

官方只提供 schema 校验（`validate.py`），**不提供精度评分器**。本目录补齐"能打分的标尺"，
让每次改动都能立刻看到 F1 / IDF1 的变化——这是后续所有迭代的前提。

## 文件

| 文件 | 作用 |
|---|---|
| `pp_eval.py` | 乒乓球落点：分 0°/45°/90° 的 P/R/F1 + 算法效果分（0~75） |
| `bb_eval.py` | 篮球球员跟踪：IDF1 / MOTA / IDSW + 算法效果分（0~75） |
| `selftest.sh` | 一条龙：跑方案 → 输出校验 → 精度评分 |

## 放到哪里

放在工程根（容器内 `/participant/tools/`）即可。**不要**放进任何任务的
`core/`、`run.py`、`validate.py`、`scripts/` 里——那些受完整性校验保护。
`tools/` 是新增目录，不影响 `integrity.py --verify`。

```bash
# 平台/容器内，把 tools 放到 /participant 下
cp -r tools /participant/tools
```

## 用法

```bash
cd /participant

# 方式一：一条龙（跑参考实现 + 评分），需要 GPU
DECODER=gpu bash tools/selftest.sh pingpang
DECODER=gpu bash tools/selftest.sh both        # 两任务都跑

# 方式二：只对已有 predictions.jsonl 打分（不需要 GPU）
python3 tools/pp_eval.py \
    --pred  out_selftest/pingpang/predictions.jsonl \
    --manifest pingpang/public_data/manifest.json \
    --gt   pingpang/public_data/gt_public.jsonl

python3 tools/bb_eval.py \
    --pred  out_selftest/basketball/predictions.jsonl \
    --manifest basketball/public_data/manifest.json \
    --gt   basketball/public_data/gt_public.jsonl
```

加 `--json` 得到机器可读结果，便于脚本化对比实验。

## 评分口径（与官方对齐的要点）

乒乓球（`pp_eval.py`）：
- 帧号容错 ±1、位置 50px，一对一最大匹配（Hungarian）
- `valid=false` 干扰点：命中不计 TP、也不计 FP；漏检不计 FN
- 效果分 = `F1_0°×25 + F1_45°×25 + F1_90°×25`

篮球（`bb_eval.py`）：
- 帧内 IoU≥0.5 + Hungarian → TP；无 GT 帧的全部预测计 FP
- 每帧上限 15，超出部分计 FP（`--cap` 可调）
- 默认按工程注释口径（GT 有框帧的未匹配预测不计 FP）；加 `--fp-strict`
  切换为标准 MOTA 口径
- 效果分 = `(0.6×IDF1 + 0.4×MOTA)×75`

> 官方评分脚本未公开，本器为**等价近似**。标定方法：用 GT 当作预测喂进去应得满分
> （见下），若长期与官方分有系统性偏差，再据提交反馈微调口径。

## 基线自检（验证评分器可用）

```bash
# 用 GT 自身当预测，两个评分器都应输出满分（F1=1 / IDF1=1, MOTA=1）
python3 -c "import json;[print(json.dumps({'video_id':r['video_id'],'frame_id':r['frame_id'],'x':r['x'],'y':r['y']},ensure_ascii=False)) for r in map(json.loads,open('pingpang/public_data/gt_public.jsonl',encoding='utf-8'))]" > /tmp/pp_gt_as_pred.jsonl
python3 tools/pp_eval.py --pred /tmp/pp_gt_as_pred.jsonl \
    --manifest pingpang/public_data/manifest.json --gt pingpang/public_data/gt_public.jsonl
```

记录参考实现基线（预期乒乓球 F1≈0.60、篮球 IDF1≈0.34 / MOTA≈0.53）作为对照。
