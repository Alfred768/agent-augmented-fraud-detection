# Qwen3.5-4B 欺诈审核 Prompt 实验复盘

> 记录日期：2026-12-07  
> 当前阶段：Validation prompt engineering，尚未进入可信的 fine-tuning 对比  
> 主要 Notebook：`notebooks/03_prompt_engineering.ipynb`  
> 模型：`Qwen/Qwen3.5-4B`，每次 inference 固定 Hugging Face commit revision  
> 数据：IEEE-CIS/Vesta 匿名真实电商交易数据

## 1. 这份记录要回答什么

这不是一份只保留最终分数的实验日志。它重点记录：

1. 当时为什么提出某个假设；
2. 用什么证据验证或推翻它；
3. 哪些问题已经通过代码或实验解决；
4. 哪些问题只是完成了诊断、尚未解决；
5. 下一次实验应该怎样避免重复踩坑；
6. 面试时如何解释一次结果不理想但方法论正确的实验。

最重要的原则是：**负结果不是作废的实验。只要数据、模型、prompt、parser、阈值和 cohort 被固定，并且结论没有越过证据边界，它就是有效的诊断证据。**

## 2. 实验目标与边界

### 2.1 研究问题

本项目不是要求 100% 复刻 Coinbase 的私有结果。Coinbase 公布了架构方向和部分结果，但没有公开完整数据、特征、router、prompt、reward、采样权重和评估实现。

本项目选择 Qwen3.5-4B，而不是 Coinbase 文章中的 9B，目的是研究：

> 在 IEEE-CIS 公共数据、冻结的传统欺诈模型和选择性 review cohort 上，4B Qwen 是否可以利用交易上下文，为 upstream-only 系统增加满足成本约束的欺诈召回。

因此，4B 与 9B 的差异是实验变量，不是“复刻失败”。任何结果都只能解释本项目的公开数据任务，不能直接声称复现 Coinbase 私有指标。

### 2.2 系统边界

```text
IEEE-CIS 原始匿名字段
        |
        v
传统表格模型（使用 V/C/D/card/address 等特征）
        |
        v
upstream_score + deterministic router
  | allow       | review        | block
  |             v               |
  |       Qwen3.5-4B             |
  |       RISK_LEVEL: 1..5       |
  +------ deterministic policy --+
                |
                v
          最终 allow / block
```

最终支付动作由应用策略决定，不由 LLM 直接执行。上游 block 不能被 Qwen 撤销；Qwen 只能对 review cohort 增加 block。

### 2.3 Validation promotion gates

当前项目门槛是项目自行声明的，不是 Coinbase 门槛：

- primary metric：dollar-weighted recall；
- 相对 upstream-only 至少增加 0.01；
- F1 不允许低于 upstream-only；
- legitimate-value decline rate 不超过 1%；
- parse success rate 至少 99.5%；
- mean prompt tokens 不超过 7,000；
- Level 5 才映射为自动拒绝。

## 3. 时间线：从基础设施到 V3 诊断

| 日期 | 提交/阶段 | 当时的问题与决策 | 结果 |
|---|---|---|---|
| 2026-11-30 | `7bcc10a` | 从模拟数据切换到 IEEE-CIS/Vesta，避免用合成数据证明真实业务效果 | 主实验开始使用匿名真实交易数据 |
| 2026-12-01 | 多模型与特征提交 | 扩展传统模型候选与 IEEE-CIS source-native 特征，处理传统模型内存问题 | upstream 模型能够使用匿名 V/C/D 等表格信号 |
| 2026-12-02 | `be9496d` | router 需要同时满足总体和分时段 review capacity，避免只在总体平均上合格 | 增加 validation 前后半段的最大 review-rate 约束与测试 |
| 2026-12-02 | `2c056d3` | prompt history 可能包含同一时间戳事件；匿名地区/货币值超出原服务 schema | 只保留严格早于当前事件的 history；放宽匿名 proxy schema |
| 2026-12-02 | `e846181` | 明确实验区别于 9B 配置 | Notebook 03 切换并固定为 Qwen3.5-4B |
| 2026-12-03 | `43ccbd9` | 需要可恢复、可审计的完整 inference | evaluator 增加 checkpoint、hash、revision 和输出诊断 |
| 2026-12-03 | `8764830` | 一个 Colab runtime 顺序跑多个 17,474-row variant 太慢且容易中断 | 每个 variant 使用独立 worker Notebook，可并行运行 |
| 2026-12-03 | `5fb02ac` | prompt 可能超过默认 8,192 tokens，不能静默截断 | inference 使用 16,384 token 硬上限并显式失败；绝不静默 truncation |
| 2026-12-06 | `d08d849` | Section 6 报 `KeyError: is_fraud` | validation 评分阶段从 canonical data 合并标签；模型可见 predictions 继续保持 label-free |
| 2026-12-06 | V0–V2 完成 | 所有 prompt 都未通过 1% legitimate-value decline gate | 证明格式不是问题，主要问题是排序和动作阈值 |
| 2026-12-06 | `26e46ea` / V3 | 假设旧 prompt 缺少 upstream 特征信号且人工 examples 与真实域不匹配 | 新增 upstream score、matured train-OOF calibration、Level-5-only block |
| 2026-12-07 | V3 完成 | V3 排序稍好，但误伤显著扩大 | 定位到 few-shot calibration 和 LLM 数值决策职责问题，而不是数据无信号 |

## 4. 已遇到的问题、当时的思考与处理状态

### 4.1 Section 6：`KeyError: 'is_fraud'`

**现象**

`evaluate_policy()` 读取 `decisions["is_fraud"]` 时失败。

**当时为什么会发生**

`review_predictions.parquet` 被故意设计为模型可见、label-free 的 artifact。这样可以防止 prompt 构建或 inference 意外看到 fraud label。但 Section 6 直接把这个 label-free population 交给 evaluator，评分层自然缺少 `is_fraud`。

**错误的修复方向**

把 `is_fraud` 重新放回 predictions 会破坏 label boundary，让标签可能进入 prompt 或下游 artifact。

**实际解决方案**

只在 validation 输出已经冻结以后，从 canonical dataset 读取 `transaction_id` 和 `is_fraud`，执行一对一 merge，并检查缺失标签。模型输入仍保持 label-free。

**状态：已解决。**

**面试要点**

这不是普通的“漏了一列”，而是训练/推理数据与 evaluator truth 的权限边界问题。正确修复必须保持 label isolation。

### 4.2 重新打开 Colab 后变量和函数消失

**现象**

Notebook 文件仍在，但 Python runtime 中的 imports、路径、manifest、`population`、`outputs` 等变量全部丢失。

**原因**

Colab runtime 是临时进程；Google Drive artifact 是持久化存储。两者生命周期不同。

**解决方案**

- 新 runtime 不能只执行 Section 6；必须从顶部重新运行 bootstrap、imports、路径和 manifest cells。
- 已存在的 Parquet inference output 不需要重算；evaluator 会验证 model、revision、prompt hash 和 row count。
- 主 Notebook 可以从顶部运行到 Section 6；如果 final output 已存在，inference script 会直接报告 `Already complete`。
- worker Notebook 在新 GPU runtime 中从顶部运行，checkpoint 会自动恢复。

**状态：已解决，形成可重复恢复流程。**

### 4.3 Worker 在 6,700/17,474 时出现“仅支持 Colab GPU runtime”

**现象**

```text
Inference full_context_v3-validation: 6,700/17,474 rows already saved
RuntimeError: This evaluator is intended for a Colab GPU runtime
```

**原因**

重新打开或断线后的 runtime 没有 GPU。报错发生在读取 checkpoint 之后、模型加载之前，并不是 checkpoint 损坏。

**解决方案**

切换 Colab 为 GPU runtime，然后从 worker 顶部运行。`evaluate_qwen.py` 会：

1. 截断可能未写完的最后一行；
2. 校验已保存行与 transaction ID、model、revision、prompt hash 一致；
3. 从第 6,701 行继续；
4. 完成后原子写入 final Parquet 并删除 partial checkpoint。

**状态：已解决。6700 条结果没有作废。**

### 4.4 Prompt token 长度与静默截断风险

**现象**

full-context prompt 接近或超过默认 8,192-token context guardrail。

**风险**

如果静默截断，可能删除 system guidance、calibration example 或当前交易 history，导致不同样本实际看到的 evidence contract 不一致。

**解决方案**

- inference hard limit 提高到 16,384；
- 超过上限直接失败并要求重新 version prompt；
- 不允许静默 truncation；
- promotion gate 仍要求 mean prompt tokens 不超过 7,000；
- 下游训练在 freeze 前单独检查 max token compatibility。

**状态：已解决基础设施问题；V3 的 6,868 mean tokens 仍是模型质量风险。**

### 4.5 Pandas `fillna` FutureWarning

**现象**

`object` dtype 上执行 `.fillna(False).astype(bool)` 出现未来版本 downcasting warning。

**判断**

它不是 prompt 失败或指标异常的原因，只是未来 pandas 行为变化提醒。

**解决方案**

先显式转换 nullable Boolean：

```python
llm_block = result["llm_block"].astype("boolean").fillna(False)
```

**状态：已解决，不影响历史指标。**

### 4.6 V0–V2 全部无法通过 1% gate

**现象**

V0–V2 均因 `legitimate_value_decline_rate` 失败。将 block threshold 从 Level 4 调整为仅 Level 5 后：

- V2 precision 提高到 50.08%；
- legitimate-value decline 降到 2.13%；
- 但仍超过 1%；
- reviewer ROC-AUC 只有约 0.51，接近随机排序。

**当时的第一组假设**

1. Qwen3.5-4B 容量可能不足；
2. IEEE-CIS 字段匿名化，LLM 不理解 V1、V2 等业务语义；
3. prompt calibration example 是人工 2026 场景，与真实伪时间和匿名域不匹配；
4. 旧 prompt 没有获得传统表格模型的风险信号。

**已采取的修复尝试**

- V2 使用更保守 guidance 和 Level-5-only block；
- V3 加入冻结的 `upstream_score`；
- V3 calibration 改用 matured `train_oof` review rows；
- 所有 calibration labels 在 validation 开始前已经成熟；
- 保持 validation cohort、base model、revision、parser 和 decoding 不变。

**状态：V2 降低了误伤但未过 gate；V3 修复思路已测试，但 calibration 设计失败。**

### 4.7 “是不是因为 V1–V322 的含义全部被隐藏？”

**后来核对出的事实**

- IEEE-CIS 配置实际包含 V1–V339；
- canonical adapter 保留为 `ieee_num_v1` 等 source-native 特征；
- 传统模型会在训练数据上筛选最多 256 个 source numeric features；
- 传统表格模型不需要理解字段的自然语言含义，也能学习数值、缺失模式和标签之间的统计关系；
- V0–V2 的 Qwen prompt 完全看不到这些 V/C/D 特征，只能看到金额、伪时间、匿名地区、channel 和历史摘要。

**结论演变**

原假设“匿名化让整个系统学不到”只对了一部分。更准确的表述是：

> 匿名字段本身仍有统计信号，传统模型能够利用；旧 Qwen prompt 的主要问题是根本看不到这些字段，而不仅仅是不理解列名。

**解决思路**

不把几百个匿名数值直接序列化进文本，而是先由表格模型压缩成 `upstream_score`，再交给 Qwen 结合上下文处理。V3 就是对这个假设的实验。

**状态：数据可见性问题已诊断；V3 证明 score 有用，但 Qwen 没有正确保留这个信号。**

### 4.8 “年代与数字之间的关系”

**事实**

`TransactionDT` 是相对一个未公开起点的秒数。项目映射到 2018 年只是为了获得稳定、可复现的伪日历。

因此：

- 2018 并不代表真实业务年份；
- 不应让模型学习“某个年代意味着欺诈”；
- 有效信息是严格时间顺序、时间间隔、1h/24h/7d velocity 等相对时间关系；
- 旧 calibration examples 使用人工 2026 时间，与真实 prompt 域不一致。

**解决方案**

V3 使用同一 IEEE-CIS 域、matured train-OOF 真实样例，避免人工年份和字段分布不一致。

**状态：域不匹配问题得到修复；但新的 few-shot label calibration 引入了更严重的问题。**

## 5. 冻结权重下的 V0–V3 最终结果

以下均为完整 validation population 的组合策略指标，Level 5 才自动拒绝：

| 系统 | Precision | Recall | F1 | Dollar recall | Legitimate-value decline | Block rate | Reviewer AUC | Reviewer AP | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upstream-only | 0.8804 | 0.2246 | **0.3579** | 0.1054 | **0.00076** | 0.0100 | — | — | — |
| current-only V0 | 0.1478 | **0.7573** | 0.2474 | **0.8268** | 0.3462 | 0.2008 | 0.4979 | 0.1095 | 146 |
| history-guidance V1 | 0.1758 | 0.5609 | 0.2677 | 0.4922 | 0.1517 | 0.1251 | 0.5212 | 0.1137 | 5,935 |
| full-context V1 | 0.1850 | 0.4996 | 0.2700 | 0.4149 | 0.1335 | 0.1059 | 0.5125 | 0.1123 | 6,135 |
| full-context V2 | **0.5008** | 0.2586 | 0.3411 | 0.1426 | 0.0213 | 0.0202 | 0.5096 | 0.1125 | 6,394 |
| full-context V3 | 0.2067 | 0.4955 | 0.2917 | 0.4009 | 0.0929 | 0.0940 | **0.5453** | **0.1195** | 6,868 |

### 5.1 如何正确解释 V3

V3 不是所有指标都变差：

- reviewer AUC 从 V2 的 0.5096 上升到 0.5453；
- reviewer AP 从 0.1125 上升到 0.1195；
- recall 从 25.86% 上升到 49.55%；
- dollar recall 从 14.26% 上升到 40.09%。

但动作校准显著恶化：

- precision 从 50.08% 降到 20.67%；
- block rate 从 2.02% 增加到 9.40%；
- legitimate-value decline 从 2.13% 增加到 9.29%；
- F1 从 0.3411 降到 0.2917。

所以准确结论是：

> V3 的排序能力有小幅改善，但 Level 5 的动作阈值和语义严重失准，导致大量正常交易被自动拒绝。

`selected_prompt = null` 是 evaluator 按预先声明 gate 正确拒绝 promotion，不是评估代码异常。

## 6. V3 根因诊断

### 6.1 Upstream signal 实际很强

在完全相同的 review cohort 内：

- upstream score ROC-AUC：**0.745874**；
- upstream score average precision：**0.325416**；
- Qwen V3 risk-level ROC-AUC：**0.545264**；
- Qwen V3 average precision：**0.119533**。

这说明：

1. IEEE-CIS 匿名表格特征中存在有效信号；
2. 传统模型已经成功提取该信号；
3. 问题不是 upstream 模型没有能力；
4. Qwen 没有保留连续 score 的强排序能力，反而丢失约 0.20 AUC。

### 6.2 Level 5 不再代表最高风险

V3 在 17,474 个 review rows 中，把 7,440 条（**42.58%**）判为 Level 5：

| Risk level | Rows | Fraud rate | Mean upstream score | Median upstream score |
|---:|---:|---:|---:|---:|
| 1 | 9,027 | 9.16% | 0.1053 | 0.0671 |
| 2 | 136 | 12.50% | 0.1715 | 0.1325 |
| 3 | 695 | 15.11% | 0.1600 | 0.0987 |
| 4 | 176 | **17.05%** | **0.1824** | 0.1458 |
| 5 | 7,440 | 12.65% | 0.1472 | 0.0924 |

正常风险等级应大致单调上升，但当前：

- Level 5 fraud rate 低于 Level 3 和 Level 4；
- Level 5 mean upstream score 低于 Level 2、3、4；
- Level 5 fraud rate 只比整个 review cohort 的约 11% 略高。

因此问题不是“阈值稍微偏了”，而是 Level 5 的语义已经崩坏。

### 6.3 V2 → V3 的异常迁移

风险等级转换中：

- V2 Level 1 → V3 Level 5：3,892 条；
- V2 Level 2 → V3 Level 5：661 条；
- V2 Level 3 → V3 Level 5：224 条；
- V2 Level 4 → V3 Level 5：2,308 条；
- V2 Level 5 → V3 Level 5：仅 355 条；
- V2 Level 5 → V3 Level 3：547 条。

V3 并非在 V2 上稳定细化，而是大规模重写等级并偏向 Level 5。

### 6.4 Calibration examples 存在的设计问题

V3 只生成五个 examples：

| Level | Label | Upstream score | 设计目的 |
|---:|---:|---:|---|
| 1 | legitimate | 0.009768 | low-score legitimate |
| 2 | legitimate | 0.109814 | typical reviewed legitimate |
| 3 | legitimate | **0.366987** | high-score hard negative |
| 4 | fraud | **0.231137** | moderate-score fraud |
| 5 | fraud | 0.466782 | high-confidence fraud |

主要缺陷：

1. **等级与分数非单调。** Level 3 的 0.367 高于 Level 4 的 0.231。这个 hard-negative 思路本身合理，但要求4B模型从匿名、弱语义 history 中理解为什么高分正常、较低分欺诈，任务过难。
2. **示例先验失真。** 五个 examples 中两个是 fraud，相当于展示 40% fraud，而真实 review prevalence 约 11%。
3. **成本约束没有进入 label 定义。** Level 5 来自“fraud 类内部 upstream-score 95% 分位”，不等于“满足全局 1% legitimate-value decline 的自动拒绝阈值”。
4. **每级只有一个样例。** 缺少阈值附近的多个正反例，也缺少 high-score legitimate counterexamples 的重复覆盖。
5. **可能存在 last-label/recency bias。** calibration file 按 Level 1→5 排序，因此当前 transaction 前最近的 assistant demonstration 永远是 `RISK_LEVEL: 5`。42.58% Level-5 输出与该风险一致，但仍需要小样本顺序消融来确认因果。
6. **模型被要求覆盖强数值信号。** Guidance 要求不要机械使用 upstream score，并让弱上下文进行“corroboration”。在当前数据域里，这会让 Qwen 用较弱证据覆盖 AUC 0.746 的强 signal。
7. **上下文接近预算上限。** V3 mean prompt tokens 为 6,868，更多 examples 可能挤压当前交易历史，也可能增加4B模型的注意力稀释。

**状态：根因已经定位，尚未修复。V3 应保留为失败的 calibration benchmark。**

## 7. 被推翻、保留和仍未证明的假设

| 假设 | 当前判断 | 证据 |
|---|---|---|
| IEEE-CIS 匿名化导致所有模型都学不到 | **推翻** | upstream score 在 review cohort AUC 0.746、AP 0.325 |
| 旧 Qwen prompt 看不到 V/C/D 信号 | **确认** | `_public_event` 不包含 source-native features；V0–V2 没有 upstream context |
| 直接把 V1–V339 全塞进 prompt 会更好 | **不支持，暂不采用** | 高维、缺失、多尺度匿名数值不适合用文本让4B模型重学表格模型 |
| 人工 2026 calibration 与真实数据域不匹配 | **确认并已修复** | V3 使用同域 matured train-OOF examples |
| 加 upstream score 一定能让 Qwen 更好 | **推翻** | 强 score 经 V3 risk-level 后 AUC 从 0.746 降至 0.545 |
| 4B 模型完全没有能力 | **未证明** | V3 AUC 相比 V2 有小幅提升，但数值校准和 few-shot 设计先失败 |
| Fine-tuning 会必然变差 | **未证明** | 当前只证明不能用错误的 Level-5 target 直接 fine-tune |
| Fine-tuning 能凭空恢复隐藏字段 | **推翻** | 模型只能学习输入中可见的证据；缺失信息无法由 SFT/GRPO 创造 |
| 调成 Level-5-only block 就能通过 gate | **推翻** | V2 仍为 2.13%，V3 为 9.29%，均高于 1% |

## 8. 当前已解决与未解决事项总表

| 问题 | 状态 | 当前方案 |
|---|---|---|
| `KeyError: is_fraud` | 已解决 | evaluator 阶段单独 merge validation labels |
| Colab 重启后变量丢失 | 已解决 | 从顶部重建 runtime state，复用 Drive artifacts |
| CPU runtime 导致 worker 中断 | 已解决 | GPU runtime + checkpoint resume |
| 中断时最后一行 JSON 损坏 | 已解决 | resume 前截断不完整行并校验所有已保存行 |
| 多 variant inference 时间过长 | 已缓解 | 独立 worker Notebook 并行运行 |
| prompt 超长被静默截断 | 已解决 | 16,384 hard limit，超限失败，不截断 |
| 同时间戳 history 泄露“非严格过去” | 已解决 | `event_time < current.event_time` |
| 匿名地区/货币 schema 不兼容 | 已解决 | 支持 anonymous proxy 和 `UNDISCLOSED` |
| pandas FutureWarning | 已解决 | nullable Boolean 后再 `fillna` |
| V0–V2 高误伤 | 部分缓解 | V2 保守 guidance + Level-5-only；仍未过 1% gate |
| 旧 examples 域不匹配 | 已解决 | V3 matured train-OOF examples |
| Qwen 缺少 V/C/D 表格信号 | 部分解决 | V3 加 upstream score；但模型错误使用它 |
| V3 Level 5 占比 42.58% | 未解决 | 已定位 calibration、示例顺序、非单调 target 和职责设计问题 |
| Qwen 是否带来 upstream 之外的增量 | 未解决 | 需要同一 1% gate 下做 score-only 与 score+LLM Pareto 比较 |
| 4B 是否需要 post-training | 未决定 | 先修正 target/action contract，再谈 SFT/GRPO |

## 9. 下一步实验计划

### 9.1 先用现有 V3 输出做离线 Pareto 分析

不需要重新 inference。比较：

```text
A. upstream_score-only threshold
B. upstream_score >= threshold AND Qwen Level 5
C. upstream block + score-gated Qwen veto/escalation
```

在相同 1% legitimate-value decline 下比较 dollar-weighted recall、F1 和 precision。

判断标准：

- B 优于 A：Qwen 有增量信息，只是当前动作阈值错误；
- A 优于 B：Qwen 正在破坏 upstream 排序，不应参与自动拒绝；
- Qwen 只擅长识别 high-score legitimate：把它改为 veto 层，而不是允许低分升级为 block。

注意：在 validation 上 sweep 只能用于开发诊断。最终阈值必须在 train/OOF 上确定，冻结后再打开 test，避免继续过拟合 validation。

### 9.2 V4 的 target/action contract

1. Level 5 不再由“fraud 类内部 quantile”定义；
2. 先在 matured train-OOF 上求满足 legitimate-value budget 的 deterministic score threshold；
3. Qwen 不得把低于最低 score floor 的交易升级为自动拒绝；
4. high-score legitimate hard negatives 必须成组出现；
5. threshold 附近同时放入正例和反例；
6. examples 不按 1→5 顺序排列，最后一个示例使用中性 Level 3；
7. 明确区分 ranking、calibration 和 action policy，不让一个离散 LLM token同时承担三项职责。

### 9.3 小样本消融后再跑完整 inference

先在固定的 500–1,000-row validation development subset 上比较：

- examples 原顺序 vs 中性标签结尾；
- upstream score primary vs “不要机械使用 score”；
- 单例/等级 vs 多个 boundary counterexamples；
- score-gated policy vs Qwen 自由 Level 5。

进入完整 17,474-row inference 前至少满足：

- Level 5 share 接近业务允许的稀有比例，而不是 42%；
- fraud rate 随 risk level 基本单调；
- mean upstream score 随 risk level 基本单调；
- reviewer AUC 不显著破坏 upstream-score AUC；
- 预计 legitimate-value decline 有机会接近 1%。

### 9.4 Fine-tuning 的进入条件

当前不应该直接用 V3 的风险等级做 SFT/GRPO，因为训练只会把错误 target 学得更牢。

只有以下条件满足后才进入 post-training：

1. target label 由成本约束和 point-in-time train/OOF evidence 定义；
2. prompt/action contract 已冻结；
3. base-model failure 明确来自模型能力，而不是错误 calibration；
4. training、validation、test 的角色继续分离；
5. post-trained 模型同时对比 upstream-only 和同 prompt 的 frozen base Qwen。

## 10. 面试复盘：为什么当时会这么想

### 10.1 30 秒版本

> 我在一个冻结传统模型加 Qwen4B reviewer 的欺诈系统中发现，所有 prompt 都无法满足 1% 正常金额拒绝约束。最初怀疑是匿名字段和4B容量问题，但进一步按组件测量后发现，传统模型的 upstream score 在 review cohort AUC 达到 0.746，说明数据有信号；Qwen V3 输出的离散风险等级只有 0.545，而且把 42.6% 的 review 交易判为 Level 5。最终定位到 few-shot calibration：示例先验失真、等级与 score 非单调、Level 5 target 没有对齐成本约束，并可能存在最后标签偏置。我的结论不是立刻 fine-tune，而是先把 ranking、calibration 和 action policy 分开，使用 score-gated Pareto 分析验证 LLM 是否有增量价值。

### 10.2 深挖时可以展开的能力点

**数据与泄露控制**

- predictions 保持 label-free；
- validation label 只在输出冻结后进入 evaluator；
- history 必须严格早于当前事件；
- calibration 只用标签已成熟的 train-OOF rows。

**实验设计**

- prompt 实验固定模型权重、revision、cohort、parser 和 decoding；
- 每个 variant 使用相同 review IDs；
- 全 population 指标决定 promotion，reviewer-only 指标只用于诊断；
- 负结果也保存 manifest、hash 和 report。

**指标理解**

- AUC/AP 衡量排序；
- Level-5 share 与 precision 衡量 calibration/action threshold；
- dollar recall 衡量捕获的欺诈金额；
- legitimate-value decline 衡量客户伤害；
- 排序改善并不意味着动作策略合格。

**架构判断**

- 表格模型擅长高维匿名数值；
- LLM 擅长上下文与规则推理，不应被迫重新学习数值模型；
- 一个强 upstream score 不应该被弱上下文自由覆盖；
- 当 LLM 没有增量时，正确选择可能是不把它放进自动拒绝路径。

### 10.3 面试中不要过度声称

不要说：

- “复现了 Coinbase 的结果”；
- “证明4B一定不行”；
- “证明 fine-tuning 会变差”；
- “V3 失败是因为匿名数据完全没有信息”；
- “validation 上找到的阈值就是最终生产阈值”。

可以说：

- “复现了公开架构的一个可审计公共数据实验”；
- “证明当前 prompt calibration 会破坏强 upstream signal”；
- “通过消融把数据、表格模型、LLM ranking 和 action policy 的责任分开”；
- “在 test 仍保持关闭的前提下制定下一步实验”。

## 11. 关键代码与 artifact

- Prompt 主实验：`notebooks/03_prompt_engineering.ipynb`
- V3 worker：`notebooks/03_worker_full_context_v3.ipynb`
- V0–V2 registry：`configs/prompt/experiment_variants.yaml`
- V3 spec：`configs/prompt/experiment_variant_v3.yaml`
- V3 guidance：`configs/prompt/review_guidance_v3.md`
- Promotion gates：`configs/prompt/promotion_gates.yaml`
- Calibration builder：`src/fraud_detection/prompts/calibration.py`
- Prompt builder：`src/fraud_detection/serving/prompt.py`
- Prompt evaluator：`src/fraud_detection/evaluation/prompt_experiments.py`
- Population policy evaluator：`src/fraud_detection/evaluation/pipeline.py`
- Resumable inference：`scripts/evaluate_qwen.py`
- Colab validation report：`/content/drive/MyDrive/fraud-detection-reproduction/reports/prompt-engineering-v3-validation.json`

## 12. 当前结论

截至 2026-12-07：

1. V0–V3 没有任何 prompt 通过 1% legitimate-value decline promotion gate；
2. upstream-only 是当前唯一满足客户伤害 gate 的策略；
3. IEEE-CIS 匿名特征不是没有信号，upstream score 在 review cohort 表现明显优于 Qwen risk levels；
4. V3 失败的首要原因是 calibration 和动作职责设计，而不是 inference 格式、checkpoint、label merge 或数据完全无效；
5. 4B 模型能力是否不足仍是开放问题，必须在修正 target/action contract 后再判断；
6. 当前不应把 V3 选为 production prompt，也不应直接用其错误等级进行 fine-tuning；
7. 下一项最有价值的工作，是在现有输出上完成同一 1% 成本预算下的 score-only 与 score+LLM Pareto 比较。

