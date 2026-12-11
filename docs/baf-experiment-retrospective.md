# BAF 欺诈审核实验：问题、决策与解决方案复盘

> 更新日期：2026-12-11
> 当前状态：v1 Base 已完成并确认为负基线；新增 100 条 semantic-profile gray-box 诊断，SFT/GRPO 暂停，月 7 测试集仍密封
> 主实验：Feedzai BAF Base + calibrated LightGBM + Qwen3.5-4B reviewer  
> 目的：保留当时的思考过程、失败假设与证据，供后续实验和面试复习

## 1. 一页结论

这个项目不是 Coinbase 实验的 100% 复现，而是借鉴“传统模型先筛选、LLM 只审核边界样本、应用策略负责最终动作”的研究框架，研究一个不同的问题：

> 在具有明确字段语义的银行开户欺诈数据上，一个 4B LLM reviewer 的极限效果如何？SFT 和 GRPO 分别能在固定 prompt、固定 cohort 和固定策略下带来多少增益？

截至目前，最重要的实测结论是：

1. 旧 IEEE-CIS prompt 实验的失败不是单一的“4B 模型太差”。匿名字段对 LLM 不可见、prompt evidence contract 不完整、few-shot calibration 失真和风险等级校准失败共同造成了结果；这些实验没有作废，而是促成了 BAF 方案。
2. BAF 上游 LightGBM 的排序能力有效但并不完美：月 6 validation ROC-AUC 为 `0.892160`，AP 为 `0.183544`；在约 `1.34%` 的低基准欺诈率下，AP 明显高于随机基线，但不能直接等同于最终拦截能力。
3. 手工增加 25 个 leakage-safe row-level engineered features 没有改善月 6 指标。29 个原始字段的 balanced LightGBM 反而胜出，因此主实验冻结 raw champion。这个负结果说明“缺少转换”不是主要瓶颈，但不能推出 feature engineering 永远无效。
4. `10%` review capacity 才是当时最大的系统瓶颈：即使 reviewer 完美，仍有 `32.34%` 的 fraud 被上游直接 allow，无法被下游挽回。把 review rate 提高到 `30%` 后，这个不可恢复下限降到 `10.07%`。
5. 主实验最终冻结 `30% review + 0.5% upstream legitimate decline`。使用 `1%` 上游预算在 30% review 时仅额外降低约 `0.34` 个百分点的 fraud allow，却用光最终 1% 正常申请误拒预算，无法给 LLM false positives 留空间。
6. 未微调 Qwen3.5-4B 的 v1 Base reviewer 在 32,451 条 review 申请上失败：reviewer ROC-AUC `0.469692`、AP `0.030709`，并把 `67.52%` 的样本判为 Level 5。最终复合策略虽然把 recall 提高到 `60.90%`，却把正常申请误拒率推高到 `20.43%`，因此不可用。
7. 这不是“BAF 没有预测信号”：同一批 29 个字段上的 LightGBM ROC-AUC 为 `0.892160`。更准确的诊断是，字段名有语义，但匿名类别代码和数值尺度对通用 LLM 仍缺少可解释的统计参照，风险等级也没有完成动作校准。
8. Feedzai 没有公开 `BA`、`CA` 等匿名代码的真实业务映射，因此不能编造“BA=租房”之类的解释。当前解决方案是保留 v1 负结果，使用严格 train-only 的频率、平滑欺诈率、lift、percentile 和分箱背景构建独立 v2 诊断，并在全量运行前先审核 100 条真实案例。

当前结论只来自训练、OOF 和月 6 validation。**月 7 test 尚未打开，因此现在不能宣称最终效果，也不能根据月 7 调参。**

## 2. 研究方向是怎样演化的

### 2.1 最初问题：公共交易数据上的选择性 LLM review

最初实验使用 IEEE-CIS/Vesta 匿名交易数据和 Qwen3.5-4B。研究动机来自 Coinbase 公开文章中的分层审核思路，但数据、模型规模、router、prompt、训练方式和业务目标均不是 Coinbase 的私有配置。

这个区别很重要：Coinbase 使用 9B 模型取得的私有结果，不能直接作为 4B 公共数据实验必须达到的数值。选择 4B 本身是研究变量，目标是测量小模型在成本约束下的能力边界，而不是复刻一个无法完整复刻的私有系统。

### 2.2 为什么没有继续堆 IEEE-CIS prompt

IEEE-CIS 传统模型可以从 `V*`、`C*`、`D*`、card 和 address 等匿名数值中学习统计关系，但 LLM prompt 无法知道这些匿名维度的业务含义。更关键的是，当时 prompt 中还缺少真实 merchant ID、device ID、destination/payment method、跨客户 terminal sequence 等可供语言模型推理的证据。

V0–V3 的证据表明：增加更多 token 和长历史并没有自动产生更好的审核。V3 平均约 6,868 prompt tokens，但 reviewer ROC-AUC 只有 `0.5453`，而 review cohort 内 upstream score ROC-AUC 为 `0.7459`；V3 还把 `42.58%` 的 review 样本判为 Level 5，导致正常金额误拒率达到 `9.29%`。这说明问题不只是上下文数量，而是证据语义、校准样本、风险等级定义与动作策略没有对齐。

因此，继续为匿名数据堆 prompt 会混淆两个问题：LLM 能力不足，还是 LLM 根本没有获得可解释的业务证据。主实验改用 BAF，是为了让这个因果边界更清楚。

### 2.3 为什么选择 BAF

BAF 是银行开户申请欺诈任务，29 个决策字段具有公开、可读的语义，例如 `housing_status`、`device_os`、`name_email_similarity`、`credit_risk_score`、联系方式有效性和近期 velocity 等。

它带来三个研究价值：

- prompt 可以把传统模型看见的全部 29 个决策字段以明确含义交给 LLM，而不是让 LLM猜匿名列；
- 研究任务从“交易序列 review”转为“开户申请二次审核”，形成区别于 Coinbase 的原创问题；
- 可以在同一 evidence contract 下公平比较 Base、SFT 和 GRPO。

BAF 也有明确限制：它是隐私保护的合成数据，缺少可连接的真实客户、设备、merchant、terminal 和历史事件图。因此本实验不能声称研究了跨实体协同欺诈，也不能凭空向 prompt 添加这些字段。

## 3. 时间线与关键决策

| 日期 | 提交/阶段 | 问题或假设 | 结果与决策 |
|---|---|---|---|
| 2026-12-06 至 12-07 | IEEE-CIS V0–V3 | 长上下文、upstream context 和 calibration 是否足以让 4B reviewer 过 1% gate | 全部失败；定位到弱语义 evidence、校准和风险等级坍缩，形成[旧实验复盘](qwen4b-prompt-engineering-retrospective.md) |
| 2026-12-09 | `e6841d8` | 改用具备字段语义的 BAF，固定一个不虚构信息的 prompt | 建立 BAF 六阶段实验和固定 evidence contract |
| 2026-12-09 | `82fd0df` | Notebook 02 的 route table 为空 | 修复 score Series/index 对齐，路由结果恢复 |
| 2026-12-09 | `490c21d` | Router 只有 allow/review，没有 terminal block | 改成 allow/review/block 三路策略 |
| 2026-12-09 | `7a32081` | 单一 LightGBM 可能不是合适的 upstream | 加入候选配置、forward OOF 和 routing-aware 选择 |
| 2026-12-09 | `2e1da2b` | 极小 coverage 差异可能让选择器偏向不稳定候选 | 加入 0.25pp 等价带与 AP/OOF 稳定性 tie-break |
| 2026-12-09 | `dfb6fe0` | 是否缺少 feature engineering 导致效果一般 | 完成 raw/engineered matched ablation；raw 胜出并冻结 |
| 2026-12-10 | `73fc8d9` | 10% review 是否让最终 FNR 出现不可恢复下限 | 加入 review-capacity × decline-budget frontier |
| 2026-12-10 | 30% router 冻结 | 主实验应该选择哪个 operating point | 冻结 30% review、0.5% upstream 正常申请误拒预算 |
| 2026-12-10 | v1 Base inference | 4B Base reviewer 能否直接理解 29 个 BAF 字段 | AUC `0.4697`、AP `0.0307`、67.52% Level 5；保留为负基线，不进入 SFT |
| 2026-12-11 | 当前未提交修改 | `BA/CA` 的含义和 Base 的选择过程不可见，是否应直接修改 prompt 或训练 | 确认类别真实含义未公开；新增 train-only semantic profile、100 条真实样本、候选等级 likelihood、结构化解释和输入扰动；全量 v2 由人工 gate 控制 |

## 4. 问题账本：现象、原因、解决方案

| 问题 | 当时的初步判断 | 证据 | 已采用方案 | 状态 |
|---|---|---|---|---|
| Section 6 报 `KeyError: is_fraud` | predictions 缺标签 | inference artifact 被故意设计为 label-free | 仅在 evaluator 中从 canonical data 一对一 merge truth，保持模型输入 label-free | 已解决 |
| Colab 重启后变量和函数消失 | Notebook 文件是否损坏 | Drive 文件还在，但 runtime 内存已释放 | 新 runtime 从 bootstrap 开始运行；已完成 inference 用 hash/revision/checkpoint 验证后复用 | 已解决 |
| V3 worker 在 6,700 行报没有 GPU | checkpoint 是否作废 | 报错发生在读取 checkpoint 后、加载模型前 | 切换 GPU 后从顶部重跑，自动从 6,701 继续 | 已解决 |
| BAF base inference 第一条生成失败：`mm_token_type_ids` 未被模型使用 | T4 显存或权重加载是否失败 | 4-bit 权重完整加载且仅占约 3.06 GB；错误发生在 `generate()` 参数校验 | 纯文本 CausalLM 路径移除 processor 额外生成的多模态字段；T4 明确使用 FP16 | 已解决 |
| Notebook 03 显示 160,479 个 train-OOF prompts，T4 单条 inference 运行近 5 小时 | 是否把所有数据都错误送进了 LLM | renderer 已严格过滤 `route_action == review`；正式 base inference 只有 32,451 条 validation review。真正瓶颈是 batch size 1；160,479 是训练候选池 | validation 与 train prompts 分离；train-OOF 在渲染前按标签平衡到约 8,000 条；三个系统统一使用 batch size 16（先 smoke）和独立输出路径 | 已解决代码路径，待 Colab smoke 验证吞吐/显存 |
| 长时间 Base/SFT/GRPO 任务停止后无法确认是否恢复 | 子进程日志未明确显示进度，训练也没有调用 resume | 旧 inference 已写 partial JSONL，但 Notebook 没展示路径/行数；SFT/GRPO 原先调用裸 `trainer.train()` | 串流进度、速度、ETA、GPU peak；每 64 行 durable checkpoint；启动时打印 `START/RESUME`；SFT/GRPO 自动恢复最近 checkpoint | 已解决并增加中断行/contract 单元测试 |
| pandas `fillna` FutureWarning | 是否导致指标异常 | 只是 object dtype 的未来 downcast 警告 | 显式转 nullable Boolean 后再 fill | 已解决 |
| IEEE-CIS V0–V3 均未过 gate | 模型可能太小、数据语义弱、prompt 校准差 | reviewer AUC 接近随机，V3 等级分布坍缩，upstream 在同 cohort 有信号 | 不再在同一 prompt 上无止境微调；保留诊断结果，切换到语义明确 BAF | 已完成诊断，不是单一原因 |
| BAF v1 Base reviewer AUC `0.4697`，AP 低于 cohort prevalence | 可能是标签方向、评估实现、数据无信号或 4-bit/T4 问题 | 代码确认 Level 5 与 `is_fraud=1` 方向正确；反转 AUC 也只有 `0.5303`；同字段 LightGBM AUC `0.8922`；prompt 约 607 tokens 且 parse 100% | 把结论限定为“Base LLM 没学会字段取值与风险的映射并严重失准”，不归因于单一硬件、解析或数据问题 | 已完成因果收缩 |
| 03a 第一条 prompt 实际为 `3,132` tokens，超过 2,048 上限 | T4 显存不足或模型加载失败 | 权重已成功加载，异常发生在首条生成前；原渲染器按字符数÷3.5估算，对 JSON 标点和短 key 严重低估；保存行数为 0 | 统计上下文改为紧凑单层 schema、数值限制为 6 位有效数字；保守字符估算改为÷2+128；使用真实 Qwen tokenizer 在加载 4B 权重前审计全部 decision/explanation prompts；写入独立 compact-v2 artifact 目录 | 已修复代码，待 Colab tokenizer preflight 验证 |
| 21,911/32,451 个 review 被判 Level 5，Level 3 为 0 | 模型可能只是更积极地抓 fraud | Level-5 precision 约 `2.93%`，低于 review cohort fraud prevalence `3.28%`；复合正常误拒率 `20.43%` | 停止全量 SFT/GRPO；先诊断等级坍缩、字段依赖与 counterevidence 使用 | v1 已冻结为负基线，诊断待 Colab |
| `BA`、`CA` 等名称有字段语义但代码值不可解释 | 大模型也许知道缩写，可以直接补充现实含义 | Feedzai datasheet 将 payment/employment/housing 值标为 anonymized categories，没有公开映射 | 明确标记 anonymous code；禁止猜字母含义；只提供 train-only count/rate/lift 统计画像 | 已解决虚假语义风险 |
| 只看 `RISK_LEVEL: N` 无法知道模型依赖什么 | 让模型输出自由推理即可成为 white box | 自由文本解释可能是事后合理化，不能证明内部决策机制 | 建立 gray-box 三角验证：精确等级候选 likelihood + 结构化证据声明 + group/field perturbation | 已实现代码，待 GPU 输出 |
| 直接再次跑 32,451 条会浪费数小时 | 先随机抽少量即可 | 自然占比 100 条预计只有约 3 条 fraud，无法诊断漏判 | 从真实 validation review 中按 label × upstream-score quintile 抽 50 fraud + 50 legitimate；明确不把平衡样本指标当总体指标 | 已实现 |
| Prompt 有空字段/不存在的业务证据 | inference 是否让模型自己生成金额和字段 | renderer 把 schema 中空字段直接暴露，且部分 engineered terminal 统计未进入 prompt | BAF 固定 prompt 仅渲染真实存在的 29 个字段，不让 LLM生成输入，不虚构 ID/history | 已解决 evidence contract |
| Notebook 02 route table 为空 | 模型是否没有产生路由 | `route_action` Series 和 DataFrame index 不一致 | 保持 score Series 原 index，赋值前对齐 | 已解决 |
| 只有 allow/review，没有 block | 当时 router 只表达“不确定样本交给 LLM” | 高分样本也被纳入 review/allow，和三段式系统不一致 | 高于 calibrated threshold 直接 block，阈值下方按 logit margin 取 review，其余 allow | 已解决 |
| 把 1% gate 理解为“最多 1% fraud 被 allow” | FPR/FNR 概念混淆 | gate 的分母是 legitimate applications，不是 fraud | 明确 `legitimate decline rate` 是正常申请误拒率；另报 fraud allow/FNR | 已解决指标定义 |
| Candidate selector 选择 unweighted compact | 它的 coverage 略高，是否真的更好 | coverage 仅高约 0.165pp，但 OOF AUC 更差且月度稳定性弱 | 0.25pp coverage 等价带内使用 AP、worst-month 和 AUC tie-break | 已解决选择不稳定 |
| 加 feature engineering 后表现反而下降 | 是否实现错误 | matched ablation 中 raw 在月 6 coverage/AP/AUC 均更高 | 冻结 raw champion；保留 engineered path 作为负结果与未来消融 | 已解决当前选择 |
| 10% review 下 fraud allow 约 32% | upstream 模型是否太差 | AUC/AP 有排序能力，但容量截断使完美 reviewer 也无法接触这些 fraud | 生成 capacity frontier，选择 30% review | 已解决实验可识别性 |
| 1% upstream budget 能多 block 一些 fraud | 是否应把全部 gate 给 upstream | 30% review 时仅把 fraud allow 从 10.07% 降到 9.72%，改善约 0.34pp | 主实验保留 0.5% 给 upstream，剩余 0.5pp 给 LLM false positives | 已冻结 |

## 5. 关键指标应该怎样解释

### 5.1 ROC-AUC 高、AP 低并不矛盾

月 6 validation 的 fraud prevalence 约为 `1.34%`。随机排序器的预期 AP 接近这个基准率，而当前 AP 为 `0.183544`，约为基准率的 13.7 倍；ROC-AUC 为 `0.892160`。因此 LightGBM 有明显排序能力。

但 AUC 衡量所有正负样本对的排序，AP 更关注低基准率场景下高分区的 precision-recall。两者都不能直接回答“在 0.5% 正常申请误拒预算和固定 review capacity 下能覆盖多少 fraud”，所以必须同时报告 routing metrics。

### 5.2 1% gate 不是 fraud false-negative gate

定义：

```text
upstream legitimate decline rate
= 被 upstream block 的正常申请数 / 全部正常申请数
```

它约束的是 false positives 对正常客户的伤害。Fraud 被直接 allow 的比例是另一个指标：

```text
fraud allow rate
= 被 upstream 直接 allow 的 fraud 数 / 全部 fraud 数
```

早期把二者混在一起，会错误地以为“1% gate 要求 99% fraud recall”。正确做法是同时报告正常申请误拒率、upstream block recall、review fraud coverage 和最终 composite FNR。

### 5.3 复合系统 FNR 的下限

对三路系统：

```text
composite FNR
= fraud_allow_rate
  + fraud_review_coverage × (1 - reviewer_recall)
```

第一项是不可恢复损失：直接 allow 的 fraud 永远不会进入 LLM。第二项取决于 reviewer 能从 review cohort 中找回多少 fraud。

因此，10% review 下即使 reviewer recall 为 100%，最终 FNR 也不可能低于 `32.34%`。这不是 LLM 能通过 fine-tuning 修复的问题，而是 router capacity 造成的识别上限。

## 6. 上游模型和 feature engineering 审计

### 6.1 冻结的模型

- candidate：`balanced_reference_raw_frozen`
- 输入：29 个 BAF 原始决策字段
- class weight：balanced
- 月 6 validation AP：`0.183544`
- 月 6 validation ROC-AUC：`0.892160`
- forward OOF AP：`0.145055`
- forward OOF ROC-AUC：`0.894386`
- OOF fraud coverage：`68.9345%`
- OOF worst-month coverage：`60.9349%`

模型的重要性主要集中在 `housing_status`、`device_os`、地址 tenure、姓名邮箱相似度、其他银行卡、信用风险、session、电话有效性等字段。重要性只说明模型如何分裂，不代表这些字段与欺诈存在可解释的因果关系。

### 6.2 Feature engineering 的负结果

实现了 25 个只使用单行、无标签、无未来信息的 engineered features，并进行 matched ablation：

| Candidate | 月 6 fraud coverage | AP | ROC-AUC | 结果 |
|---|---:|---:|---:|---|
| balanced raw | 67.6552% | 0.183544 | 0.892160 | 胜出并冻结 |
| balanced engineered | 67.2414% | 0.180851 | 0.890814 | 不合格 |

最合理的解释是：LightGBM 已能从原始数值和类别字段学习大部分单行非线性交互，新构造的 ratio、flag 和组合特征提供的信息有限，部分还可能引入噪声。

这是**基于结果的解释，不是严格因果证明**。实验只能证明“当前这组 25 个特征、当前模型和当前 split 没有改善主指标”，不能证明所有 feature engineering 都无效。真正缺失的 entity history、跨申请 device sharing 或 graph 特征也无法通过单行算术变换创造出来。

## 7. 为什么最终选择 30% review + 0.5% budget

### 7.1 主预算下的 capacity frontier

下表是月 6、0.5% upstream legitimate-decline budget 的实测值：

| Review rate | Upstream block fraud recall | Review fraud coverage | Block + review coverage | Direct fraud allow | Composite FNR：reviewer 90% | Composite FNR：reviewer 80% |
|---:|---:|---:|---:|---:|---:|---:|
| 10% | 16.6207% | 51.0345% | 67.6552% | 32.3448% | 37.4483% | 42.5517% |
| 15% | 16.6207% | 60.1379% | 76.7586% | 23.2414% | 29.2552% | 35.2690% |
| 20% | 16.6207% | 66.4828% | 83.1034% | 16.8966% | 23.5448% | 30.1931% |
| 25% | 16.6207% | 70.3448% | 86.9655% | 13.0345% | 20.0690% | 27.1034% |
| 30% | 16.6207% | 73.3103% | 89.9310% | 10.0690% | 17.4000% | 24.7310% |

30% 并不是声称最适合真实生产成本的比例。它是当前研究目标下的选择：用户要测量 LLM reviewer 的极限和 fine-tuning 增益，因此必须让 LLM 接触足够多的 fraud，避免结果主要由 10% capacity ceiling 决定。

代价也必须如实披露：相对 10%，30% 大约需要 3 倍 review inference 数量。月 6 validation review cohort 约为 32,451 行。这个实验点更接近 upper-bound research operating point，而不是已经完成成本优化的生产点。

### 7.2 为什么不用 1% upstream budget

在 30% review 下：

- 0.5% upstream budget：direct fraud allow `10.0690%`；
- 1.0% upstream budget：direct fraud allow `9.7241%`。

额外 0.5 个百分点的正常申请误拒预算，只改善约 `0.3449` 个百分点的 fraud allow。与此同时，最终 promotion gate 也是 1%，这会让 LLM 几乎没有合法 false-positive 空间。

因此冻结 0.5% 是系统级预算分配，而不是认为 0.5% 本身具有普遍业务真理。它使实验能够检验：LLM 是否能在剩余 0.5pp 正常申请误拒空间内增加 fraud recall。

## 8. 当前冻结的实验合同

| 组成部分 | 冻结选择 | 原因 |
|---|---|---|
| Dataset | Feedzai BAF Base | 29 个有语义的申请字段；任务区别于交易 review |
| Temporal split | train/OOF 月 0–5，selection 月 6，test 月 7 | 防止使用未来信息；月 7 只做一次最终评估 |
| Upstream | `balanced_reference_raw_frozen` | matched ablation 的月 6 champion；OOF 稳定性可接受 |
| Upstream legit decline budget | 0.5% | 给最终 1% gate 留 0.5pp LLM 空间 |
| Review capacity | 30% | 将不可恢复 fraud allow 下限降至约 10.07% |
| Prompt | v1 负基线已冻结；semantic-profile v2 仍是候选 | v1 结果必须保留；v2 先通过 100 条诊断和人工 gate，不能用 validation 总体指标反复改 prompt |
| Output | `RISK_LEVEL: N`，N 为 1–5 | 严格可解析；只有 Level 5 block |
| Systems | upstream-only、v1 base；SFT/GRPO 暂停 | 先确认 evidence contract 和等级方向可用，再让 post-training 与获批的同一 prompt/base 公平比较 |
| Final guardrails | legitimate decline ≤1%，parse ≥99.5% | 约束正常客户伤害和服务可靠性 |
| Hardware policy | inference 同 GPU class/quantization；训练按成本选 T4/L4/A100 | 避免硬件和 serving 配置成为比较混杂因素 |

固定 prompt 不等于永远不做 prompt 实验。后续可以建立新的、显式 versioned ablation；主实验内不能在看到 validation 结果后悄悄修改 prompt。

## 9. 已解决、仍待验证与不应过度声称的内容

### 已解决

- label-free inference artifact 与 evaluator truth 的边界；
- Colab runtime 重启和 checkpoint 恢复流程；
- Qwen3.5 processor 与纯文本 CausalLM 的多模态参数兼容问题；
- 仅对 upstream review cohort 构建/执行推理，并为 T4 增加一致的批量生成；
- route index alignment bug；
- allow/review/block 三路策略；
- FPR、fraud allow rate 和 composite FNR 的指标定义；
- upstream candidate selection 的微小差异过拟合；
- raw/engineered matched ablation；
- review capacity 的可识别性问题；
- 主 operating point：30%/0.5%；
- v1 Base 的完整负基线及其失败规模；
- 匿名类别不得被解释为真实业务枚举；
- 全量重跑前先做 100 条可审计诊断的流程。

### 仍待验证

- semantic-profile prompt 是否让 Qwen 恢复正确的风险排序、使用反证并避免 Level-5 坍缩；
- likelihood、模型声明的证据与 perturbation 响应是否一致；
- 100 条诊断通过后，全量 v2 是否改善 reviewer ranking 和 Level-5 calibration；
- 获批 prompt 下，SFT 是否提高 recall 且不突破剩余 0.5pp 正常申请误拒预算；
- GRPO 是否优于独立 SFT，以及高 false-positive penalty 是否造成过度保守；
- v2 在 30% review 下的实际 T4/L4 inference 时间和成本；
- 所有配置在密封月 7 上是否保持。

### 不能声称

- 不能说本项目复现了 Coinbase 私有指标；
- 不能说 4B 一定比 9B 差，当前没有同数据同配置的 4B/9B 对照；
- 不能说 fine-tuning 一定改善，也可能损害 calibration 或增加 false positives；
- 不能把 v1 Base 失败直接归因于 T4、4-bit、模型参数量或“BAF 数据差”；现有证据只支持 Base 未学会当前表示下的风险映射；
- 不能把模型生成的理由称为真实思维链或因果解释；它只是可与 likelihood 和扰动结果交叉核验的声明；
- 不能把 50 fraud + 50 legitimate 的诊断样本指标当作真实总体 precision、AP 或误拒率；
- 不能说 BAF 代表真实银行线上分布；它是隐私保护的合成 benchmark；
- 不能用月 6 的数值当作最终 test 结果；
- 不能把 feature importance 解释为欺诈因果关系。

## 10. 接下来的执行顺序与 artifact 失效规则

因为主 review rate 从 10% 改成 30%，review cohort、margin、cohort hash 和行数都会变化。之前基于 10% cohort 生成的 prompt Parquet、inference checkpoints、adapter training rows 和 evaluation reports **不能复用**。

为避免误删或覆盖旧结果，Notebook 03–06 把这次冻结实验写入独立的 Drive 目录 `baf/runs/baf-v1-r30-b005/`。旧路径中的 artifact 保留为历史记录，但不参与新实验。

最初计划是依次运行 03–06；v1 Base 结果出现后，这个顺序已经被新的诊断 gate 覆盖。当前正确顺序是：

1. 保留 Notebook 01/02 产生的 canonical data、30% router 和 frozen upstream artifact，不因 reviewer 失败重训 LightGBM；
2. 保留 `03_fixed_prompt_and_base.ipynb` 的 v1 Base 输出和报告，禁止覆盖这个负基线；
3. 运行 `03a_white_box_diagnostic.ipynb`：先检查 cohort/hash，再构建 train-only semantic profile 和 100 条真实 validation review 诊断样本；
4. 检查案例级输出，包括风险等级、五个候选等级 likelihood、结构化证据声明以及字段组/字段值扰动；
5. 默认保持 `APPROVE_FULL_RUN=False`。只有人工确认方向、证据使用和 Level-5 行为合理后，才能把 v2 固定为新的实验合同并运行全量 validation；
6. 在 v2 获批、hash 冻结且训练数据 prompt 同步后，才恢复 `04_sft.ipynb` 和 `05_grpo.ipynb`；v1 SFT/GRPO 不再运行；
7. 只有模型、prompt、policy 和 selection 全部冻结后，运行 `06_frozen_evaluation.ipynb`；
8. 月 7 test 只打开一次，不根据 test 修改 threshold、prompt、reward 或 adapter。

Notebook 01 的 canonical BAF 数据、Notebook 02 的 30% cohort 以及 v1 Base 结果，只要 manifest/hash 校验通过就可以复用。当前无需因为 prompt 诊断重跑 upstream inference。任何 prompt、cohort、model revision 或 quantization contract 发生变化时，都必须使用新的输出路径和 manifest，不能把旧 checkpoint 混入新实验。

## 11. 面试表达模板

### 30 秒版本

> 我搭建了一个传统模型加选择性 LLM reviewer 的开户欺诈系统。最初在 IEEE-CIS 上发现，匿名列对树模型有用，但对 LLM 缺少业务语义，长 prompt 反而造成风险等级校准失败。我没有把负结果归因于单一模型大小，而是改用具有 29 个语义字段的 BAF，并冻结统一 prompt。随后我发现真正限制实验的是 10% review capacity：即使 reviewer 完美，也有 32% fraud 永远看不到。通过 routing frontier，我把主实验冻结在 30% review 和 0.5% 正常申请误拒预算，把不可恢复 FNR 下限降到约 10%，再公平比较 Base、SFT 和 GRPO。

> 第一版 Base reviewer 的 AUC 只有 0.47，而且把约三分之二的审核样本判成最高风险。我没有马上微调或编造匿名代码含义，而是先排除标签方向、数据无信号、解析和长度问题，再设计 100 条真实案例的 gray-box 诊断：同时比较等级 likelihood、结构化证据声明和输入扰动。这样先确认模型到底有没有使用正确证据，再决定是否值得进行全量推理和 fine-tuning。

### 2 分钟版本

> 这个项目借鉴 Coinbase 的分层审核架构，但不是复现。系统先用 calibrated LightGBM 做 allow、review、block 三路路由，只有 review cohort 进入 Qwen3.5-4B，最终动作由严格 parser 和策略控制。旧 IEEE-CIS 实验中，V0 到 V3 都没有通过 1% 正常金额误拒 gate。审计后发现并不是简单的“4B 太弱”：传统模型看得到匿名 V/C/D 统计关系，但 LLM prompt 缺少这些列的含义和真实实体证据；few-shot calibration 还导致 42.6% 样本被判为最高风险。
>
> 我把主实验转成 BAF 开户欺诈，让 LLM 能看到与 LightGBM 一致的 29 个有语义字段。我做了 forward OOF 和月 6 selection，并把月 7 test 保持密封；同时完成 raw 与 25 个 leakage-safe engineered features 的 matched ablation。结果 raw LightGBM 的 AP、AUC 和 routing coverage 都更好，所以没有为了“看起来复杂”强行保留 feature engineering。
>
> 最关键的系统发现是，AUC 0.89 并不等于最终 FNR 足够低。在 10% review capacity 下，32.34% fraud 被直接 allow，任何 LLM 都救不回来。我构建 review-rate 和正常误拒预算的二维 frontier，最终选择 30% review、0.5% upstream budget：它让 LLM 接触 73.31% fraud，把直接 allow 降到 10.07%，同时给 LLM 留出 0.5pp false-positive 预算。
>
> 但 Base Qwen 的实测结果是另一个负结果：reviewer AUC 0.4697、AP 0.0307，21,911/32,451 条被判 Level 5，复合策略的正常申请误拒率达到 20.43%。同样字段下 LightGBM AUC 0.8922，所以我没有说“数据没用”，也没有把问题简单归因于 T4 或 4-bit。审计发现 BAF 字段名虽然可读，`BA`、`CA` 等类别值仍是没有公开映射的匿名代码，裸数值也缺少风险参照。我的应对不是事后覆盖 v1，而是保留它作为负基线，暂停 SFT/GRPO，用严格 train-only 的类别频率、平滑欺诈率、lift 和数值分位背景建立候选 v2；先在 100 条真实且分层平衡的案例上检查等级 likelihood、模型声明和 perturbation 是否一致，再由人工 gate 决定是否全量运行。

### 深挖时的核心方法论

- 先分清 data availability、model ranking、router capacity、reviewer calibration 和 action policy，不把所有问题归因于模型大小；
- 同时报 AUC/AP、routing coverage、正常申请误拒和 composite FNR；
- 用时间切分、forward OOF 和 sealed test 控制泄漏；
- 负结果要保留：feature engineering 无增益和 prompt failure 都缩小了因果空间；
- operating point 是研究目标和成本约束的选择，不是模型指标自动给出的答案；
- 固定 evidence contract 后再比较 post-training，避免 prompt、cohort 和训练方法同时变化。

## 12. Base reviewer 失败后的因果审计与 gray-box 方案

### 12.1 先把失败量化，而不是只说“效果差”

v1 Base reviewer 在 32,451 条 validation review 申请上的结果如下：

| 层级 | Precision | Recall | F1 | 正常申请误拒率 | Block rate |
|---|---:|---:|---:|---:|---:|
| Upstream-only | 31.2987% | 16.6207% | 21.7117% | 0.4957% | 0.7119% |
| Combined policy | 3.8931% | 60.8966% | 7.3184% | 20.4258% | 20.9683% |

Reviewer 自身的 ranking 和输出分布是：

- ROC-AUC：`0.469692`；
- average precision：`0.030709`；
- review cohort fraud prevalence：约 `3.2757%`；
- parse success：`100%`；
- 风险等级分布：Level 1=`163`、Level 2=`5,012`、Level 3=`0`、Level 4=`5,365`、Level 5=`21,911`；
- 平均 prompt tokens：约 `607`；p95 latency：约 `8.80s`。

根据总量可以还原它为什么不可用：月 6 共约 1,450 个 fraud；upstream block 抓到 241 个，review cohort 中约有 1,063 个 fraud。Combined policy 共抓到 883 个 fraud，因此 LLM 的 Level-5 动作新增抓到约 642 个 fraud，但它同时 block 了约 21,269 个 legitimate applications。Level-5 precision 只有约 `2.93%`，甚至低于 review cohort 的 `3.28%` fraud prevalence。

这说明 recall 从 `16.62%` 升到 `60.90%` 不是有效提升：它主要来自大面积拦截，而不是更准确的审核排序。`100%` parse success 也只证明输出格式稳定，不证明判断正确。

### 12.2 哪些解释被排除了，哪些仍只是候选假设

| 候选解释 | 审计证据 | 当前判断 |
|---|---|---|
| 标签方向写反 | evaluator 把更高 risk level 当作更高 fraud score；Level 5 才触发 block | 已排除明显方向错误 |
| 只要把分数反转即可 | `1 - score` 的 AUC 也只有约 `0.5303` | 不是简单取反问题 |
| BAF 没有预测信号 | 同样 29 个字段的 LightGBM validation AUC 为 `0.892160` | 被否定；数据存在可学习信号 |
| 输出解析失败 | parse success 为 `100%` | 被否定；语法正确但语义失败 |
| prompt 被长度截断 | 平均约 607 tokens，限制为 2,048 | 不是主要解释 |
| T4 或 4-bit 必然导致失败 | 当前没有同模型同 prompt 的 L4/A100 或更高精度对照 | 不能排除小影响，但没有证据把主因归给硬件/量化 |
| 未 fine-tune 导致通用模型不理解表格风险 | 与 Base 失败相符 | 合理假设，但必须先确认 evidence contract；fine-tuning 也可能放大错误校准 |
| 匿名代码和裸数值缺少风险参照 | 字段名可读，但取值如 `BA`/`CA` 无公开含义，数值尺度也缺少 population context | 当前最值得直接检验的表示假设 |

这里最重要的面试表达是：**AUC 低于 0.5 不自动等于“比乱猜更差”或“把标签反过来就行”**。随机基线的期望 AUC 是 0.5，但单次有限样本可以上下波动；本实验的关键证据是反转后也只有约 0.53，并且等级分布严重坍缩。对于 AP，随机参照应是 review cohort prevalence `3.28%`；实际 AP `3.07%` 同样没有表现出有效排序。

### 12.3 为什么不能直接告诉模型“BA 是什么”

BAF 的 `payment_type`、`employment_status`、`housing_status` 等字段名称有业务语义，但其字母取值是匿名类别。公开 datasheet 没有提供 `BA`、`CA` 等代码与现实类别的一一对应关系。

因此下面两种做法都不严谨：

- 凭常识或大模型先验猜测 `BA`、`CA` 的真实含义；
- 把同一份 validation label 汇总成类别欺诈率，再把这些统计写回 validation prompt。

第一种会制造虚假业务事实，第二种会发生目标泄漏。当前方案只使用 train-OOF review 数据建立统计语义：类别的 count、frequency、平滑 fraud rate 和 lift；连续变量的 percentile、分箱区间和分箱风险背景。它不声称恢复了真实类别名称，而是把树模型容易学习、通用 LLM 原先看不见的**训练分布关系**显式化。

### 12.4 为什么这不是严格 white box

让模型输出“理由”只能获得模型的声明，不能直接读取其内部真实计算过程。自由文本还可能出现事后合理化。因此实现中把它称为 gray-box diagnostic，并用三条证据互相校验：

1. **Decision output**：模型最终选择的 risk level；
2. **Candidate likelihood**：对五个精确候选答案计算相对 likelihood，观察排序强度和方向；
3. **Perturbation response**：移除或替换字段组/关键值后重新评分，观察决策是否按预期变化。

结构化解释只记录模型声称依赖的风险证据、反证和不确定性。如果解释说依赖某字段，但删除该字段后 likelihood 和等级完全不动，这就是需要调查的不一致，而不是把解释直接当成因果证明。

### 12.5 为什么选择 100 条真实样本，而不是让模型生成 100 条申请

用户最初提出“先看 50 或 100 个例子，再决定是否跑全量”的方向是正确的；实现时选择了真实 validation review cases，而不是让同一个待评估模型生成合成申请。原因是：模型自己生成的数据没有可信 ground truth，会把“会编案例”和“会审核真实案例”混在一起。

自然抽 100 条时，按 `3.28%` prevalence 预计只有约 3 个 fraud，几乎无法检查漏判。因此诊断样本固定为 50 fraud + 50 legitimate，并在每个 upstream-score quintile 中各取 10+10。这样可以同时观察：

- 高分 legitimate hard negatives 是否被过度 block；
- 低分 fraud hard positives 是否被识别；
- 模型是否只是复制 upstream score；
- 风险等级、likelihood、理由和扰动是否一致。

这个平衡样本只用于机制诊断，不能报告成真实总体 precision、AP、block rate 或正常误拒率。总体指标仍必须在完整、未重采样的 validation cohort 上计算。

### 12.6 已实现的修复和停止条件

新增的 `03a_white_box_diagnostic.ipynb` 会：

1. 校验 frozen data、router、model revision 和 cohort contract；
2. 仅从 train-OOF review 数据拟合 semantic profile；
3. 创建可复现的 100 条 label × upstream-score-quintile 样本；
4. 运行严格输出、五等级 candidate likelihood、结构化解释和 perturbation；
5. 保存独立 artifact，不覆盖 v1 Base；
6. 默认设置 `APPROVE_FULL_RUN=False`。

当前完成的是**诊断基础设施**，不是“模型已经修好”。在 GPU 上看到实际 100 条结果前，不能声称 semantic profile 一定有效。人工审核至少要回答：

- fraud 的 likelihood 是否总体高于 legitimate，且方向不再接近随机；
- Level 5 是否从 67.52% 的坍缩状态明显收缩；
- 高分 legitimate 是否能触发 counterevidence，而不是机械复制 upstream；
- 关键字段扰动是否产生合理、稳定、可重复的响应；
- 是否存在新的 prompt injection、截断、解析或 missing-value 偏差。

只有这些机制检查通过，才允许把 v2 冻结后进行全量 validation。SFT 和 GRPO 在此之前保持暂停，因为在错误 evidence contract 上训练，可能只是让模型更自信地复制错误模式。

## 13. 代码与文档索引

- 主实验合同：[BAF application-review experiment](baf-application-review-experiment.md)
- 旧 IEEE-CIS 复盘：[Qwen3.5-4B 欺诈审核 Prompt 实验复盘](qwen4b-prompt-engineering-retrospective.md)
- 主配置：[`configs/baf/base.yaml`](../configs/baf/base.yaml)
- Notebook 生成器：[`scripts/build_baf_notebooks.py`](../scripts/build_baf_notebooks.py)
- Upstream 训练与选择：[`src/fraud_detection/baf/upstream.py`](../src/fraud_detection/baf/upstream.py)
- 路由策略：[`src/fraud_detection/routing/policy.py`](../src/fraud_detection/routing/policy.py)
- BAF prompt renderer：[`src/fraud_detection/baf/prompt.py`](../src/fraud_detection/baf/prompt.py)
- Semantic profile 与诊断采样：[`src/fraud_detection/baf/diagnostics.py`](../src/fraud_detection/baf/diagnostics.py)
- Gray-box inference runner：[`scripts/diagnose_baf_qwen.py`](../scripts/diagnose_baf_qwen.py)
- 100 条诊断 Notebook：[`notebooks/baf/03a_white_box_diagnostic.ipynb`](../notebooks/baf/03a_white_box_diagnostic.ipynb)
- 七个 BAF Notebook：[`notebooks/baf`](../notebooks/baf)

