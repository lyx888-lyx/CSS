# CSS 历史情绪定向间隔损失实验（单种子）

目的：在固定 seed61078 下找到超过原始 CSS 的性能候选。先验证是否
比上一轮 Session4 baseline (67.7213%, epoch185) 更好。既不要求四折
全部提升，也不扫描多个种子。最终探索目标为官方 IEMOCAP TEST W-F1
超过论文 75.66%；不承诺一定能达到。

此前四折遮蔽发现近期自身历史在部分情绪转折上形成干扰。这里直接
训练分类边界，不再遮蔽输入，不修改网络结构或增加参数。

## 三组对照

- baseline: 复用上一轮 regularization_mixup 的原始 CSS 验证报告；
  训练 seed、划分、优化器、数据顺序、最大训练轮次和验证频率相同。
  不再次训练开发 baseline。
- hard_margin: 对同说话人真实情绪发生变化的样本，选择当前最高分的
  错误类别作为竞争类别，计算 max(0, m + z_wrong - z_true)。
- history_margin: 对完全相同的转折样本，将最近一次自身真实情绪作为
  竞争类别，计算 max(0, m + z_old - z_true)。

两个新增组使用相同锚点、margin=0.5（logit 单位）、辅助系数=0.1；
按当前 batch 中有效转折样本平均。无转折时返回连接计算图的零损失。
这两个超参数是预先固定的试验选择，不是已验证最优值。
hard_margin 也用历史标签确定转折锚点；仅竞争类别不同，因此比较
的是历史类别定向约束相对普通困难类别约束的价值，而不是有无历史
监督的整体对照。其他未变化话语仍正常参与原 CSS 损失。

历史索引只从当前对话更早的同说话人有效话语选取，不跨对话，
不取未来、不取 padding；无自身历史、情绪维持均不参与新增损失。
真实标签仅用于训练损失和事后评估，不进入模型 forward。
原始 CSS PGM 三任务计算保留，在其总损失之后加 0.1*margin_loss。
使用原有融合分类器输出 logits 的训练期 hook，验证和测试前移除。
不修改 model.py 或原训练入口；不增加模型参数、推理时间或 RNG 消耗。
此方法与已有 margin learning 存在联系，不能凭设计直接宣称创新。

## 实验协议

训练 Ses01–03 (4298 turns), 验证 Ses04 (1512 turns)，每5轮记录
验证集 W-F1，最多200轮。使用原始 CSS 的 Adam lr1e-4, wd1e-5,
dropout0.5, batch32, seed61078，不使用 SWA 或 Mixup。
开发只保存 JSON 历史记录与报告，不保存 checkpoint。
记录每轮转折样本数、违反 margin 的数量、历史类别是否恰为最高分
错误类别的数量、原始 margin loss。两个组的转折样本数应相同；
若统计异常，先排查实现，不从测试分数反推参数。

读取原有 baseline 报告及两个新报告，检查相同协议、轮次、划分，
按 VALID W-F1 冻结胜出组及其轮次，平局优先原始 CSS，再优先 hard，
同一组轮次平局取最早。若 baseline 胜出，拒绝 --refit，不浪费全训。
若新组胜出，从头全量训练 Ses01–04 (5810 turns) 的 baseline 和胜出
方案，各用冻结的验证选定轮次。全量每轮更新次数更多，轮数迁移
只是近似。只保存两份最终权重及 SHA256。训练期间不评估 TEST。
冻结后显式评估 Ses05 31 dialogues/1623 turns，同时报告两组结果。
Session5 此前多次暴露，只能作探索性数值比较，不是独立确认。
不按 TEST 反复挑参数、轮次或组别；后续论文需补独立验证和创新论证。
Session4 也已被反复开发，不能视为独立验证。

## Commands

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-history-margin

    python -m unittest discover -s tests -p 'test_css_history_margin.py' -v
    python -u -m scripts.run_css_history_margin --preflight
    python -u -m scripts.run_css_history_margin --smoke

    for arm in hard_margin history_margin; do
      python -u -m scripts.run_css_history_margin --dev "$arm" || break
    done
    python -u -m scripts.run_css_history_margin --select

Only if a new arm wins:
    python -u -m scripts.run_css_history_margin --refit
    python -u -m scripts.run_css_history_margin --evaluate-test-once --acknowledge-prior-test-exposure

Results: results/css_history_margin/seed61078/
Baseline dependency: results/css_regularization_mixup/seed61078/dev/baseline/report.json.
Do not delete that report. No prior results overwritten. Server tests,
training and evaluation have not been executed here.
