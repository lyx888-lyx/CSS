# CSS 单种子正则化与验证集选轮实验

目标：先找出能够改善 IEMOCAP 官方 TEST W-F1 的方案，再研究创新性。
先前 cosine + SWA：raw 73.3545%, SWA 73.5462%，低于论文 75.66%。
不能由训练/测试差距单独断定过拟合；本轮显式记录跨说话人验证曲线。

四组：baseline Adam 1e-5 weight decay；adamw AdamW 0.01 weight decay；
mixup = baseline + auxiliary fused-feature mixup；
adamw_mixup = adamw + auxiliary fused-feature mixup。
AdamW 组同时改变优化器和衰减系数，是正则化配方对照，
不是仅隔离优化器的消融。系数为预定工程选择而非最优值。
所有组 seed61078, batch32, lr1e-4, dropout0.5, 最多200轮。
不使用此前余弦调度或 SWA，不改变原始 PGM/SPF 和模型推理结构。

Mixup 在完整上下文编码之后取真实有效话语的融合特征，
在当前 batch 内随机配对，lambda ~ Beta(0.4,0.4)，
使用原有融合线性分类器和两标签加权交叉熵。
原 CSS 的所有损失继续计算，额外加 0.2 * mixed CE。
随机流独立于 CSS 初始化和 dropout；padding 不参与。
不是独立创新；也不是替代原始分类损失的标准 manifold mixup，
而是保留原训练目标的辅助特征 Mixup。

开发集：Ses01–03 4298 utterances training, Ses04 1512 validation。
每5轮验证一次，200轮内按验证 W-F1 选轮（平分取最早）。
四组按各自最高验证 W-F1 比较，平分优先 baseline。
不实际提前终止开发训练，以保留学习曲线。
开发阶段只保存 JSON 指标与选轮，不保存模型。
选择后从头训练 baseline 和 winner（若同一组只训练一次）
在 Ses01–04 全量数据上使用各自冻结的验证选定轮数。
全量重训每轮样本量大于开发阶段，因此轮数迁移是近似；
不同选轮属于相同选模规则而非相同更新次数。
只保存最后权重及 SHA256，禁止按 TEST 选轮或选择实验组。
官方 Ses05 31对话1623话语既往反复暴露，本轮 TEST 数字
仍仅供探索性比较，不能作为独立确认性论文结果。

## Commands

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-regularization-mixup
    python -m unittest discover -s tests -p 'test_css_regularization_mixup.py' -v
    python -u -m scripts.run_css_regularization_mixup --preflight
    python -u -m scripts.run_css_regularization_mixup --smoke

    for arm in baseline adamw mixup adamw_mixup; do
      python -u -m scripts.run_css_regularization_mixup --dev "$arm" || break
    done
    python -u -m scripts.run_css_regularization_mixup --select

After examining validation selection:
    python -u -m scripts.run_css_regularization_mixup --refit
    python -u -m scripts.run_css_regularization_mixup --evaluate-test-once --acknowledge-prior-test-exposure

Output: results/css_regularization_mixup/seed61078/
No dependence on previous cosine weights. No previous outputs overwritten.
Tests are written but not executed on user's server; actual GPU training
and performance remain unknown.
