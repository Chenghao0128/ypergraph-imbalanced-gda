# 类别不平衡GDA的公开代码候选

核查日期2026-11-12。用户要求RSGDA缺少代码时查找其他近期不平衡GDA方法；本次完成检索，不宣称模型已运行，不提交Git。

1. ImGDA：Dual Prototype-Enhanced Contrastive Framework for Class-Imbalanced Graph Domain Adaptation，NeurIPS2025。作者代码https://github.com/maxin88scu/ImGDA ，论文https://juweipku.github.io/files/25NeurIPS-ImGDA.pdf 。双分支局部/全局编码、类别原型、跨分支及跨域对比，直接研究源类别不平衡GDA，优先候选。
2. PALA：Class-imbalanced Graph Domain Adaptation via Prototype-anchored Learning and Alignment，IJCAI2025，3198—3207。正式来源https://www.ijcai.org/proceedings/2025/356 ，作者代码https://github.com/maxin88scu/PALA 。PPMI编码、原型校准及加权原型对比适应，第二候选。

两篇PDF此前已在本地2026-GDA目录，本次新核实作者代码可访问，而非新发现此前未知的论文。公开检索暂未确认更晚的2026年专门类别不平衡GDA且有可验证作者实现的合适替代，不声称穷尽文献。

代码级注意：ImGDA公开main.py先按make_longtailed_data_remove删源节点并重新映射边，再按source+IF加载全局邻接缓存。不能直接套E17保全图32标签mask协议冒充原协议，也不能复用不匹配节点顺序的PPMI。训练每轮访问目标标签计算F1，并按目标Micro-F1最高轮保存成绩（main.py约164—171行）；我们主比较禁止用目标测试真值选轮，须预先固定末轮，原作者原协议best score只能另列参考，不擅自当作公平末轮结果。

PALA作者args.py默认gamma5，IF20，encoder512，epochs200，5次；原型采样最低类别规模等需代码审计，不能把Airport每尾类1标签直接输入而假定方法可运行。两者依赖Torch2.4/PyG2.6.1/torch_scatter2.1.2等，与当前环境未必兼容，需隔离验证。可参考PyGDA维护者移植但必须标注维护者实现而非作者原仓库。

后续应优先使用候选作者数据与采样，先固定自然及IF协议、选轮规则并验证缓存，再加入我们原Top5超图及两两相似消融。当前未启动任何ImGDA/PALA训练，未将E17未运行RSGDA计为完成。
