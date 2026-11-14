# 首个正式配置完成核验

ImGDA ACMv9→Citationv1 IF20 seed0固定200轮，Accuracy18.29%，Macro-F1 9.91%，源尾类召回0.32%。保存的logits与独立复算指标一致，不能宣称论文复现成功。损失后期明显上升，尚需审计采样与作者缓存节点身份、CPU/GPU排序差异、发布实现细节；仅cache max_index合法不足以证明语义顺序匹配。PALA仍为prototype inf失败，不参与成绩排名。反向训练已开始，超图对照尚未完成，不能据当前低分包装超图收益。未提交Git。
