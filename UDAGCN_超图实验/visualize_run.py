"""Generate a diagnostic chart after final evaluation, never for selection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False

def plot_run(result,pred,labels,path):
    c=len(result['source_counts']); ids=np.arange(c)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    cm=confusion_matrix(labels,pred,labels=ids,normalize='true')
    im=axs[0,0].imshow(cm,vmin=0,vmax=1,cmap='Blues')
    for i in ids:
        for j in ids:axs[0,0].text(j,i,f'{cm[i,j]:.2f}',ha='center',va='center',color='white' if cm[i,j]>.6 else '#222',fontsize=8)
    axs[0,0].set(title='按真实类别归一化的混淆矩阵',xlabel='预测类别',ylabel='真实类别',xticks=ids,yticks=ids)
    fig.colorbar(im,ax=axs[0,0],fraction=.04)
    axs[0,1].bar(ids,np.array(result['metrics']['per_class_recall'])*100,color=['#cf663b' if i in result['tail_classes_from_source'] else '#268b9b' for i in ids])
    axs[0,1].set(title='逐类召回（橙色：源尾类）',ylabel='召回率（%）',xticks=ids,ylim=(0,100))
    axs[1,0].bar(ids-.18,np.bincount(labels,minlength=c)/len(labels)*100,.36,label='真实分布')
    axs[1,0].bar(ids+.18,np.bincount(pred,minlength=c)/len(pred)*100,.36,label='预测分布')
    axs[1,0].set(title='目标类别分布：检查单类塌缩',ylabel='节点占比（%）',xticks=ids,ylim=(0,100));axs[1,0].legend()
    history=result['history']
    for key,label in [('source_ce','源分类'),('domain_ce','域分类'),('target_entropy','目标熵')]:
        axs[1,1].plot([v['epoch'] for v in history],[v[key] for v in history],label=label)
    axs[1,1].set(title='训练记录（未经系数加权）',xlabel='轮次',ylabel='损失');axs[1,1].legend()
    metric=result['metrics']['macro_f1']*100
    fig.suptitle(f"{result['source'].upper()} → {result['target'].upper()} | {result['variant']} | IF{result['imbalance_setting']:g} | seed{result['seed']}\nMacro-F1 {metric:.2f}% | {result.get('loss_recipe','diagnostic')}",fontsize=12)
    fig.text(.5,.01,'固定末轮评价；目标真实标签仅用于训练完成后的报告；单次结果不代表稳定性。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.92));fig.savefig(path,dpi=150);plt.close(fig)
