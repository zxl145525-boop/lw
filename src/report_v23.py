"""Report every completed run, with no seed/checkpoint selection."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_v6 import REF


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def report(root):
    root=Path(root)
    seeds=sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    complete=[s for s in seeds if all((root/str(s)/m/'evaluation.json').exists() for m in ('idqn','dial'))]
    if not complete:
        raise ValueError('No complete paired seeds')
    lines=['# V23 回放重建验证报告','',
        '合成数据，固定最终检查点。不是作者数据上的严格数值复现。',
        f'完整配对种子 {complete}。未完成种子 {[s for s in seeds if s not in complete]}。',
        '小样本开发验证不能替代冻结参数后的独立多种子验收。', '',
        '|种子|市场|模型|V22奖励|V23奖励|变化|选择次数|三家覆盖月|',
        '|---|---|---|---:|---:|---:|---|---:|']
    all_results={}
    for s in complete:
        all_results[s]={}
        for model in ('idqn','dial'):
            folder=root/str(s)/model
            result=read(folder/'evaluation.json')
            all_results[s][model]=result
            old_path=Path('outputs/v22/7')/str(s)/model/'evaluation.json'
            old=read(old_path) if old_path.exists() else None
            for market in ('train','I','II'):
                x=result['markets'][market]
                before=old['markets'][market]['mean_global_reward'] if old else None
                reward=x['mean_global_reward']
                delta=reward-before if before is not None else None
                lines.append(f'|{s}|{market}|{model}|{before if before is None else round(before,2)}|{reward:.2f}|{delta if delta is None else round(delta,2)}|{x["selection_counts"]}|{x["covered"]}|')
    lines+=['','## 配对通信收益','','|市场|平均 DIAL−IDQN|各种子差值|正常通信−消息置零|','|---|---:|---|---:|']
    for market in ('train','I','II'):
        differences=[all_results[s]['dial']['markets'][market]['mean_global_reward']-all_results[s]['idqn']['markets'][market]['mean_global_reward'] for s in complete]
        muted=[]
        if market!='train':
            for s in complete:
                z=read(root/str(s)/'dial'/'muted.json')[market]['mean_global_reward']
                muted.append(all_results[s]['dial']['markets'][market]['mean_global_reward']-z)
        lines.append(f'|{market}|{np.mean(differences):.2f}|{[round(x,2) for x in differences]}|{round(float(np.mean(muted)),2) if muted else "未评估"}|')
    lines+=['','## Table 1 条件性对照','',
        'rho_hat=30/3 是未获作者确认的假设。逐月计算再平均。保留旧版裁剪口径和不裁剪口径，不用 Table 1 选择检查点。',
        '', '|市场|相同种子 V22 MAE|V23旧口径 MAE|V23不裁剪 MAE|V23旧口径最大误差|增益方向一致|','|---|---:|---:|---:|---:|---:|']
    errors=[]
    for market in ('I','II'):
        pred=np.array([[all_results[s][m]['markets'][market]['welfare_audit']['legacy_clipped'] for m in ('idqn','dial')] for s in complete]).mean(0).T
        raw=np.array([[all_results[s][m]['markets'][market]['welfare_audit']['unbounded'] for m in ('idqn','dial')] for s in complete]).mean(0).T
        ref=np.array(REF[market])
        baseline_paths=[Path('outputs/v22/7')/str(s)/m/'evaluation.json' for s in complete for m in ('idqn','dial')]
        baseline_mae=None
        if all(p.exists() for p in baseline_paths):
            baseline=np.array([read(p)['markets'][market]['welfare'] for p in baseline_paths]).reshape(len(complete),2,7).mean(0).T
            baseline_mae=float(abs(baseline-ref).mean())
        err=abs(pred-ref)
        errors.append(err)
        matches=int((np.sign(pred[:,1]-pred[:,0])==np.sign(ref[:,1]-ref[:,0])).sum())
        lines.append(f'|{market}|{round(baseline_mae,4) if baseline_mae is not None else "无"}|{err.mean():.4f}|{abs(raw-ref).mean():.4f}|{err.max():.4f}|{matches}/7|')
    lines+=['',f'两市场旧口径总体 MAE={np.mean(errors):.4f}。','', '## 训练曲线','',
        '曲线展示所有完成种子，阴影为种子间标准差，不是置信区间。','', '![训练曲线](learning.png)']
    fig,ax=plt.subplots(figsize=(9,4))
    for model in ('idqn','dial'):
        ys=np.array([[x['reward'] for x in read(root/str(s)/model/'training.json')] for s in complete])
        x=np.arange(1,ys.shape[1]+1)
        ax.plot(x,ys.mean(0),label=model.upper())
        ax.fill_between(x,ys.mean(0)-ys.std(0),ys.mean(0)+ys.std(0),alpha=.15)
        lines.append(f'- {model.upper()} 后20轮均值 {ys[:,-20:].mean():.2f}。')
    ax.set(xlabel='Episode',ylabel='Monthly reward',title=f'V23 synthetic / {len(complete)} paired development seeds')
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/'learning.png',dpi=150)
    plt.close(fig)
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(root/'report.md')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='outputs/v23/replay')
    report(p.parse_args().root)
