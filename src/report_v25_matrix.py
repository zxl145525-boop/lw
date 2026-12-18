"""Create the full V25 collapse and reproduction acceptance report."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from report_v6 import REF


SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def ci(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('Confidence intervals require finite observations')
    if len(values) < 2:
        return [float(values.mean()), None, None]
    half = t.ppf(0.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
    return [float(values.mean()), float(values.mean()-half), float(values.mean()+half)]


def interval(values):
    mean, lower, upper = ci(values)
    return '样本不足' if lower is None else f'[{lower:+.2f},{upper:+.2f}]'


def episode_count(row):
    count = len(row['actions'])
    if count < 1:
        raise ValueError('Empty evaluation')
    return count


def matrix(root, thresholds, seeds):
    root = Path(root)
    report = ['# V25 完整塌缩与成果复现验收报告', '',
              '按指定种子汇总已有实验；公平预算与评估流必须核对原始配置。',
              '阈值0为严格贪心对照，阈值0.1为近似并列校准。', '']
    all_data = {}
    for threshold in thresholds:
        label = f'threshold_{threshold:g}'
        all_data[label] = {}
        for seed in seeds:
            all_data[label][str(seed)] = {}
            for model in ('idqn', 'dial'):
                path = root/label/'refresh'/str(seed)/model/'evaluation.json'
                if not path.exists():
                    raise FileNotFoundError(path)
                all_data[label][str(seed)][model] = read(path)
    report += ['## 逐种子选择与覆盖', '',
               '|阈值|种子|模型|市场|HPB|MPB|LPB|覆盖率|切换率|Jain|奖励|',
               '|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for threshold in thresholds:
        label = f'threshold_{threshold:g}'
        for seed in seeds:
            for model in ('idqn', 'dial'):
                for market in ('train', 'I', 'II'):
                    m = all_data[label][str(seed)][model]['markets'][market]
                    total = sum(m['selection_counts'])
                    report.append(f'|{threshold}|{seed}|{model}|{market}|{m["selection_counts"][0]:.0f}|{m["selection_counts"][1]:.0f}|{m["selection_counts"][2]:.0f}|{m["covered"] / episode_count(m):.3f}|{m["switched"] / episode_count(m):.3f}|{m["jain_fairness_mean"]:.4f}|{m["mean_global_reward"]:.2f}|')
    report += ['', '## 阈值对照、最差种子和置信区间', '',
               '|阈值|模型|市场|平均奖励|95%区间|平均覆盖率|最差覆盖率|平均切换率|平均Jain|',
               '|---:|---|---|---:|---|---:|---:|---:|---:|']
    summary = {}
    for threshold in thresholds:
        label = f'threshold_{threshold:g}'
        summary[label] = {}
        for model in ('idqn', 'dial'):
            summary[label][model] = {}
            for market in ('train', 'I', 'II'):
                rows = [all_data[label][str(seed)][model]['markets'][market] for seed in seeds]
                rewards = np.array([r['mean_global_reward'] for r in rows])
                cover = np.array([r['covered']/episode_count(r) for r in rows])
                switches = np.array([r['switched']/episode_count(r) for r in rows])
                jain = np.array([r['jain_fairness_mean'] for r in rows])
                worst = int(seeds[int(np.argmin(cover))])
                summary[label][model][market] = dict(reward=ci(rewards), coverage=cover.tolist(),
                    worst_seed=worst, worst_coverage=float(cover.min()), switch=float(switches.mean()),
                    jain=float(jain.mean()))
                report.append(f'|{threshold}|{model}|{market}|{rewards.mean():.2f}|{interval(rewards)}|{cover.mean():.3f}|{cover.min():.3f} seed {worst}|{switches.mean():.3f}|{jain.mean():.4f}|')
    report += ['', '## DIAL 与 IDQN 配对收益', '',
               '|阈值|市场|DIAL−IDQN均值|95%区间|正收益种子|消息置零贡献均值|',
               '|---:|---|---:|---|---:|---:|']
    paired = {}
    for threshold in thresholds:
        label = f'threshold_{threshold:g}'
        paired[label] = {}
        for market in ('train', 'I', 'II'):
            diffs=[]; muted=[]
            for seed in seeds:
                d=all_data[label][str(seed)]['dial']['markets'][market]['mean_global_reward']
                i=all_data[label][str(seed)]['idqn']['markets'][market]['mean_global_reward']
                diffs.append(d-i)
                if market != 'train':
                    z=read(root/label/'refresh'/str(seed)/'dial'/'muted.json')[market]['mean_global_reward']
                    muted.append(d-z)
            paired[label][market]=dict(delta=ci(diffs), positive=int(np.sum(np.asarray(diffs)>0)), muted=ci(muted) if muted else None)
            muted_text = f'{np.mean(muted):+.2f}' if muted else '-'
            report.append(f'|{threshold}|{market}|{np.mean(diffs):+.2f}|{interval(diffs)}|{sum(np.asarray(diffs)>0)}/{len(seeds)}|{muted_text}|')
    report += ['', '## Table 1 和福利', '',
               '|阈值|市场|MAE|RMSE|最大误差|方向一致|',
               '|---:|---|---:|---:|---:|---:|']
    welfare = {}
    for threshold in thresholds:
        label=f'threshold_{threshold:g}'
        welfare[label]={}
        for market in ('I','II'):
            prediction=[]
            for model in ('idqn','dial'):
                values=[all_data[label][str(seed)][model]['markets'][market]['welfare_audit']['legacy_clipped'] for seed in seeds]
                prediction.append(np.mean(values,axis=0))
            prediction=np.asarray(prediction).T
            target=np.asarray(REF[market])
            error=prediction-target
            direction=int(np.sum(np.sign(prediction[:,1]-prediction[:,0]) == np.sign(target[:,1]-target[:,0])))
            welfare[label][market]=dict(mae=float(np.mean(abs(error))),rmse=float(np.sqrt(np.mean(error**2))),max=float(np.max(abs(error))),direction=direction)
            w=welfare[label][market]
            report.append(f'|{threshold}|{market}|{w["mae"]:.4f}|{w["rmse"]:.4f}|{w["max"]:.4f}|{w["direction"]}/7|')
    report += ['', '## 结论判定', '',
               '- 选择塌缩按逐种子最差覆盖率、完全单一选择次数和选择次数向量判定。',
               '- 通信收益按配对种子差值和消息置零干预共同判断。',
               '- 福利结果按当前 rho_hat 与逐月聚合口径计算，仍需注明作者福利构造未公开。']
    destination=root/'v25_matrix_report.md'
    destination.write_text('\n'.join(report)+'\n',encoding='utf-8')
    (root/'v25_matrix_summary.json').write_text(json.dumps(dict(summary=summary,paired=paired,welfare=welfare),indent=2,allow_nan=False),encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='outputs/v25_matrix')
    parser.add_argument('--threshold',nargs='+',type=float,default=[0.0,0.1])
    parser.add_argument('--seed',nargs='+',type=int,default=SEEDS)
    args=parser.parse_args()
    matrix(args.root,args.threshold,args.seed)
