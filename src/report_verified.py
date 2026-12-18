"""Report complete matched pairs, including unfavorable outcomes and seed counts."""
import argparse
import json
from pathlib import Path
import numpy as np
from report_v25_matrix import ci, interval
from report_v6 import REF


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def report(root, seeds):
    root = Path(root)
    records = {}
    lines = ['# 修正后成果验收', '',
             '合成数据校准实验；保留 C-RNN/GRU、DIAL/IDQN 和生产配送框架。',
             f'训练种子：{seeds}。每个种子为一个独立统计单位。',
             '福利归一化仍为等份天数假设，数值误差仅作条件性对照。', '']
    curves = []
    for seed in seeds:
        records[seed] = {}
        for model in ('idqn','dial'):
            folder = root/'refresh'/str(seed)/model
            metrics = read(folder/'evaluation.json')
            log = read(folder/'training.json')
            records[seed][model] = metrics
            tail = [x['reward'] for x in log[-20:]]
            curves.append(dict(seed=seed,model=model,episodes=len(log),last20=float(np.mean(tail))))
        a,b = records[seed]['idqn'],records[seed]['dial']
        if a['config'] != b['config'] or a['epoch'] != b['epoch'] or a['updates'] != b['updates']:
            raise ValueError(f'Unmatched configurations/budgets at seed {seed}')
    lines += ['## 训练末段', '', '|种子|模型|轮数|后20轮平均奖励|','|---:|---|---:|---:|']
    for row in curves:
        lines.append(f"|{row['seed']}|{row['model']}|{row['episodes']}|{row['last20']:.2f}|")
    lines += ['', '## 逐种子选择', '',
              '|种子|市场|模型|三家次数|三家覆盖率|发生切换的月份比例|相邻日切换率|完全单一月份|Jain|奖励|',
              '|---:|---|---|---|---:|---:|---:|---:|---:|---:|']
    diagnostics = []
    paired = {}
    for market in ('train','I','II'):
        diffs = []
        for seed in seeds:
            for model in ('idqn','dial'):
                m = records[seed][model]['markets'][market]
                actions = np.asarray(m['actions'])[:,:,1]
                counts = np.array([np.bincount(x,minlength=3) for x in actions])
                switches = np.diff(actions,axis=1)!=0
                row = dict(seed=seed,market=market,model=model,
                           counts=counts.sum(0).tolist(),episode_counts=counts.tolist(),
                           coverage=float(np.all(counts>0,axis=1).mean()),
                           month_switch=float(switches.any(1).mean()),
                           daily_switch=float(switches.mean()),
                           single_months=int((counts.max(1)==actions.shape[1]).sum()),
                           jain=m['jain_fairness_mean'],reward=m['mean_global_reward'])
                diagnostics.append(row)
                lines.append(f"|{seed}|{market}|{model}|{row['counts']}|{row['coverage']:.3f}|{row['month_switch']:.3f}|{row['daily_switch']:.3f}|{row['single_months']}|{row['jain']:.4f}|{row['reward']:.2f}|")
            diffs.append(records[seed]['dial']['markets'][market]['mean_global_reward']-
                         records[seed]['idqn']['markets'][market]['mean_global_reward'])
        paired[market] = dict(delta=ci(diffs),values=diffs,positive=sum(x>0 for x in diffs))
    lines += ['', '## 配对通信收益', '', '|市场|DIAL−IDQN|95%区间|正收益种子|','|---|---:|---|---:|']
    for market, row in paired.items():
        lines.append(f"|{market}|{row['delta'][0]:+.2f}|{interval(row['values'])}|{row['positive']}/{len(seeds)}|")
    lines += ['', '## Table 1 完整对照', '',
              '|市场|场景|原文IDQN|本次IDQN|原文DIAL|本次DIAL|增益方向一致|',
              '|---|---:|---:|---:|---:|---:|---|']
    table = {}
    for market in ('I','II'):
        prediction = np.array([np.mean([records[s][model]['markets'][market]['welfare_audit']['legacy_clipped'] for s in seeds],axis=0)
                               for model in ('idqn','dial')]).T
        target = np.asarray(REF[market])
        signs = np.sign(np.diff(prediction,axis=1)) == np.sign(np.diff(target,axis=1))
        table[market] = dict(prediction=prediction.tolist(),target=target.tolist(),
                             mae=float(abs(prediction-target).mean()),direction_matches=int(signs.sum()))
        for i,(reference,actual) in enumerate(zip(target,prediction)):
            lines.append(f'|{market}|{i+1}|{reference[0]:.3f}|{actual[0]:.4f}|{reference[1]:.3f}|{actual[1]:.4f}|{bool(signs[i,0])}|')
    accepted = len(seeds)>=10 and all(x['delta'][1] is not None and x['delta'][1]>0 for x in paired.values())
    lines += ['', '## 判定', '',
              f'- 通信奖励优势多种子检验：{"通过" if accepted else "未通过或证据不足"}。',
              f'- Market I / II 福利 MAE：{table["I"]["mae"]:.4f} / {table["II"]["mae"]:.4f}。',
              f'- 七场景增益方向一致：{table["I"]["direction_matches"]}/7、{table["II"]["direction_matches"]}/7。',
              '- 单种子实验仅作筛查，不能证明稳定复现；未完成的通信干预与泛化验证不判为通过。']
    result = dict(seeds=seeds,curves=curves,diagnostics=diagnostics,paired=paired,table=table,
                  reward_advantage_verified=accepted)
    (root/'verified_report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    (root/'verified_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(paired=paired,table=table),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--seed',nargs='+',type=int,required=True)
    a=p.parse_args()
    report(a.root,a.seed)
