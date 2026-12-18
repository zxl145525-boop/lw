"""Summarize paired fixed-stream evaluation and welfare collapse sources."""
import json
from pathlib import Path
import numpy as np
from report_v6 import REF


def main(path='outputs/v23/fixed_eval_v23.json'):
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    lines = ['# V23 固定市场流评估', '',
             'DIAL 和 IDQN 使用相同的 evaluation seed。训练种子仅用于选择已训练检查点。', '',
             '|组别|市场|DIAL−IDQN|福利 MAE|通信方向一致|DIAL缺选回合比例|',
             '|---|---|---:|---:|---:|---:|']
    for variant, groups in data['variants'].items():
        for market in ('train', 'I', 'II'):
            deltas=[]; dial=[]; idqn=[]; missing=[]
            for seed, models in groups.items():
                d=models['dial'][market]; i=models['idqn'][market]
                deltas.append(d['reward_mean']-i['reward_mean'])
                dial.append(d['welfare_mean']); idqn.append(i['welfare_mean'])
                missing.extend(np.asarray(d['episode_counts']).reshape(-1,3).min(1).tolist())
            if market in ('I','II'):
                ref=np.array(REF[market])
                prediction=np.stack([np.mean(idqn,0), np.mean(dial,0)], axis=1)
                mae=float(np.mean(np.abs(prediction-ref)))
                ref_delta=ref[:,1]-ref[:,0]
                pred_delta=np.mean(dial,0)-np.mean(idqn,0)
                direction=int(np.sum(np.sign(ref_delta)==np.sign(pred_delta)))
            else:
                mae=float('nan'); direction='-'
            lines.append(f'|{variant}|{market}|{np.mean(deltas):+.2f}|{mae:.4f}|{direction}|{np.mean(np.asarray(missing)==0):.3f}|')
    lines += ['', '## 福利损失分解', '', '缺选回合福利为零。以下数值按固定评估流汇总。', '',
              '|组别|种子|市场|模型|回合数|缺选回合|缺选比例|完全单一配送商回合|',
              '|---|---:|---|---|---:|---:|---:|---:|']
    for variant, groups in data['variants'].items():
        for seed, models in groups.items():
            for model, markets in models.items():
                for market in ('I','II'):
                    counts=np.asarray(markets[market]['episode_counts'])
                    missing=int(np.sum(np.min(counts,axis=2)==0))
                    single=int(np.sum(np.max(counts,axis=2)==30))
                    lines.append(f'|{variant}|{seed}|{market}|{model}|{counts.shape[0]*counts.shape[1]}|{missing}|{missing/(counts.shape[0]*counts.shape[1]):.3f}|{single}|')
    destination=path.with_name('fixed_eval_v23.md')
    destination.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(destination)


if __name__=='__main__':
    main()
