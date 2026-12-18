"""Report concentration of pre-action values separately from actual selections."""
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyse(root, seed):
    path = root / f"{seed}_100_30"
    diag = json.loads((path/"diagnostics.json").read_text())["communication_enabled"]
    history = diag["dial_trace"]
    assert len(history)==100 and all(len(month)==30 for month in history)
    def array(key):
        return np.asarray([[d[key] for d in month] for month in history])
    q = array("q")
    assert np.isfinite(q).all() and q.shape==(100,30,3)
    chosen = array("chosen")
    assert np.bincount(chosen.ravel(),minlength=3).tolist()==diag["training_counts"]
    sorted_q = np.sort(q,axis=2)
    margin = sorted_q[:,:,2]-sorted_q[:,:,1]
    unique = ~np.isclose(sorted_q[:,:,2],sorted_q[:,:,1],rtol=1e-5,atol=1e-6)
    winners = np.eye(3)[q.argmax(axis=2)]*unique[:,:,None]
    preferred = winners.sum(axis=1)
    actual = np.eye(3)[chosen].sum(axis=1)
    def first_stable(counts):
        # Earliest 5-month stretch in which the SAME tier has >=27/30 days.
        for i in range(len(counts)-4):
            sustained = np.flatnonzero((counts[i:i+5]>=27).all(axis=0))
            if sustained.size:
                return [i+1,["HPB","MPB","LPB"][sustained[0]]]
        return None
    metrics = json.loads((path/"full_reproduction_results.json").read_text())["communication_enabled"]
    np.testing.assert_allclose(array("reward").sum(axis=1),
                               [x["reward"] for x in metrics["training_log"]],rtol=1e-6,atol=.001)
    summary = dict(seed=seed,first_preference=first_stable(preferred),
                   first_selection=first_stable(actual),
                   first_month_preference=preferred[0].astype(int).tolist(),
                   last_month_preference=preferred[-1].astype(int).tolist(),
                   mean_margin_first10=float(margin[:10].mean()),mean_margin_last10=float(margin[-10:].mean()),
                   **{k:float(array(k).mean()) for k in ("revenue","opportunity","deployment","reward")})
    return summary, preferred/30,actual/30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v10",action="store_true")
    v10 = parser.parse_args().v10
    out = Path("outputs/v10" if v10 else "outputs/v9")
    lines = ["# V9 训练期配送商偏好", "",
             "起始轮次按连续 5 轮同一家每天占优或被选的天数均达到 27/30 计算，轮次从 1 开始。最高 Q 值近似并列时不计偏好。实际选择含探索。", "",
             "|组别|种子|Q 偏好起始轮|实际集中起始轮|首轮偏好天数 HPB/MPB/LPB|前 10 轮平均 Q 差|后 10 轮平均 Q 差|",
             "|---|---|---|---|---|---|---|"]
    def label(pair):
        return f"{pair[0]} ({pair[1]})" if pair else "未达到"
    fig,axes = plt.subplots(3,2,figsize=(12,8),sharex=True,sharey=True,layout="constrained")
    results = []
    groups = ([("v10","Warm-up"),("v10_zero","Warm-up + zero Q heads")] if v10 else
              [("v9","History"),("v9_smooth","History + smooth demand")])
    for col,(folder,title) in enumerate(groups):
        if v10:
            lines[0] = lines[0].replace("V9","V10")
        for row,seed in enumerate((7,11,13)):
            m,p,a = analyse(Path("outputs")/folder,seed)
            if v10:
                path = Path("outputs")/folder/f"{seed}_100_30"/"diagnostics.json"
                diag = json.loads(path.read_text())["communication_enabled"]
                draws = diag["replay_months"]
                assert draws[:10]==[[]]*10 and len(draws)==100
                assert sum(map(len,draws))==2900 and diag["optimizer_steps"]==3000
                for n,indices in enumerate(draws,1):
                    for j in range(0,len(indices),n):
                        batch = indices[j:j+n]
                        assert max(batch)<n and len(batch)==len(set(batch))
            results.append(dict(group=folder,**m))
            lines.append(f'|{folder}|{seed}|{label(m["first_preference"])}|{label(m["first_selection"])}|'
                         f'{m["first_month_preference"]}|{m["mean_margin_first10"]:.3f}|{m["mean_margin_last10"]:.3f}|')
            ax = axes[row,col]
            for i,(color,name) in enumerate(zip(["#007a69","#ab5213","#355bb8"],["HPB","MPB","LPB"])):
                ax.plot(range(1,101),p[:,i],color=color,label=name,lw=2)
                ax.plot(range(1,101),a[:,i],color=color,lw=1,ls="--",alpha=.75)
            ax.set_title(f"{title}   /   seed {seed}")
            if row==2: ax.set_xlabel("Episode")
            if col==0: ax.set_ylabel("Fraction of days")
            ax.grid(alpha=.15)
    axes[0,0].legend(ncol=3,loc="center right")
    fig.suptitle(("V10" if v10 else "V9")+" synthetic training   /   solid: unique Q leader   /   dashed: actual selection")
    fig.savefig(out/"preferences.png",dpi=150)
    plt.close(fig)
    lines += ["","## 单日全局奖励分项均值","",
              "销售收入在两个局部奖励中各计一次，机会成本列已带符号，部署成本列为扣减前正数。净奖励还扣除生产、库存成本。分项绝对大小不能代替同状态下动作收益差。","",
              "|组别|种子|销售收入合计|机会成本贡献|部署成本|净奖励|","|---|---|---|---|---|---|"]
    for m in results:
        lines.append(f'|{m["group"]}|{m["seed"]}|{m["revenue"]:.2f}|{m["opportunity"]:.2f}|{m["deployment"]:.2f}|{m["reward"]:.2f}|')
    (out/"preferences.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    (out/"preferences.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[6:12]+lines[-6:]))


if __name__=="__main__":
    main()
