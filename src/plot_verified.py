"""Export raw learning curves and full welfare comparisons, including failures."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root):
    root=Path(root)
    report=json.loads((root/'verified_report.json').read_text(encoding='utf-8'))
    figures=root/'figures'
    figures.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,5))
    for model,color in [('idqn','#3274a1'),('dial','#e1812c')]:
        logs=[]
        for seed in report['seeds']:
            log=json.loads((root/'refresh'/str(seed)/model/'training.json').read_text())
            y=np.array([x['reward'] for x in log])
            logs.append(y)
            ax.plot(np.arange(1,len(y)+1),y,color=color,alpha=.16,lw=.6)
        y=np.mean(logs,axis=0)
        smooth=np.array([y[max(0,i-9):i+1].mean() for i in range(len(y))])
        ax.plot(np.arange(1,len(y)+1),smooth,label=f'{model.upper()} (trailing 10)',color=color)
    ax.set(xlabel='Training episode',ylabel='Global episode reward',
           title=f'Synthetic calibration; {len(report["seeds"])} training seed(s)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures/'learning_curves.png',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,market in zip(axes,('I','II')):
        table=report['table'][market]
        target=np.asarray(table['target']); prediction=np.asarray(table['prediction'])
        x=np.arange(1,8)
        for column,model,color in [(0,'IDQN','#3274a1'),(1,'DIAL','#e1812c')]:
            ax.plot(x,target[:,column],'--',color=color,label=f'Paper {model}')
            ax.plot(x,prediction[:,column],'o-',color=color,label=f'Run {model}')
        ax.set(xlabel='Scenario',title=f'Market {market}; MAE {table["mae"]:.3f}',xticks=x)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Welfare (assumed normalization for reproduction)')
    fig.tight_layout()
    fig.savefig(figures/'table1_comparison.png',dpi=180)
    plt.close(fig)
    print(figures)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    plot(p.parse_args().root)
