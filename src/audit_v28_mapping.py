import argparse
import json
from pathlib import Path
from run_v19 import settings, r


def main(output):
    cfg = settings()
    rows = []
    for index, name, algorithm in ((0, 'HPB', 'GA'), (1, 'MPB', 'ACO'), (2, 'LPB', 'TS')):
        rows.append(dict(index=index, label=name, algorithm=algorithm,
                        paper_action=index + 1,
                        kappa=float(cfg.distributor_kappa[index]),
                        deployment_cost=float(r.deployment_cost(index, cfg))))
    result = dict(mapping=rows, source='Config.distributor_kappa and deployment_cost')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/v28_reproduction/cost_mapping.json')
    main(parser.parse_args().output)
