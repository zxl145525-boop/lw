$ErrorActionPreference = 'Stop'
python -m py_compile src/reproduce_deng2025.py src/run_v23.py
python -m unittest discover -s src -p 'test_*.py'
python src/run_v23.py --seed 11 --model dial idqn --episodes 3 --evaluations 5 --refresh --action-warmup 10 --calibration-config configs/v31_candidate_D.json --output outputs/v31_smoke
