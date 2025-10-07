Plot rewards demo

This repository contains a small helper script `plot_rewards.py` that trains a Q-learning agent (two variants available) and saves a plot showing:

- Reward per episode
- Moving average of rewards
- Cumulative reward over episodes

Prerequisites
- Python 3.8+
- Install dependencies (recommended in a virtualenv):

```powershell
cd C:\Users\User\Downloads\TP1
python -m pip install -r requirements.txt
```

Run the demo (example):

```powershell
cd C:\Users\User\Downloads\TP1
python plot_rewards.py --agent q --episodes 500 --window 50 --out training_rewards.png
```

Files created by the script:
- `training_rewards.png`: the generated plot

Notes:
- The plotting backend is set to a non-interactive mode so the script can run on headless environments and save the figure to disk.
- If Python is not in your PATH, use the full path to the Python executable or configure your environment accordingly.
