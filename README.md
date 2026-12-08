# Adaptive Traffic Signal Control Using Reinforcement Learning

My CIS 579 final project using SUMO, SUMO-RL, and Stable-Baselines3 DQN to control a four-way traffic intersection.

<img width="1837" height="1047" alt="image" src="https://github.com/user-attachments/assets/67724070-0591-46e2-a0ea-e2e0d9782566" />


The goal of the project is to determine whether a DQN adaptive traffic-signal controller can reduce congestion compared to a normal fixed-time traffic light, when traffic demand changes.

## Project idea

The project compares two controllers:

1. Fixed-time controller - follows the normal traffic light schedule in the SUMO network.
2. DQN controller - observes the current traffic state and selects one of four green phases every 5 simulated seconds.

The DQN is trained using medium traffic and evaluated using low, medium, and high traffic.

Main measurements:

- average queued vehicles
- average waiting time
- average vehicle speed
- vehicles passed
- total reward

The final experiment uses three DQN training seeds and reports mean and standard deviation.

# Setup

## 1. Create a virtual environment

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install the requirements

```bash
pip install -r requirements.txt
```

## 3. validate installation

```bash
python src/check_setup.py
```

The output should show the SUMO version, SUMO-RL 1.4.5, Stable-Baselines3, and whether CUDA is available.


# Generate the traffic scenarios

```bash
python src/make_scenarios.py
```

This generates:

```
routes/low.rou.xml
routes/medium.rou.xml
routes/high.rou.xml
```

# Train the model

The final experiment uses three independent training seeds:

```bash
python src/train_final.py
```

This trains:

```
models/dqn_medium_100000_seed42.zip
models/dqn_medium_100000_seed123.zip
models/dqn_medium_100000_seed456.zip
```

To use different seeds or steps run:

```bash
python src/train_final.py --timesteps 100000 --seeds 42 123 456
```

# Evaluate the models

Run:

```bash
python src/evaluate_final.py
```

Default evaluation settings:

- 10 evaluation episodes per scenario
- evaluation seeds 1000-1009
- low, medium, and high traffic
- fixed-time baseline
- all three DQN models

This produces:

```
results/final_evaluation_raw.csv
results/final_summary.csv
results/final_per_model_summary.csv
results/final_improvements.csv
```

# Generate Plots

Run:

```bash
python src/plot_final_results.py
```

This creates plots in:

```
results/avg_queue.png
results/avg_waiting_time.png
results/avg_speed.png
results/vehicles_passed.png
```
