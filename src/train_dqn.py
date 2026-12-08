import argparse
import csv
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from env_factory import makeEnv
from project_paths import MODELS_DIR, OUTPUTS_DIR, ROUTES_DIR

learningRate = 1e-3 # learning rate for optimizer 0.001 default
bufferSize = 50000 # max number of transitions in replay buffer
learningStarts = 1000 # collect 1000 steps before training starts
batchSize = 64 # number of samples per training batch
gamma = 0.99 # discount factor for future rewards
trainFreq = 1 # train after each env step
gradientSteps = 1 # one gradient update each time training is triggered
targetUpdateInterval = 500 # update target network every 500 env steps
explorationFraction = 0.30 # reduce exploration over first 30% of training
explorationInitialEps = 1.0 # start with fully random exploration
explorationFinalEps = 0.05 # keep 5% random exploration at end of decay


def saveTrainingRecord(scenario, timesteps, seed, modelFile):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    recordFile = OUTPUTS_DIR / 'training_runs.csv'
    writeHeader = not recordFile.exists()

    file = open(recordFile, 'a', newline='', encoding='utf-8')
    writer = csv.writer(file)

    if writeHeader:
        writer.writerow(['scenario', 'timesteps', 'seed', 'model_file'])

    writer.writerow([scenario, timesteps, seed, str(modelFile)])
    file.close()


def trainModel(scenario='medium', timesteps=100000, episodeSeconds=3600, seed=42):
    routeFile = ROUTES_DIR / f'{scenario}.rou.xml' # get route file

    if not routeFile.exists():
        raise FileNotFoundError(str(routeFile) + ' file notfound. recheck README for instructions or run python src/make_scenarios.py')

    MODELS_DIR.mkdir(parents=True, exist_ok=True) # model output folder

    # detailed traffic data for each training episode
    trainingLogName = f'training_logs/train_{scenario}_{timesteps}_seed{seed}'

    env = makeEnv(
        routeFile=routeFile,
        numSeconds=episodeSeconds, # simulation duration per episode
        seed=seed,
        fixedTs=False, # allow agent to control traffic light
        useGui=False,
        outputName=trainingLogName
    )

    monitorFolder = OUTPUTS_DIR / 'monitor_logs'
    monitorFolder.mkdir(parents=True, exist_ok=True)
    monitorFile = monitorFolder / f'monitor_{scenario}_{timesteps}_seed{seed}.monitor.csv' # use separate monitor file for each run
    env = Monitor(env, filename=str(monitorFile))

    model = DQN(
        'MlpPolicy', # fully connected neural network policy
        env,
        learning_rate=learningRate, # optimizer learning rate
        buffer_size=bufferSize, # replay buffer capacity
        learning_starts=learningStarts, # number of steps before learning begins
        batch_size=batchSize, # sample size for each gradient update
        gamma=gamma, # discount future rewards
        train_freq=trainFreq, # how often to train the network
        gradient_steps=gradientSteps, # number of gradient updates per training call
        target_update_interval=targetUpdateInterval, # how often to update target network
        exploration_fraction=explorationFraction, # fraction of training used for epsilon decay
        exploration_initial_eps=explorationInitialEps, # starting exploration probability
        exploration_final_eps=explorationFinalEps, # final exploration probability
        verbose=1,
        seed=seed,
        device='auto'
    )

    modelName = f'dqn_{scenario}_{timesteps}_seed{seed}'
    modelPath = MODELS_DIR / modelName

    try:
        print('\nTraining', modelName)
        model.learn(total_timesteps=timesteps, progress_bar=True)
        model.save(modelPath)
        print('Saved model:', str(modelPath) + '.zip')
    finally:
        env.close() # close env even if training fails

    modelFile = modelPath.with_suffix('.zip')
    saveTrainingRecord(scenario, timesteps, seed, modelFile)
    return modelFile


def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['low', 'medium', 'high'], default='medium')
    parser.add_argument('--timesteps', type=int, default=100000)
    parser.add_argument('--episode-seconds', type=int, default=3600)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parseArgs()

    trainModel(
        scenario=args.scenario,
        timesteps=args.timesteps,
        episodeSeconds=args.episode_seconds,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
