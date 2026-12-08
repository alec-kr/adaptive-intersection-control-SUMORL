# evaluate all 3 models against the fix time controllre
import argparse

import numpy as np
import pandas as pd
from stable_baselines3 import DQN

from env_factory import makeEnv
from project_paths import MODELS_DIR, RESULTS_DIR, ROUTES_DIR

scenarios = ['low', 'medium', 'high']
trainingSeeds = [42, 123, 456] # fixed seeds used to train the 3 models

# main metrics for eval
metrics = [
    'avg_queue',
    'avg_waiting_time',
    'avg_speed',
    'vehicles_passed',
    'total_reward',
]

# run an episode of the sim
def runEpisode(routeFile, seed, numSeconds, controller, model=None):
    fixedTime = controller == 'fixed' # check which controller to use for this episode

    env = makeEnv( # use the same env settings for both controllers. no GUI for eval
        routeFile=routeFile,
        numSeconds=numSeconds,
        seed=seed,
        fixedTs=fixedTime,
        useGui=False,
    )

    queueValues = [] # store queue length at each env step
    waitingValues = [] # store avg wait time at each env step
    speedValues = [] # store avg speed at each env step
    totalReward = 0.0 # accumulate reward for whole episode

    try:
        observation, info = env.reset(seed=seed) # reset env with current evaluation seed
        terminated = False # flags to end episode
        truncated = False

        while not (terminated or truncated): # continue until episode is finished
            if fixedTime:
                action = 0
            else:
                action, state = model.predict(observation, deterministic=True) # use model prediction without exploration
                action = int(action) # convert model output to integer action

            observation, reward, terminated, truncated, info = env.step(action) # apply action and get new observation and metrics

            totalReward += float(reward) # sum reward from all steps
            queueValues.append(float(info.get('system_total_stopped', 0.0))) # stopped vehicles used as queue length
            waitingValues.append(float(info.get('system_mean_waiting_time', 0.0))) # avg waiting time from current step
            speedValues.append(float(info.get('system_mean_speed', 0.0))) # avg vehicle speed from current step

        result = {
            'avg_queue': float(np.mean(queueValues)), # avg across the episode
            'avg_waiting_time': float(np.mean(waitingValues)), # avg of mean waiting times
            'avg_speed': float(np.mean(speedValues)), # avg of speeds
            'vehicles_passed': int(info.get('system_total_arrived', 0)), # total vehicles that finished their routes
            'vehicles_departed': int(info.get('system_total_departed', 0)), # total vehicles that entered the network
            'vehicles_pending': int(info.get('system_total_pending', 0)), # vehicles that have not entered yet
            'total_reward': totalReward, # total reward instead of avg
        }
        return result
    
    finally:
        env.close() # close env even if eval fails

def buildSummary(data):
    rows = []

    for scenario in scenarios: # calculate results for each traffic level
        for controller in ['fixed', 'rl']:
            part = data[(data['scenario'] == scenario) & (data['controller'] == controller)] # filter rows for current scenario and controller

            row = {
                'scenario': scenario,
                'controller': controller,
                'runs': len(part), # number of episodes included in this group
            }

            # mean and std across all runs
            for metric in metrics:
                row[metric + '_mean'] = part[metric].mean() # average metric across matching runs
                row[metric + '_std'] = part[metric].std() # sample standard deviation across runs

            rows.append(row)

    return pd.DataFrame(rows)

def buildPerModelSummary(data, seeds):
    rows = [] # each row for separate model

    for trainingSeed in seeds: # summarize each trained model separately
        for scenario in scenarios:
            part = data[
                (data['controller'] == 'rl') # only include RL evaluation runs
                & (data['training_seed'] == str(trainingSeed))
                & (data['scenario'] == scenario) # filter for current traffic scenario
            ]

            row = {
                'training_seed': trainingSeed,
                'scenario': scenario,
                'runs': len(part), # number of eval runs for this model and scenario
            }

            for metric in metrics:
                row[metric + '_mean'] = part[metric].mean() # avg for this particular model
                row[metric + '_std'] = part[metric].std() # std across this model's eval runs

            rows.append(row)

    return pd.DataFrame(rows)

def percentChange(oldValue, newValue):
    if oldValue == 0:  # no div by zero
        return 0.0

    return ((newValue - oldValue) / oldValue) * 100.0 # percentage change relative to baseline value...REcHECK

def buildImprovementTable(summary):
# to compare various rl scenarios against FT controller in a DF > csv.
    rows = []

    for scenario in scenarios:
        fixed = summary[(summary['scenario'] == scenario) & (summary['controller'] == 'fixed')].iloc[0] # get fixed time results for scenario
        rl = summary[(summary['scenario'] == scenario) & (summary['controller'] == 'rl')].iloc[0] # get combined RL results

        queueChange = percentChange(fixed['avg_queue_mean'], rl['avg_queue_mean']) # compare avg queue lengths
        waitingChange = percentChange(fixed['avg_waiting_time_mean'], rl['avg_waiting_time_mean']) # compare avg waiting times
        speedChange = percentChange(fixed['avg_speed_mean'], rl['avg_speed_mean']) # compare avg vehicle speeds
        throughputChange = percentChange(fixed['vehicles_passed_mean'], rl['vehicles_passed_mean']) # compare num of vehicles passed

        rows.append({
            'scenario': scenario,
            'queue_reduction_pct': -queueChange,  # negate change so a smaller queue gives positive reduction
            'waiting_time_reduction_pct': -waitingChange,  # lower waiting time is also an improvement
            'speed_increase_pct': speedChange,  # positive change means higher speed
            'throughput_increase_pct': throughputChange,  # positive change means more vehicles passed
        })

    return pd.DataFrame(rows)

def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=100000) # timesteps used for training
    parser.add_argument('--episodes', type=int, default=10) # number of evals to use
    parser.add_argument('--seconds', type=int, default=3600) # sim duration for each test
    parser.add_argument('--train-seeds', nargs='+', type=int, default=trainingSeeds) # select from specified seeds array
    return parser.parse_args()

def main():
    args = parseArgs()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = [] # store results from all evaluation episodes
    evaluationSeeds = []

    # use same 10 eval seeds for fixed and RL. fair comparison
    for number in range(args.episodes):
        evaluationSeeds.append(1000 + number)  # start eval seeds at 1000

    print('Evaluation seeds:', evaluationSeeds)

    # fixed time baseline only needs one run per eval seed
    for scenario in scenarios:
        routeFile = ROUTES_DIR / f'{scenario}.rou.xml' # get route file for current traffic demand

        if not routeFile.exists(): # error check for routes
            raise FileNotFoundError(str(routeFile) + ' does not exist. run python src/make_scenarios.py or follow steps in README.')

        for evaluationSeed in evaluationSeeds:
            result = runEpisode(routeFile, evaluationSeed, args.seconds, 'fixed') # run baseline for current eval seed

            result['scenario'] = scenario
            result['controller'] = 'fixed'
            result['training_seed'] = 'fixed'
            result['evaluation_seed'] = evaluationSeed
            rows.append(result)

            print(
                scenario, '| fixed | eval seed=', evaluationSeed,
                '| queue=', round(result['avg_queue'], 2),
                '| wait=', round(result['avg_waiting_time'], 2),
                '| passed=', result['vehicles_passed']
            )

    # evaluate each trained model using same traffic scenarios and eval seeds
    for trainingSeed in args.train_seeds:
        modelFile = MODELS_DIR / f'dqn_medium_{args.timesteps}_seed{trainingSeed}.zip' # model trained on medium traffic

        if not modelFile.exists(): # model file err check
            raise FileNotFoundError(str(modelFile) + ' notfound. run python src/train_final.py or refer to README')

        model = DQN.load(modelFile, device='auto') # load the trained DQN for this seed

        for scenario in scenarios: # test same model on all traffic levels
            routeFile = ROUTES_DIR / f'{scenario}.rou.xml'

            for evaluationSeed in evaluationSeeds:
                result = runEpisode(routeFile, evaluationSeed, args.seconds, 'rl', model) # run RL controller with current test seed

                result['scenario'] = scenario
                result['controller'] = 'rl'
                result['training_seed'] = str(trainingSeed)
                result['evaluation_seed'] = evaluationSeed
                rows.append(result)

                print(
                    scenario, '| rl seed=', trainingSeed,
                    '| eval seed=', evaluationSeed,
                    '| queue=', round(result['avg_queue'], 2),
                    '| wait=', round(result['avg_waiting_time'], 2),
                    '| passed=', result['vehicles_passed']
                )

    rawData = pd.DataFrame(rows) # one row per eval episode
    summary = buildSummary(rawData) # aggregate fixed and RL results by scenario
    perModel = buildPerModelSummary(rawData, args.train_seeds) # separate summary for each trained model
    improvements = buildImprovementTable(summary) # compare RL averages against fixed time averages

    rawFile = RESULTS_DIR / 'final_evaluation_raw.csv'
    summaryFile = RESULTS_DIR / 'final_summary.csv'
    perModelFile = RESULTS_DIR / 'final_per_model_summary.csv'
    improvementFile = RESULTS_DIR / 'final_improvements.csv'

    # write all final values to csv so report numbers can be checked
    rawData.to_csv(rawFile, index=False) # save individual episode results
    summary.to_csv(summaryFile, index=False) # save combined mean and std values
    perModel.to_csv(perModelFile, index=False) # save results grouped by training seed
    improvements.to_csv(improvementFile, index=False) # save percentage changes

    # print mean and improvements to terminal
    print('\nFinal mean +/- standard deviation results:')
    print(summary.to_string(index=False))

    print('\nPercentage improvement of RL over fixed-time control:')
    print(improvements.to_string(index=False))

    print('\nSaved:')
    print(rawFile)
    print(summaryFile)
    print(perModelFile)
    print(improvementFile)

if __name__ == '__main__':
    main()
