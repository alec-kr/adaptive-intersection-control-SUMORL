import argparse
import numpy as np
from env_factory import makeEnv
from project_paths import ROUTES_DIR

def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['low', 'medium', 'high'], default='medium')
    parser.add_argument('--seconds', type=int, default=600) #simulation duration in sec
    parser.add_argument('--seed', type=int, default=42) 
    parser.add_argument('--gui', action='store_true')
    return parser.parse_args()

def main():
    args = parseArgs()
    routeFile = ROUTES_DIR / f'{args.scenario}.rou.xml' #get route file for secianrio

    if not routeFile.exists():  # check if routes were generated first
        raise FileNotFoundError(str(routeFile) + ' does not exist. run python src/make_scenarios.py')

    # test env
    env = makeEnv(
        routeFile=routeFile,
        numSeconds=args.seconds,
        seed=args.seed,
        fixedTs=False,
        useGui=args.gui,
    )

    try:
        observation, info = env.reset(seed=args.seed)

        # check dimensions and actions
        print('Observation shape:', np.asarray(observation).shape)
        print('Action space:', env.action_space)
        print('Initial info keys:', sorted(info.keys()))

        totalReward = 0.0
        steps = 0
        terminated = False
        truncated = False

        # check random actions
        while not (terminated or truncated):
            action = env.action_space.sample()  #pick random action from action space
            observation, reward, terminated, truncated, info = env.step(action)

            totalReward += float(reward) # accumulate reward
            steps += 1

        print('\nSmoke test finished.')
        print('Environment steps:', steps)
        print('Total reward:', round(totalReward, 3))
        print('Final arrived vehicles:', info.get('system_total_arrived')) #vehicles that reach their destination
        print('Final departed vehicles:', info.get('system_total_departed')) #vehicles that enter the simulation
        print('Final pending vehicles:', info.get('system_total_pending')) #vehicles still waiting to enter
        print('Final stopped vehicles:', info.get('system_total_stopped'))
        print('Final mean waiting time:', info.get('system_mean_waiting_time'))
    finally:
        env.close()  # close env even if failure

if __name__ == '__main__':
    main()
