import argparse
from train_dqn import trainModel

trainingSeeds = [42, 123, 456]

def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['low', 'medium', 'high'], default='medium') # train on medium traffic by default
    parser.add_argument('--timesteps', type=int, default=100000) # number of timesteps per model
    parser.add_argument('--episode-seconds', type=int, default=3600) # duration of each episode in seconds
    parser.add_argument('--seeds', nargs='+', type=int, default=trainingSeeds) # allow list of training seeds from command line
    return parser.parse_args()


def main():
    args = parseArgs()

    print('Final training seeds:', args.seeds)
    print('Training scenario:', args.scenario)
    print('Timesteps per model:', args.timesteps)

    for seed in args.seeds: # train each model separately
        trainModel(
            scenario=args.scenario,
            timesteps=args.timesteps,
            episodeSeconds=args.episode_seconds,
            seed=seed # only change random seed for each model
        )

    print('\n!!!!!Final training complete!!!!!')


if __name__ == '__main__':
    main()
