# update to chceck new repo
import importlib.metadata
import shutil
import subprocess
import sys
import torch
from sumo_setup import ensureSumoHome

sumoHome = ensureSumoHome()
from project_paths import DEFAULT_BASE_ROUTE, DEFAULT_NET, requireExampleFiles

def main():
    # version checks ..recheck output
    print('Python:', sys.version.split()[0])
    print('SUMO_HOME:', sumoHome)
    print('SUMO-RL:', importlib.metadata.version('sumo-rl'))
    print('Stable-Baselines3:', importlib.metadata.version('stable-baselines3'))

    sumoBinary = shutil.which('sumo') # get sumo executable in PATH
    sumoGuiBinary = shutil.which('sumo-gui')
    print('sumo executable:', sumoBinary)
    print('sumo-gui executable:', sumoGuiBinary)

    # check installed SUMO version 
    if sumoBinary:
        result = subprocess.run(
            [sumoBinary, '--version'],
            capture_output=True,
            text=True,
            check=False,
        )

    # for DQN training..cuda check
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))

    # check that both example xml files are available
    requireExampleFiles()
    print('Base route:', DEFAULT_BASE_ROUTE)
    print('\nSetup check good...')

if __name__ == '__main__':
    main()
