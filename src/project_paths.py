from pathlib import Path
from sumo_setup import ensureSumoHome
# set $SUMO_HOME
ensureSumoHome()
import sumo_rl

#todo ensure fixed sumo-rl version on execute

PROJECT_ROOT = Path(__file__).resolve().parents[1] # project root is one level above this ./src
ROUTES_DIR = PROJECT_ROOT / 'routes' # generated traffic scenario files
MODELS_DIR = PROJECT_ROOT / 'models' # saved DQN models
OUTPUTS_DIR = PROJECT_ROOT / 'outputs' # training logs and records
RESULTS_DIR = PROJECT_ROOT / 'results' # evaluation csv files and plots

# get single intersection files from sumo-rl
SUMO_RL_DIR = Path(sumo_rl.__file__).resolve().parent # get installed sumo-rl location
EXAMPLE_DIR = SUMO_RL_DIR / 'nets' / '2way-single-intersection'

DEFAULT_NET = EXAMPLE_DIR / 'single-intersection.net.xml'
DEFAULT_BASE_ROUTE = EXAMPLE_DIR / 'single-intersection-vhvh.rou.xml' # original traffic flow definitions


def requireExampleFiles():
    missingFiles = [] # store files that are missing and print

    if not DEFAULT_NET.exists():
        missingFiles.append(DEFAULT_NET)

    if not DEFAULT_BASE_ROUTE.exists():
        missingFiles.append(DEFAULT_BASE_ROUTE)

    if missingFiles:
        message = '\n'.join(str(path) for path in missingFiles) # list missing file paths in error message
        raise FileNotFoundError(
            'files not found:\n'
            + message
            + '\nensure sumo-rl==1.4.5 and check README'
        )
