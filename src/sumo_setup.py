import os
import sys
from pathlib import Path

def ensureSumoHome():
    # SUMO-RL needs SUMO_HOME before import
    currentHome = os.environ.get('SUMO_HOME') # check if SUMO_HOME is set

    if currentHome:
        sumoHome = Path(currentHome).expanduser().resolve() # expand and resolve existing path
    else: # do setup or err
        try:
            import sumo # try to use installed sumo python package
            sumoHome = Path(sumo.SUMO_HOME).resolve() # get SUMO_HOME from package instead
            os.environ['SUMO_HOME'] = str(sumoHome) # set env variable for sumo-rl
        except Exception as error:
            raise RuntimeError('CHECK $SUMO_HOME path') from error  # stop setup if SUMO_HOME cannot be determined

    # add the SUMO tools folder if if exist
    toolsFolder = sumoHome / 'tools' # location of SUMO python tools
    if toolsFolder.exists() and str(toolsFolder) not in sys.path: # prevent path adding issue more than once
        sys.path.append(str(toolsFolder)) # make SUMO tools available to python imports

    return sumoHome
