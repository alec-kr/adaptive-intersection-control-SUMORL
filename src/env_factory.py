from sumo_setup import ensureSumoHome
ensureSumoHome()
from sumo_rl import SumoEnvironment
from project_paths import DEFAULT_NET, OUTPUTS_DIR

# extend original env with extra vehicle counters and funcs
class ProjectSumoEnvironment(SumoEnvironment):
    def __init__(self, *args, **kwargs):
        # add counters because sumo-rl 1.4.5 does not include them
        self.totalArrived = 0 # vehicles that reached destination so far
        self.totalDeparted = 0 # vehicles that entered simulation so far
        super().__init__(*args, **kwargs) # initialize original SUMO env

    def reset(self, seed=None, **kwargs):
        # reset counters for each new episode/sim
        self.totalArrived = 0
        self.totalDeparted = 0
        return super().reset(seed=seed, **kwargs) # reset original env as well

    def _sumo_step(self):
        # move the SUMO simulation forward by one step
        self.sumo.simulationStep()

        self.totalArrived += self.sumo.simulation.getArrivedNumber()  # add vehicles that arrived in this step
        self.totalDeparted += self.sumo.simulation.getDepartedNumber()  # add vehicles that departed in this step

    def _get_system_info(self):
        info = super()._get_system_info()  # get existing metrics from sumo-rl

        # add throughput values used in the final evaluation
        info['system_total_arrived'] = self.totalArrived
        info['system_total_departed'] = self.totalDeparted
        info['system_total_pending'] = len(self.sumo.simulation.getPendingVehicles())

        return info

def combinedReward(trafficSignal):
    # get waiting time change..lower waiting should give better reward
    currentWait = sum(trafficSignal.get_accumulated_waiting_time_per_lane()) / 100.0 # scale waiting time across lanes
    waitingReward = trafficSignal.last_measure - currentWait # positive if waiting time decreased since last measurement
    trafficSignal.last_measure = currentWait # save current value for next reward calculation

    # negative queue reward because smaller queue isbetter
    queueReward = -trafficSignal.get_total_queued()

    # 70% waiting time and 30% queue size
    reward = (0.7 * waitingReward) + (0.3 * queueReward)
    return reward

def makeEnv(routeFile, numSeconds=3600, seed=42, fixedTs=False, useGui=False, outputName=None):
    outCsv = None

    if outputName:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        outCsv = str(OUTPUTS_DIR / outputName)

    # slow down gui so it is easier to watch during demo
    if useGui:
        extraSumoOptions = '--delay 100' # 100 ms delay between simulation steps
    else:
        extraSumoOptions = '--no-step-log' # disable step log for non-gui runs

    env = ProjectSumoEnvironment(
        net_file=str(DEFAULT_NET), # use same intersection for all scenarios
        route_file=str(routeFile), # traffic demand file for current scenario
        out_csv_name=outCsv,
        single_agent=True, # one RL agent for the traffic signal
        use_gui=useGui,
        num_seconds=numSeconds, # duration of each episode in seconds
        delta_time=5, # time between agent decisions in seconds
        yellow_time=2, # yellow phase lasts 2 seconds
        min_green=5, # minimum green time in seconds
        reward_fn=combinedReward, # use waiting time and queue reward above
        sumo_seed=seed, # seed used by SUMO ...readjust
        fixed_ts=fixedTs, # true for fixed time baseline and false for RL
        sumo_warnings=False, # no warning msgs in terminal
        add_system_info=True, # include traffic metrics in info
        add_per_agent_info=True, # include traffic signal metrics in info
        additional_sumo_cmd=extraSumoOptions,
    )

    return env
