import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from project_paths import RESULTS_DIR

scenarios = ['low', 'medium', 'high'] # enforce same order of traffic levels in all plots

# name,title, y label
plots = [
    ('avg_queue', 'Average Queued Vehicles', 'Vehicles Queued'),
    ('avg_waiting_time', 'Average Waiting Time', 'Seconds'),
    ('avg_speed', 'Average Vehicle Speed', 'Speed (m/s)'),
    ('vehicles_passed', 'Vehicles Passed', '# Vehicles'),
]

def getValues(summary, controller, metric):
    means = [] # store avgs for each traffic scenario
    standardDeviations = [] # store std for error bars

    for scenario in scenarios:
        row = summary[(summary['scenario'] == scenario) & (summary['controller'] == controller)].iloc[0] # get row for current scenario and controller
        means.append(row[metric + '_mean']) # use mean calculated during evaluation
        standardDeviations.append(row[metric + '_std']) # use std calculated during evaluation

    return means, standardDeviations

def makePlot(summary, metric, title, yLabel):
    fixedMeans, fixedStd = getValues(summary, 'fixed', metric) # get fixed time avg and std values
    rlMeans, rlStd = getValues(summary, 'rl', metric) # get RL avg and std values

    xPositions = np.arange(len(scenarios)) # one x position for each traffic level
    barWidth = 0.35 # width of individual bar

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        xPositions - barWidth / 2,
        fixedMeans,
        barWidth,
        yerr=fixedStd,
        capsize=4,
        label='Fixed Time',
    )

    ax.bar(
        xPositions + barWidth / 2,
        rlMeans,
        barWidth,
        yerr=rlStd,
        capsize=4,
        label='RL',
    )

    ax.set_title(title)
    ax.set_xlabel('Traffic Demand')
    ax.set_ylabel(yLabel)
    ax.set_xticks(xPositions)
    ax.set_xticklabels(['Low', 'Medium', 'High'])
    ax.legend()

    plt.tight_layout() #so labels fit in plot

    outputFile = RESULTS_DIR / f'{metric}.png'
    plt.savefig(outputFile, dpi=180) #recheck dpi
    plt.close()

    print('Saved:', outputFile)

def main():
    summaryFile = RESULTS_DIR / 'final_summary.csv' # use summary from final eval

    if not summaryFile.exists(): # summary file err check. 
        raise FileNotFoundError(str(summaryFile) + ' not found. run python src/evaluate_final.py or recheck README')

    summary = pd.read_csv(summaryFile) # load eval means and std values

    # one plot for each final metric
    for metric, title, yLabel in plots:
        makePlot(summary, metric, title, yLabel)

if __name__ == '__main__':
    main()
