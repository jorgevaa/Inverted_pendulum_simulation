"""Scientific plots for the independently assessed task-region extension."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from control_experiments.disturbances import CONDITIONS


NAMES=dict(amplitude_uniform='Uniform amplitude',amplitude_recent='Recent amplitude',
           stage_cost='Expected stage cost',amplitude_cost='Amplitude + cost',
           task_exceedance='Task exceedance',violation_duration='Violation duration',
           predicted_violation='Predicted violation')
COLORS=dict(amplitude_uniform='#8D9599',amplitude_recent='#A8AFB3',
            stage_cost='#202C35',amplitude_cost='#826F89',task_exceedance='#315F8A',
            violation_duration='#B66B35',predicted_violation='#29856A')


def save(figure,directory,name):
    figure.savefig(directory/(name+'.png'),dpi=200,bbox_inches='tight')
    figure.savefig(directory/(name+'.svg'),bbox_inches='tight')
    plt.close(figure)


def frontier(directory,summary):
    from control_experiments.cost_matching import FEATURES
    features=FEATURES
    figure,axes=plt.subplots(1,3,figsize=(6.3,4.5),layout='constrained')
    for axis,condition in zip(axes,CONDITIONS):
        cells=summary[condition]
        for prefix,style,color,label in [('fixed_','-','#ADB3B6','Periodic'),
                                         ('startup_','--','#60696F','Common initialization')]:
            points=sorted((cell['means']['sensor_controller_transmissions'],cell['means']['control_cost'])
                for name,cell in cells.items() if name.startswith(prefix) and cell['failures']==0
                and 250<=cell['means']['sensor_controller_transmissions']<=1050)
            if points:
                axis.plot(*np.array(points).T,style,color=color,lw=1,label=label)
        for feature in features:
            for budget,marker in ((350,'o'),(500,'s')):
                cell=cells[f'{feature}_{budget}']
                if cell['failures']:
                    continue
                axis.scatter(cell['means']['sensor_controller_transmissions'],cell['means']['control_cost'],
                    facecolors=COLORS[feature] if budget==350 else 'none',
                    edgecolors=COLORS[feature],marker=marker,s=42 if budget==350 else 58,
                    label=NAMES[feature] if budget==350 else None,zorder=3)
        axis.set(title=condition.capitalize(),xlim=(250,1050),xticks=(300,600,900))
        axis.grid(alpha=.18)
    figure.supylabel('Full-horizon control cost J',fontsize=9)
    handles,labels=axes[0].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=7.2,
                  title='Sensor-controller transmissions per trial',title_fontsize=9)
    figure.suptitle('Fresh paired assessment: circles 350, squares 500',fontsize=9.5)
    save(figure,directory,'task_feature_frontier')
