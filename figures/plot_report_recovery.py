"""Plot the preselected first recovery trace without rerunning the simulator."""
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def load_trace(path):
    with np.load(path) as saved:
        return {name:saved[name] for name in saved.files}


def draw(results, output):
    frozen=json.loads((results/'frozen_sampling.json').read_text())
    label='stage_cost_500'
    assert label=='stage_cost_500'
    assert frozen['labels'][label]==frozen['labels']['B_selected_500']
    trace_metadata=json.loads((results/'traces/metadata.json').read_text())
    adaptive_path=results/'traces'/f'{label}_recovery.npz'
    fixed_path=results/'traces/fixed_25_recovery.npz'
    adaptive,fixed=load_trace(adaptive_path),load_trace(fixed_path)
    np.testing.assert_array_equal(adaptive['disturbance'],fixed['disturbance'])
    assert len(adaptive['period'])==len(fixed['period'])==2000
    assert trace_metadata['conditions']['recovery']['trial']==1
    config=frozen['labels'][label]
    time=np.arange(2000)*.01
    rates=100/adaptive['period']
    changes=np.flatnonzero(np.r_[False,rates[1:]!=rates[:-1]])
    upward=[int(tick) for tick in changes if tick>=500 and rates[tick]==50.]
    change=upward[0]
    first_report=int(np.flatnonzero(adaptive['attempt'] & (np.arange(2000)>change))[0])
    window=(time>=4.)&(time<=12.)

    plt.rcParams.update({'font.size':8.5,'axes.labelsize':8.5,'xtick.labelsize':8,
                         'ytick.labelsize':8,'svg.fonttype':'none'})
    blue,orange,gray='#315F8A','#B66B35','#73818A'
    figure,axes=plt.subplots(5,1,figsize=(6.3,7.35),sharex=True,
        gridspec_kw={'height_ratios':[.65,1.25,.75,1.15,1.15]},layout='constrained')
    axes[0].step(time,adaptive['disturbance'],where='post',color=gray,lw=.8)
    axes[0].set_ylabel('External force\n(N)')
    axes[0].axhline(0,color='black',lw=.5,alpha=.4)

    axes[1].plot(time,adaptive['score'],color=blue,lw=1.25,zorder=4)
    for boundary,hysteresis in zip(config['boundaries'],config['hysteresis']):
        axes[1].axhline(boundary,color=gray,ls='--',lw=.8,alpha=.85)
        axes[1].axhline(boundary*(1-hysteresis),color=gray,ls=':',lw=.85,alpha=.85)
    axes[1].set_yscale('log')
    lowest=min(boundary*(1-hysteresis) for boundary,hysteresis in
               zip(config['boundaries'],config['hysteresis']))
    axes[1].set_ylim(lowest*.65,float(adaptive['score'][window].max())*1.45)
    axes[1].set_ylabel('Semantic distance\n(log scale)')
    axes[1].legend(handles=[Line2D([],[],color=gray,ls='--',label='Increase boundary'),
                           Line2D([],[],color=gray,ls=':',label='Decrease boundary')],
                   loc='upper right',frameon=False,fontsize=7,ncol=2)

    for trace,color in ((adaptive,blue),(fixed,orange)):
        axes[2].step(time,100/trace['period'],where='post',color=color,lw=1.15)
        axes[3].plot(time,np.rad2deg(trace['true_state'][:,2]),color=color,lw=1.2)
        axes[3].plot(time,np.rad2deg(trace['estimate'][:,2]),color=color,lw=.85,ls='--')
        axes[4].plot(time,100*trace['true_state'][:,0],color=color,lw=1.2)
        axes[4].plot(time,100*trace['estimate'][:,0],color=color,lw=.85,ls='--')
    axes[2].set(ylabel='Installed rate\n(Hz)',yticks=[15,20,25,50],ylim=(10,55))
    axes[2].annotate(f'50 Hz from {change*.01:.2f} s',xy=(change*.01,50),
        xytext=(6.3,36),arrowprops=dict(arrowstyle='->',lw=.7,color=blue),
        color=blue,fontsize=7.5,ha='center')
    axes[3].set_ylabel(r'Angle error $\theta$'+'\n(degrees)')
    axes[4].set(ylabel=r'Position error $x$'+'\n(cm)',xlabel='Time (s)')
    for axis,tolerance in ((axes[3],np.rad2deg(.01)),(axes[4],2.)):
        axis.axhspan(-tolerance,tolerance,color='#6F9C79',alpha=.09,zorder=0)
        axis.axhline(tolerance,color='#6F9C79',ls=':',lw=.7,alpha=.8)
        axis.axhline(-tolerance,color='#6F9C79',ls=':',lw=.7,alpha=.8)
        axis.axhline(0,color='black',lw=.5,alpha=.35)
        values=np.r_[axis.lines[0].get_ydata()[window],axis.lines[2].get_ydata()[window]]
        extent=max(float(np.max(np.abs(values))),tolerance*1.25)*1.12
        axis.set_ylim(-extent,extent)
    for axis in axes:
        axis.axvspan(5.,5.5,color=orange,alpha=.10,zorder=0)
        axis.set_xlim(4,12)
        axis.grid(alpha=.15,lw=.6)
        axis.spines[['top','right']].set_visible(False)
    figure.legend(handles=[Line2D([],[],color=blue,label='Expected cost, target 500'),
                           Line2D([],[],color=orange,label='Fixed 25 Hz'),
                           Line2D([],[],color='black',label='True state'),
                           Line2D([],[],color='black',ls='--',label='Estimate')],
        loc='outside upper center',ncol=2,frameon=False,fontsize=8,
        title='First paired recovery trial',title_fontsize=9)
    stem='experiment_1_recovery_response'
    for suffix in ('png','svg'):
        figure.savefig(output/f'{stem}.{suffix}',dpi=240,facecolor='white')
    plt.close(figure)
    metadata=dict(selection='Development-selected 500-budget representative and first paired assessment trial, independent of the outcome.',
        label=label,reference='fixed_25',seed=trace_metadata['conditions']['recovery']['seed'],
        shown_interval_seconds=[4,12],push_interval_seconds=[5,5.5],
        upward_rate_change_seconds=change*.01,first_report_after_change_seconds=first_report*.01,
        report_at_rate_change=bool(adaptive['attempt'][change]),
        rate_changes_seconds=[dict(time=float(tick*.01),rate_hz=float(rates[tick]))
            for tick in changes if 400<=tick<=1200],
        physical_delays_seconds=0,score='Actual frozen expected-stage-cost policy score, not the common diagnostic representation.',
        boundaries=config['boundaries'],hysteresis=config['hysteresis'],dwell_ticks=config['dwell'],
        input_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (adaptive_path,fixed_path)})
    (output/f'{stem}_metadata.json').write_bytes((json.dumps(metadata,indent=2)+'\n').encode('utf-8'))
