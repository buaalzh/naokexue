"""Evidence-led figure layouts; all quantitative panels use packaged observations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import t
from sklearn.metrics import roc_curve, roc_auc_score

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'savefig.dpi':600})

MODES=[0,1,4,5]
STYLES={0:'-',1:'--',3:(0,(1,1)),4:'-',5:':'}
SHORT={0:'Ref.',1:'Full',3:'Mean',4:'Cent.',5:'Reas.'}
MARKERS={0:'o',1:'s',3:'^',4:'D',5:'v'}


def label(ax,letter,title=None):
    ax.text(-.14,1.10,letter,transform=ax.transAxes,fontweight='bold',fontsize=11,va='bottom')
    if title:
        ax.text(0,1.10,title,transform=ax.transAxes,fontsize=9,va='bottom')


def arrow(ax,start,end,color='#50555B',rad=0,lw=1.1):
    ax.add_patch(FancyArrowPatch(start,end,connectionstyle=f'arc3,rad={rad}',
        arrowstyle='-|>',mutation_scale=8,linewidth=lw,color=color))


def neuron(ax,x,y,scale=1,color='#50555B',apical=True):
    """Population glyph with soma, basal branches and an apical tuft."""
    s=scale
    ax.add_patch(Polygon([(x-.035*s,y-.025*s),(x+.035*s,y-.025*s),(x,y+.03*s)],
                         facecolor='white',edgecolor=color,lw=1.2,zorder=4))
    if apical:
        ax.plot([x,x],[y+.03*s,y+.14*s],color=color,lw=1.1)
        for dx,dy in [(-.055,.18),(-.025,.20),(.027,.20),(.057,.18)]:
            ax.plot([x,x+dx*s],[y+.12*s,y+dy*s],color=color,lw=.9)
    for dx in [-.06,.06]:
        ax.plot([x+np.sign(dx)*.025*s,x+dx*s],[y-.013*s,y-.065*s],color=color,lw=.9)
    ax.plot([x,x],[y-.025*s,y-.085*s],color=color,lw=1)


def save(fig,name,axes=None,ids=None,row_groups=None):
    from matplotlib.text import Text
    for artist in fig.findobj(Text):
        artist.set_color('#25282B')
        if artist.get_fontsize()<9:artist.set_fontsize(9)
    fig.canvas.draw()
    opts={}
    if axes is not None:opts.update(axes=axes,panel_ids=ids,row_groups=row_groups)
    require_matplotlib_panel_alignment(fig,json_out=QA/(name+'.alignment.json'),
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=axes is None,
        strict=True,**opts)
    fig.savefig(FIG/f'{name}.pdf')
    fig.savefig(FIG/f'{name}.svg')
    fig.savefig(FIG/f'{name}.png',dpi=600)
    plt.close(fig)


def circuit_previous():
    fig,axs=plt.subplots(2,2,figsize=(174/25.4,143/25.4))
    fig.subplots_adjust(left=.085,right=.965,bottom=.07,top=.90,wspace=.32,hspace=.58)
    a,b,c,d=axs.flat
    for ax,ch,title in zip(axs.flat,'abcd',['Circuit','Event-triggered plasticity',
                                         'Afferent allocation','Training and evaluation']):
        ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');label(ax,ch,title)
    pos={'I1':(.26,.11),'I2':(.73,.11),'H1':(.26,.43),'H2':(.73,.43),'O':(.5,.76)}
    for source in ['I1','I2']:
        for target in ['H1','H2']:
            x,y=pos[source];u,v=pos[target]
            arrow(a,(x,y+.035),(u,v-.045),COLORS[1],lw=1.1)
    for source in ['H1','H2']:
        x,y=pos[source]
        side=1 if x<.5 else -1
        arrow(a,(x+.03*side,y-.005),(.5-.035*side,.73),COLORS[0],lw=1)
    for key,(x,y) in pos.items():
        neuron(a,x,y,.68,COLORS[1] if key.startswith('I') else COLORS[0],apical=not key.startswith('I'))
    a.text(.10,.11,'I1',ha='center',va='center');a.text(.89,.11,'I2',ha='center',va='center')
    a.text(.10,.43,'H1',ha='center',va='center');a.text(.89,.43,'H2',ha='center',va='center')
    a.text(.5,.66,'O',ha='center',va='center')
    arrow(a,(.47,.74),(.22,.55),COLORS[4],rad=.64)
    arrow(a,(.53,.74),(.77,.55),COLORS[4],rad=-.64)
    a.text(.5,.99,'Teacher',ha='center',va='bottom')
    arrow(a,(.5,.99),(.5,.90),COLORS[4])
    a.text(.01,.93,'Burst\nfeedback',ha='left',va='center',linespacing=1.25)
    a.text(.5,-.10,'500 neurons per population',ha='center')

    # Draw the intervention at a basal afferent and then align the event marks.
    neuron(b,.78,.72,1.2)
    for yy,target in zip([.62,.74,.86],[(.708,.642),(.726,.669),(.742,.694)]):
        arrow(b,(.06,yy),target,COLORS[1],lw=.85)
    b.add_patch(Circle((.726,.669),.025,fill=False,ec=COLORS[4],lw=1.2))
    b.text(.06,.97,'Presynaptic traces',ha='left')
    b.text(.05,.50,r'$v_j=\eta_j\widetilde z_j$',fontsize=13)
    b.text(.73,.48,'Added term',ha='center',fontsize=9)
    b.plot([.08,.94],[.29,.29],color='#9EA4A9',lw=.65)
    b.vlines([.31,.73],.29,.40,color=[COLORS[4],COLORS[0]],lw=1.4)
    b.text(.31,.20,'First spike',ha='center',va='top')
    b.text(.74,.20,'Second spike',ha='center',va='top')
    b.text(.31,.065,'Original + added',ha='center',va='top',fontsize=9)
    b.text(.78,.065,'Original',ha='center',va='top',fontsize=9)

    illustrative=np.array([.8,.25,.65,.1,.55,.35])
    mu=illustrative.mean()
    vectors={1:illustrative,3:np.full(6,mu),4:illustrative-mu,5:np.roll(illustrative,3)-mu}
    formulas={1:r'$\delta v$',3:r'$\delta\mu\mathbf{1}$',4:r'$\delta(v-\mu\mathbf{1})$',5:r'$\delta(Pv-\mu\mathbf{1})$'}
    for yy,mode in zip([.87,.64,.41,.18],[1,3,4,5]):
        c.text(0,yy,NAMES[mode],va='center')
        c.plot([.46,.98],[yy,yy],color='#B7BCC0',lw=.65)
        for xx,value in zip(np.linspace(.48,.96,6),vectors[mode]):
            c.plot([xx,xx],[yy,yy+.17*value],color=COLORS[mode],lw=1.6)
    c.text(.5,-.07,'Schematic increments before clipping',ha='center',fontsize=9)

    d.plot([.04,.45],[.83,.83],color=COLORS[0],lw=3)
    d.plot([.52,.93],[.83,.83],color=COLORS[0],lw=3)
    d.text(.24,.95,'Stage 1',ha='center');d.text(.72,.95,'Stage 2',ha='center')
    d.text(.24,.72,'2,000 inputs',ha='center');d.text(.72,.72,'2,000 inputs',ha='center')
    d.plot([.47,.49],[.79,.87],color=COLORS[0],lw=1)
    d.text(.5,.56,'Weight-only restart',ha='center')
    d.plot([.485,.485],[.78,.63],color='#8B9298',lw=.7)
    arrow(d,(.93,.78),(.82,.37),color='#8B9298',rad=-.15)
    d.text(.5,.30,'Frozen evaluation',ha='center')
    d.text(.5,.16,'400 grid / 1,000 continuous inputs',ha='center',fontsize=9)
    d.text(.5,.015,'Five paired circuit seeds',ha='center',fontsize=9)
    save(fig,'Figure1_Circuit')


def seed_panel(ax,df,metric,modes,scale=1):
    table=df.pivot(index='seed',columns='mode',values=metric).reindex(columns=modes)*scale
    for _,row in table.iterrows():ax.plot(range(len(modes)),row,color='#C1C6CA',lw=.65,zorder=1)
    for j,mode in enumerate(modes):
        vals=table[mode].to_numpy();s=stats(vals)
        ax.scatter(np.full(len(vals),j),vals,color=COLORS[mode],marker=MARKERS[mode],s=15,zorder=3,linewidths=.4,edgecolor='white')
        ax.plot([j-.14,j+.14],[s['mean']]*2,color=COLORS[mode],lw=2,zorder=4)
    ax.set_xticks(range(len(modes)),[SHORT[m] for m in modes],rotation=60,ha='right',rotation_mode='anchor')
    ax.set_xlim(-.4,len(modes)-.6)


def prediction_groups():
    original=pd.read_csv(DATA/'grid_predictions.csv')
    original=original[original.probe=='native'].drop(columns='probe')
    extra=pd.read_csv(DATA/'component_predictions.csv')
    # The later component file supplies only the added mean-only arm.
    combined=pd.concat([original,extra[extra['mode']==3]],ignore_index=True)
    assert not combined.duplicated(['seed','mode','index']).any()
    return combined


def allocation():
    fig=plt.figure(figsize=(174/25.4,122/25.4))
    top=fig.add_gridspec(1,5,left=.09,right=.97,bottom=.68,top=.93,wspace=.17)
    maps=[fig.add_subplot(top[0,i]) for i in range(5)]
    bottom=fig.add_gridspec(1,3,left=.17,right=.97,bottom=.12,top=.48,wspace=.65)
    axes=[fig.add_subplot(bottom[0,i]) for i in range(3)]
    raw=prediction_groups()
    inputs=np.loadtxt(DATA/'grid_inputs.txt')
    assert inputs.shape==(400,3)
    xs=np.unique(inputs[:,0]);ys=np.unique(inputs[:,1])
    assert len(xs)==len(ys)==20
    cmap=LinearSegmentedColormap.from_list('probability',['#397B9B','#F6F6F3','#BC6754'])
    for ax,mode in zip(maps,ORDER):
        groups=raw[raw['mode']==mode]
        for seed,group in groups.groupby('seed'):
            group=group.sort_values('index')
            assert np.array_equal(group['index'].to_numpy(),np.arange(400))
            assert np.array_equal(group.target.to_numpy(),inputs[:,2])
        assert len(groups)==2000
        mean=groups.groupby('index').probability.mean().reindex(range(400)).to_numpy()
        z=np.empty((20,20))
        z[np.searchsorted(ys,inputs[:,1]),np.searchsorted(xs,inputs[:,0])]=mean
        im=ax.pcolormesh(np.linspace(0,1,21),np.linspace(0,1,21),z,
                        cmap=cmap,vmin=0,vmax=1,shading='flat',rasterized=False)
        ax.set_aspect('equal')
        ax.contour(xs,ys,z,levels=[.5],colors='#30373D',linewidths=.65)
        ax.axvline(.5,color='#899298',lw=.55,ls=':');ax.axhline(.5,color='#899298',lw=.55,ls=':')
        ax.set_title(NAMES[mode],fontsize=9,pad=8)
        ax.set_xticks([0,1]);ax.set_yticks([0,1])
        if mode!=0:ax.set_yticklabels([])
        ax.set_xlabel('Input 1',labelpad=1)
    maps[0].set_ylabel('Input 2',labelpad=0)
    fig.text(.018,.955,'a',fontsize=11,fontweight='bold')
    cbax=fig.add_axes([.35,.592,.32,.013])
    cb=fig.colorbar(im,cax=cbax,orientation='horizontal',ticks=[0,.5,1])
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False);cb.ax.tick_params(length=2,pad=2)
    cb.set_label('Mean class-1 probability',labelpad=2,fontsize=9)
    b,c,d=axes
    label(b,'b');label(c,'c');label(d,'d')
    for ax in axes:
        ax.texts[0].set_y(1.02)
    for ax,metric,factor,title in [(b,'ce',1,'Cross-entropy'),(c,'accuracy',100,'Accuracy (%)')]:
        for j,mode in enumerate(ORDER):
            values=grid[grid['mode']==mode].sort_values('seed')[metric].to_numpy()*factor
            s=stats(values)
            ax.axhline(j,color='#EEF0F2',lw=.6,zorder=0)
            ax.scatter(values,j+np.linspace(-.15,.03,5),s=12,color=COLORS[mode],
                       marker=MARKERS[mode],alpha=.65,linewidths=.4,zorder=3)
            ax.errorbar(s['mean'],j+.19,xerr=[[s['mean']-s['low']],[s['high']-s['mean']]],
                        fmt=MARKERS[mode],ms=4,color=COLORS[mode],lw=1.1,capsize=2,zorder=4)
        ax.set_yticks(range(5),[NAMES[m] for m in ORDER] if ax is b else ['']*5)
        ax.set(ylim=(4.6,-.5),xlabel=title)
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=6)
    b.set_xlim(.54,.67);b.set_xticks([.55,.60,.65])
    c.set_xlim(48,77);c.set_xticks([50,60,70])
    paired=grid.pivot(index='seed',columns='mode',values='ce')
    others=[0,1,3,5]
    d.axvline(0,color='#8D959B',lw=.75,ls='--')
    for j,mode in enumerate(others):
        vals=(paired[mode]-paired[4]).to_numpy();s=stats(vals)
        d.axhline(j,color='#EEF0F2',lw=.6,zorder=0)
        d.scatter(vals,j+np.linspace(-.15,.03,5),s=12,color=COLORS[mode],marker=MARKERS[mode],alpha=.65,zorder=3)
        d.errorbar(s['mean'],j+.19,xerr=[[s['mean']-s['low']],[s['high']-s['mean']]],
            fmt=MARKERS[mode],ms=4,color=COLORS[mode],capsize=2,lw=1.1,zorder=4)
    d.set_yticks(range(4),[SHORT[m] for m in others])
    d.set_xlim(-.005,.10);d.set_ylim(3.6,-.5);d.set_xticks([0,.05,.10])
    d.set_xlabel('CE reduction');d.spines['left'].set_visible(False);d.tick_params(axis='y',length=0,pad=5)
    ids=['map0','map1','map3','map4','map5','b','c','d']
    save(fig,'Figure2_Allocation',maps+axes,ids,[ids[:5],ids[5:]])


def feedback_layout():
    fig=plt.figure(figsize=(174/25.4,110/25.4))
    gs=fig.add_gridspec(2,2,left=.11,right=.96,bottom=.12,top=.9,hspace=.65,wspace=.48,height_ratios=[.8,1])
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    label(a,'a','Feedback timing');label(b,'b','Allocation by feedback');label(c,'c','Paired interaction')
    a.texts[0].set_position((-.14*b.get_position().width/a.get_position().width,1.10))
    a.axis('off');a.set_xlim(0,1);a.set_ylim(0,1)
    a.text(.47,.96,'Preceding free',ha='center');a.text(.80,.96,'Teaching',ha='center')
    a.text(.07,.70,'Live',va='center');a.text(.07,.40,'Preceding-free',va='center')
    for y in [.70,.40]:
        a.plot([.31,.64],[y,y],color='#AEB6BC',lw=4,solid_capstyle='butt')
        a.plot([.65,.96],[y,y],color=COLORS[4],lw=4,solid_capstyle='butt')
    arrow(a,(.67,.81),(.94,.81),COLORS[4],lw=1.1)
    arrow(a,(.47,.45),(.79,.45),COLORS[0],rad=-.20,lw=1.1)
    a.text(.07,.15,'Output teacher',va='center')
    a.plot([.65,.96],[.15,.15],color=COLORS[0],lw=4,solid_capstyle='butt')
    a.text(.31,-.10,'6.4 s',ha='center');a.text(.645,-.10,'7.2 s',ha='center');a.text(.96,-.10,'8 s',ha='center')
    # Explicitly show the original and centered trajectories within each seed.
    for mode in [0,4]:
        pair=feedback[feedback['mode']==mode].pivot(index='seed',columns='feedback',values='ce')[['live','free']]
        style='-' if mode==0 else '--'
        for _,row in pair.iterrows():b.plot([0,1],row,color=COLORS[mode],alpha=.26,lw=.65,ls=style)
        b.plot([0,1],pair.mean(),color=COLORS[mode],lw=1.65,ls=style,marker=MARKERS[mode],ms=4,label=NAMES[mode])
        b.scatter(np.tile([0,1],len(pair)),pair.to_numpy().ravel(),s=13,color=COLORS[mode],marker=MARKERS[mode],alpha=.65)
    b.set_xlim(-.17,1.17);b.set_ylim(.54,.73);b.set_ylabel('Cross-entropy')
    b.set_xticks([0,1],['Live','Preceding-free'])
    b.legend(frameon=False,loc='upper left',fontsize=9,handlelength=1.4,borderaxespad=.3)
    values=interaction.to_numpy();summary=stats(values)
    c.axvline(0,color='#7E878E',lw=.8,ls='--')
    c.scatter(values,range(5),s=24,color=COLORS[4],zorder=3)
    c.errorbar(summary['mean'],6,xerr=[[summary['mean']-summary['low']],
        [summary['high']-summary['mean']]],fmt='D',ms=4.5,color=COLORS[4],capsize=3,lw=1.2)
    c.axhline(5,color='#E1E4E6',lw=.7)
    c.set_yticks([0,1,2,3,4,6],['1','2','3','4','5','Mean'])
    c.set_xlabel('Feedback interaction (CE)');c.set_ylabel('Circuit seed')
    c.set_xlim(-.003,.06);c.set_ylim(6.7,-.7);c.set_xticks([0,.02,.04,.06])
    c.spines['left'].set_visible(False);c.tick_params(axis='y',length=0)
    save(fig,'Figure3_Feedback')


def output_diagnostics():
    fig,axs=plt.subplots(2,2,figsize=(174/25.4,140/25.4))
    fig.subplots_adjust(left=.11,right=.96,bottom=.10,top=.86,wspace=.42,hspace=.70)
    a,b,c,d=axs.flat
    for ax,ch,title in zip(axs.flat,'abcd',['Learning','Continuous-input loss','Threshold response','Output ranking']):label(ax,ch,title)
    for mode in MODES:
        df=course[course['mode']==mode]
        s=df.groupby('end_example')['pre'].agg(['mean','std','count'])
        h=t.ppf(.975,4)*s['std']/np.sqrt(s['count'])
        a.plot(s.index,s['mean'],color=COLORS[mode],lw=1.5,ls=STYLES[mode],label=NAMES[mode])
        a.fill_between(s.index,s['mean']-h,s['mean']+h,color=COLORS[mode],alpha=.10,lw=0)
    a.axvline(2000,color='#9BA2A7',lw=.8,ls=':')
    a.set_xlabel('Training presentations');a.set_ylabel('Pre-teaching cross-entropy')
    handles,labels=a.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.52,.995),ncol=4,
               frameon=False,handlelength=1.8,columnspacing=1.0,fontsize=9)
    continuous=pd.read_csv(DATA/'continuous_predictions.csv')
    native=prediction_groups();native=native[native['mode'].isin(MODES)]
    thresholds=np.linspace(0,1,201);fpr_axis=np.linspace(0,1,201)
    loss_axis=np.linspace(0,1.4,401)
    receipt=[]
    for mode in MODES:
        ecdfs=[];accs=[];rocs=[]
        for seed,g in continuous[continuous['mode']==mode].groupby('seed'):
            p=np.clip(g.probability.to_numpy(),1e-12,1-1e-12);y=g.target.to_numpy()
            assert np.all((p>0)&(p<1))
            loss=-(y*np.log(p)+(1-y)*np.log(1-p))
            target=cont[(cont.seed==seed)&(cont['mode']==mode)].iloc[0]
            assert len(g)==1000 and abs(loss.mean()-target.ce)<1e-10
            assert loss.max()<loss_axis[-1],'Extend the plotting domain instead of dropping the tail.'
            ecdf=np.searchsorted(np.sort(loss),loss_axis,side='right')/len(loss)
            ecdfs.append(ecdf)
        for seed,g in native[native['mode']==mode].groupby('seed'):
            p=g.probability.to_numpy();y=g.target.to_numpy()
            target=grid[(grid.seed==seed)&(grid['mode']==mode)].iloc[0]
            assert len(g)==400
            accuracy=np.mean((p[:,None]>=thresholds[None,:])==y[:,None],axis=0)*100
            assert abs(accuracy[100]-100*target.accuracy)<1e-10
            fpr,tpr,_=roc_curve(y,p,drop_intermediate=False)
            assert np.all(np.diff(fpr)>=0)
            assert abs(roc_auc_score(y,p)-target.auc)<1e-12
            accs.append(accuracy);rocs.append(np.interp(fpr_axis,fpr,tpr))
            receipt.append({'mode':mode,'seed':int(seed),'accuracy':float(accuracy[100]),'auc':float(target.auc)})
        assert len(ecdfs)==len(accs)==len(rocs)==5
        for ax,x,curves in [(b,loss_axis,ecdfs),(c,thresholds,accs),(d,fpr_axis,rocs)]:
            for curve in curves:ax.plot(x,curve,color=COLORS[mode],alpha=.28,lw=.6)
            ax.plot(x,np.mean(curves,axis=0),color=COLORS[mode],ls=STYLES[mode],lw=1.5)
        if mode==1:
            c.scatter(.5,np.mean(accs,axis=0)[100],s=48,facecolor='white',
                      edgecolor=COLORS[mode],linewidth=1,zorder=5)
        else:
            c.scatter(.5,np.mean(accs,axis=0)[100],s=18,color=COLORS[mode],
                      marker={0:'s',4:'o',5:'v'}[mode],edgecolor='white',linewidth=.4,zorder=6)
    b.set(xlim=(0,1.4),ylim=(0,1.03),xlabel='Per-input cross-entropy',ylabel='Cumulative input fraction')
    b.set_xticks([0,.5,1]);b.set_yticks([0,.5,1])
    c.axvline(.5,color='#9BA2A7',lw=.8,ls=':',zorder=0)
    c.set(xlim=(0,1),ylim=(45,100),xlabel='Decision threshold',ylabel='Grid accuracy (%)')
    c.set_xticks([0,.5,1]);c.set_yticks([50,75,100])
    d.plot([0,1],[0,1],color='#AFB6BB',lw=.75,ls='--',zorder=0)
    d.set(xlim=(0,1),ylim=(0,1.03),xlabel='False-positive rate',ylabel='True-positive rate')
    d.set_xticks([0,.5,1]);d.set_yticks([0,.5,1])
    (QA/'redesign_prediction_checks.json').write_text(json.dumps({'status':'PASS',
        'continuous_ce':'all 20 seed-condition means match within 1e-10',
        'fixed_threshold_accuracy_and_auc':receipt,'threshold_sweep':'descriptive; original p=0.5 retained'},indent=2),encoding='utf-8')
    save(fig,'FigureS1_OutputDiagnostics')


def circuit():
    fig=plt.figure(figsize=(174/25.4,125/25.4))
    top=fig.add_gridspec(1,2,left=.075,right=.97,bottom=.53,top=.88,wspace=.32)
    a,b=[fig.add_subplot(top[0,i]) for i in range(2)]
    c=fig.add_axes([.075,.13,.895,.27])
    for ax,ch,title in [(a,'a','Burst-mediated circuit'),(b,'b','Update at an input afferent'),
                        (c,'c','Afferent-specific and shared increments')]:
        ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');label(ax,ch,title)
    c.texts[0].set_x(-.14*a.get_position().width/c.get_position().width)
    pos={'I1':(.20,.10),'I2':(.78,.10),'H1':(.20,.48),'H2':(.78,.48),'O':(.49,.81)}
    for src in ['I1','I2']:
        for dst in ['H1','H2']:
            x,y=pos[src];xx,yy=pos[dst]
            arrow(a,(x,y+.045),(xx,yy-.07),COLORS[1],lw=1.05)
    for key in ['H1','H2']:
        x,y=pos[key];side=1 if x<.5 else -1
        arrow(a,(x+.04*side,y),(.49-.04*side,.76),COLORS[0])
    for key,(x,y) in pos.items():
        neuron(a,x,y,.62,COLORS[1] if key[0]=='I' else COLORS[0],key[0]!='I')
        a.text(x+(-.10 if x<.4 else .10 if x>.6 else .10),y,key,ha='center',va='center')
    arrow(a,(.44,.83),(.16,.60),COLORS[4],rad=.6)
    arrow(a,(.54,.83),(.83,.60),COLORS[4],rad=-.6)
    a.text(-.06,.95,'Burst\nfeedback',color=COLORS[4],va='center')
    arrow(a,(.49,1.05),(.49,.94),COLORS[4]);a.text(.67,1.015,'Teacher',va='center')
    a.text(.49,-.10,'500 neurons per population',ha='center')
    neuron(b,.77,.69,1.1)
    for j,(yy,target) in enumerate(zip([.52,.68,.84],[(.72,.59),(.70,.63),(.75,.66)])):
        b.text(.02,yy,str(j+1),ha='center',va='center')
        arrow(b,(.08,yy),target,COLORS[1],lw=.8)
    b.add_patch(Circle((.70,.63),.024,ec=COLORS[4],fc='white',lw=1.2,zorder=5))
    b.text(.11,.98,'Afferents j',va='center')
    b.text(.51,.38,r'$v_j=\eta_j\widetilde z_j$',ha='center',fontsize=12)
    b.plot([.12,.94],[.17,.17],color='#ADB4B9',lw=.7)
    b.vlines([.29,.75],.17,.29,color=[COLORS[4],COLORS[0]],lw=1.6)
    b.text(.29,.10,'First spike',ha='center',va='top');b.text(.75,.10,'Second spike',ha='center',va='top')
    b.text(.29,-.055,'Original + added',ha='center',va='top');b.text(.75,-.055,'Original only',ha='center',va='top')
    v=np.array([.80,.25,.65,.10,.55,.35]);mu=v.mean()
    vectors=[v,np.full(6,mu),v-mu,np.roll(v,3)-mu]
    titles=['Full tonic','Mean only','Centered','Reassigned']
    formulas=[r'$\delta v_j$',r'$\delta\overline{v}$',r'$\delta(v_j-\overline{v})$',r'$\delta(v_{P(j)}-\overline{v})$']
    for k,(mode,vec,title,formula) in enumerate(zip([1,3,4,5],vectors,titles,formulas)):
        x0=.015+.25*k;xs=x0+np.linspace(.025,.185,6);zero=.43
        c.text(x0+.105,.97,title,ha='center',va='top')
        c.text(x0+.105,.77,formula,ha='center',va='center',fontsize=12)
        c.plot([x0+.013,x0+.20],[zero,zero],color='#ACB3B8',lw=.7)
        c.vlines(xs,zero,zero+.34*vec,color=COLORS[mode],lw=1.5)
        c.scatter(xs,zero+.34*vec,s=11,color=COLORS[mode],zorder=4)
        for j,x in enumerate(xs):c.text(x,.17,str(j+1),ha='center',fontsize=9)
        c.text(x0+.105,-.02,'Afferent index',ha='center')
    fig.text(.52,.035,'Illustrative increments on a common scale, before clipping',ha='center',fontsize=9)
    save(fig,'Figure1_Circuit',[a,b,c],['a','b','c'],[['a','b']])


def learning():
    fig,axs=plt.subplots(2,2,figsize=(174/25.4,117/25.4))
    fig.subplots_adjust(left=.14,right=.97,bottom=.105,top=.86,wspace=.60,hspace=.78)
    a,b,c,d=axs.flat
    for ax,ch,title in zip(axs.flat,'abcd',['Learning course','Continuous-input benefit',
                                         'Class-specific recovery','Output ranking']):label(ax,ch,title)
    for mode in MODES:
        s=course[course['mode']==mode].groupby('end_example')['pre'].agg(['mean','std','count'])
        h=t.ppf(.975,4)*s['std']/np.sqrt(s['count'])
        a.plot(s.index,s['mean'],color=COLORS[mode],lw=1.5,ls=STYLES[mode],label=NAMES[mode])
        a.fill_between(s.index,s['mean']-h,s['mean']+h,color=COLORS[mode],alpha=.08,lw=0)
    a.axvline(2000,color='#989FA5',lw=.8,ls=':')
    a.set(xlabel='Training presentations',ylabel='Pre-teaching CE')
    handles,labels=a.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.985),ncol=4,
               frameon=False,handlelength=1.6,columnspacing=1,fontsize=9)
    pair=cont.pivot(index='seed',columns='mode',values='ce')
    b.axvline(0,color='#7E878E',lw=.85,ls='--',zorder=0)
    for j,mode in enumerate([0,1,5]):
        vals=(pair[mode]-pair[4]).to_numpy();s=stats(vals)
        b.axhline(j,color='#EEF0F2',lw=.6,zorder=0)
        b.scatter(vals,j+np.linspace(-.14,.04,5),s=12,color=COLORS[mode],alpha=.65,zorder=3)
        b.errorbar(s['mean'],j+.25,xerr=[[s['mean']-s['low']],[s['high']-s['mean']]],
                   fmt='D',ms=4,color=COLORS[mode],capsize=2,lw=1.1,zorder=4)
    b.set_yticks(range(3),['Ref.','Full','Reas.'])
    b.set(ylim=(2.65,-.5),xlabel='CE reduction with centering')
    b.set_xticks([0,.04,.08]);b.spines['left'].set_visible(False);b.tick_params(axis='y',length=0)
    for j,mode in enumerate(MODES):
        vals=grid[grid['mode']==mode].sort_values('seed')
        c.axhline(j,color='#EEF0F2',lw=.6,zorder=0)
        for cls,marker in [(0,'o'),(1,'s')]:
            recall=vals[f'recall{cls}'].to_numpy()*100
            c.scatter(recall,j+np.linspace(-.14,.04,5),s=12,color=COLORS[mode],marker=marker,zorder=3,
                      facecolors=COLORS[mode] if cls==0 else 'white',linewidths=.9)
            c.plot(recall.mean(),j+.19,marker=marker,ms=4,color=COLORS[mode],
                   markerfacecolor=COLORS[mode] if cls==0 else 'white')
    c.set_yticks(range(4),[SHORT[m] for m in MODES])
    c.set(xlim=(0,105),ylim=(3.55,-1.0),xlabel='Recall (%)')
    c.set_xticks([0,25,50,75,100]);c.spines['left'].set_visible(False);c.tick_params(axis='y',length=0,pad=4)
    c.text(.22,.96,'Class 0',transform=c.transAxes,ha='center',va='top')
    c.text(.88,.96,'Class 1',transform=c.transAxes,ha='center',va='top')
    raw=prediction_groups();fpr_axis=np.linspace(0,1,201)
    for mode in MODES:
        curves=[]
        for seed,g in raw[raw['mode']==mode].groupby('seed'):
            fpr,tpr,_=roc_curve(g.target,g.probability,drop_intermediate=False)
            target=grid[(grid.seed==seed)&(grid['mode']==mode)].iloc[0]
            assert abs(roc_auc_score(g.target,g.probability)-target.auc)<1e-12
            curve=np.interp(fpr_axis,fpr,tpr);curves.append(curve)
            d.plot(fpr_axis,curve,color=COLORS[mode],alpha=.20,lw=.55)
        d.plot(fpr_axis,np.mean(curves,axis=0),color=COLORS[mode],lw=1.65,ls=STYLES[mode])
    d.plot([0,1],[0,1],color='#AAB1B6',lw=.7,ls='--',zorder=0)
    d.set(xlim=(0,1),ylim=(0,1.03),xlabel='False-positive rate',ylabel='True-positive rate')
    d.set_xticks([0,.5,1]);d.set_yticks([0,.5,1])
    save(fig,'Figure4_Learning')


def render_all(context):
    for key in ['DATA','FIG','QA','OUT','COLORS','NAMES','ORDER','grid','cont','feedback','course',
                'interaction','stats','require_matplotlib_panel_alignment']:
        globals()[key]=context[key]
    circuit();allocation();feedback_layout();output_diagnostics();learning()
