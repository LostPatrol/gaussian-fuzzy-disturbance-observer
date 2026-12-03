"""Draw E3(b) from its saved records, including every record in the maxima."""
from argparse import ArgumentParser
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import pandas as pd
from channel import ROOT
from plots import BLUE, ORANGE, GREEN, save


def draw_affine(out, figures):
    """Compare nested grids on the first bank and match the two banks at 18 readings."""
    figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#dddddd','grid.linewidth':.45,'lines.linewidth':1.45})
    first = pd.read_csv(out/'affine_noise_records.csv')
    second = pd.read_csv(out/'affine_holdout_records.csv')
    panels = ((first,18,'(a) First bank, 18 readings'), (first,36,'(b) First bank, 36 readings'),
              (second,18,'(c) Second bank, 18 readings'))
    methods = (('calibrated','Calibrated',BLUE,'o-'), ('independent','Unknown antecedents',ORANGE,'s--'),
               ('local','Local difference',GREEN,'^:'))
    fig, axes = plt.subplots(1,3,figsize=(7.15,2.53),sharex=True,sharey=True)
    # Align the three axes with Figure 3 at journal page width.
    fig.subplots_adjust(left=.079,right=.994,top=.905,bottom=.166,wspace=.24)
    for ax,(data,n,title) in zip(axes,panels):
        for method,label,color,style in methods:
            group = data[(data.n==n)&(data.method==method)].groupby('N').terminal_error.max()
            ax.loglog(group.index,group,style,color=color,ms=3.7,label=label)
        ax.set(xlabel='Raw noise bound $N$',title=title,xlim=(7e-8,4.5e-4))
        ax.xaxis.set_major_locator(FixedLocator([1e-7,1e-6,1e-5,1e-4]))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
    axes[0].set_ylabel('Terminal absolute error')
    axes[0].legend(frameon=False,loc='upper left',handlelength=1.5,borderaxespad=.22,labelspacing=.18)
    # PNG preview for easy inspection.
    fig.savefig(figures/'affine_recovery.png',dpi=220,bbox_inches='tight')
    save(fig,figures/'affine_recovery.pdf')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results');p.add_argument('--figures',type=Path,default=ROOT.parent/'source'/'figures');a=p.parse_args();draw_affine(a.output,a.figures)
