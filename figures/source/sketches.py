"""Small schematic elements in axes coordinates; measured geometry is never jittered."""
import numpy as np
from matplotlib.patches import FancyArrowPatch
def arrow(ax,a,b,color,bend=0.05):
    ax.add_patch(FancyArrowPatch(a,b,connectionstyle=f"arc3,rad={bend}",arrowstyle="-|>",
                                 mutation_scale=13,color=color,lw=1.4,shrinkA=1,shrinkB=1))
def steps(ax,rows,ink,colors):
    for i,(x,y,label,detail) in enumerate(rows):
        ax.scatter([x],[y],s=75,facecolor=colors[i%4],edgecolor=ink,zorder=3)
        ax.text(x,y+0.085,label,ha="center",va="bottom",weight="bold",fontsize=11)
        ax.text(x,y-0.075,detail,ha="center",va="top",fontsize=9.5)
    for a,b in zip(rows,rows[1:]):
        arrow(ax,(a[0]+0.023,a[1]),(b[0]-0.023,b[1]),ink,-0.025)
def track_boxes(ax,order,y,color,highlight=()):
    for i,n in enumerate(order):
        x=.23+i*.092
        ax.text(x,y,str(n),ha="center",va="center",fontsize=13,
                bbox=dict(boxstyle="round,pad=.35",facecolor=color if i in highlight else "none",
                          edgecolor=color,lw=1.4),color=ax.figure.get_facecolor() if i in highlight else None)

