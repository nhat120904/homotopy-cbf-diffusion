"""Regenerate the paper plots from replay extracts with NumPy and Matplotlib."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

base = Path(__file__).resolve().parent
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .55,
                     "axes.edgecolor": "#81919f", "text.color": "#172f43",
                     "xtick.color": "#374e60", "ytick.color": "#374e60",
                     "axes.labelcolor": "#172f43", "xtick.major.size": 2, "ytick.major.size": 2})
navy, gold, teal, blue, red = "#213d56", "#c57609", "#008376", "#495bb6", "#a44840"
colors = [navy, gold, teal, blue]
markers = ["o", "s", "^", "v"]


def save(fig, name):
    fig.savefig(base / (name + ".pdf"), bbox_inches="tight", pad_inches=.025,
                metadata={"CreationDate": None})
    plt.close(fig)


def teaser(data):
    fig, axs = plt.subplots(2, 1, figsize=(3.23, 1.96))
    fig.subplots_adjust(hspace=.62, left=.07, right=.99, bottom=.11, top=.84)
    for ax, key, title in zip(axs, ["random", "proposals"], ["Independent samples", "HCD proposals"]):
        ax.set(xlim=(-2, 50), ylim=(-5, 5.1), yticks=[], xticks=[])
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#f1f5f7")
        for x, y, radius in data["obs"]:
            ax.add_patch(Circle((x, y), radius, color=red, alpha=.82, lw=0))
        for k, traj in enumerate(data[key]):
            path = np.vstack([[0, 0], traj[:40, :2]])
            color = colors[k] if key != "random" else navy
            ax.plot(*path.T, lw=1.45, color=color, ls="--" if k == 1 else "-")
            ax.plot(*path[-1], marker=markers[k], ms=3.7, color=color, mec="white", mew=.35)
        ax.plot(0, 0, marker=">", color=navy, mec="white", mew=.5, ms=6)
        ax.text(0, 1.11, title, transform=ax.transAxes, weight="bold")
        spread = np.ptp(data[key][:, 39, 1])
        ax.text(1, 1.11, f"{spread:.2f} m spread", ha="right", transform=ax.transAxes)
    for j,(name,col,marker) in enumerate(zip(["Nominal","Yield","Left","Right","Static"],colors+[red],markers+["o"])):
        x = [.04,.28,.46,.62,.82][j]
        axs[1].plot(x, -.37, transform=axs[1].transAxes, marker=marker, color=col, ms=4, clip_on=False)
        axs[1].text(x+.025, -.37, name, transform=axs[1].transAxes, va="center", fontsize=7.4)
    save(fig,"teaser")


def denoising(data):
    fig, (ax, right) = plt.subplots(1,2,figsize=(6.5,1.82))
    fig.subplots_adjust(left=.06,right=.995,wspace=.30,top=.87,bottom=.22)
    ax.set_title("(a) Separation during denoising",loc="left",size=8.5,weight="bold")
    right.set_title("(b) Right bypass at predicted progress",loc="left",size=8.5,weight="bold")
    t,sr,sp,dt,ds,_ = np.loadtxt(base / "stations.csv",delimiter=",",skiprows=1).T
    right.set(xlim=(0,20),ylim=(-4,.2),xticks=[0,5,10,15,20],yticks=[-4,-3,-2,-1,0],
              xlabel="Predicted station (m)",ylabel="Target offset (m)")
    right.grid(axis="y",color="#dfe6eb",lw=.55)
    right.plot(sp,dt,color=gold,ls="--",lw=1.3)
    right.plot(sp,ds,color=blue,lw=1.4)
    right.plot([sp[9]]*2,[dt[9],ds[9]],color=navy,lw=.8,marker="o",ms=2.8)
    right.text(10,-1.6,"Same time",color="#995800",fontsize=7.6)
    right.text(.2,-3.4,"Same station",color=blue,fontsize=7.6)
    right.text(8.65,-2.28,"1 s",ha="right",fontsize=7.4,color=navy)
    ax.grid(axis="y", color="#dfe6eb", lw=.55)
    ax.set(xlim=(.65,12.4), ylim=(-4.1,4.1), xticks=[1,3,5,7,9,11,12],
           xticklabels=["1","3","5","7","9","11","S"], yticks=[-4,-2,0,2,4],
           ylabel="Lateral position (m)", xlabel="Denoiser evaluation")
    ax.axvspan(10.5,11.5,color="#fff1d8",lw=0)
    ax.axvspan(11.5,12.4,color="#eaf0f4",lw=0)
    for k in [2,3]:
        raw = data["raw"][:,k,39,1]
        corrected = np.r_[data["guided"][:,k,39,1], data["post"][k,39,1]]
        ax.plot(np.arange(1,12), raw, color=colors[k], ls="--", lw=1)
        ax.plot(np.arange(1,13), corrected, color=colors[k], marker=markers[k], ms=3.6, lw=1.25)
    ax.text(1, 3.42, "Left",color=teal,weight="bold")
    ax.text(1,-3.72, "Right",color=blue,weight="bold")
    ax.text(1,.64,"Raw predictions",color=navy,fontsize=7.5)
    save(fig,"denoising")


def rollouts(data):
    fig, axs = plt.subplots(1, 2, figsize=(6.5,1.69),sharey=True)
    fig.subplots_adjust(left=.072,right=.99,wspace=.10,top=.85,bottom=.24)
    for i,ax in enumerate(axs):
        ax.set(xlim=(-1,55),ylim=(-4.5,6),xticks=[0,10,20,30,40,50],yticks=[-4,-2,0,2,4,6],
               xlabel="Forward position (m)")
        ax.set_title(["(a) Overtaking a parked vehicle","(b) Nudging past a parked vehicle"][i],
                     loc="left",weight="bold",fontsize=8.4)
        ax.grid(axis="y", color="#dfe6eb",lw=.5,zorder=-2)
        for x,y,r in data[f"obs{i}"]:
            ax.add_patch(Circle((x,y),r,color="#cd958c",lw=0,zorder=2))
        for j,color in enumerate([teal,gold]):
            xy=data[f"path{i}{j}"]
            ax.plot(*xy.T,lw=1.6,color=color,ls="--" if j else "-",zorder=3)
            if xy[-1,0] < 55:
                ax.scatter(*xy[-1],marker="s",s=24,c=color,edgecolor="white",lw=.5,zorder=4)
        ax.plot(0,0,marker=">",color=navy,ms=5,zorder=5)
    axs[0].set_ylabel("Lateral position (m)")
    axs[0].text(39,4.15,"HCD",color=teal,weight="bold")
    axs[0].text(6.4,-2.2,"Offset",color="#a35e00",weight="bold")
    axs[1].text(41,2.0,"Offset",color="#a35e00",weight="bold")
    axs[1].text(20,-2.0,"HCD",color=teal,weight="bold")
    save(fig,"rollouts")


if __name__ == "__main__":
    scene = np.load(base / "scene.npz")
    teaser(scene)
    denoising(scene)
    rollouts(np.load(base / "rollouts.npz"))

