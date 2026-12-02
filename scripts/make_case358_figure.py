import os,json,argparse
import numpy as np,nibabel as nib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pathlib import Path
parser=argparse.ArgumentParser()
for name in ['image','reference','prediction-2d','prediction-3d','output']:parser.add_argument('--'+name,type=Path,required=True)
a=parser.parse_args();o=a.output;o.mkdir(parents=True,exist_ok=True)
paths=[a.image,a.reference,a.prediction_2d,a.prediction_3d]
ims=[nib.load(f) for f in paths];im,ref,p2,p3=[np.asarray(i.dataobj) for i in ims]
assert all(i.shape==ims[0].shape and np.allclose(i.affine,ims[0].affine,atol=1e-4) for i in ims)
s=int(np.argmax((ref==3).sum((1,2))));sp=ims[0].header.get_zooms();x=np.arange(im.shape[1])*sp[1];y=np.arange(im.shape[2])*sp[2]
window=np.percentile(im[im>0],[1,99]);colors=['#FF6975','#36E3BF','#FFE169'];ink='#162C3C'
fg=np.argwhere(ref[s]>0);low=fg.min(0)-30;high=fg.max(0)+31
roi=np.argwhere((ref[s]==3)|(p2[s]==3)|(p3[s]==3));rl=roi.min(0)-12;rh=roi.max(0)+13
extent=lambda l,h:(x[max(0,l[0])],x[min(len(x)-1,h[0])],y[max(0,l[1])],y[min(len(y)-1,h[1])])
full=extent(low,high);zoom=extent(rl,rh)
def base(ax,lim):
 ax.imshow(im[s].T,cmap='gray',vmin=window[0],vmax=window[1],origin='lower',extent=[x[0],x[-1],y[0],y[-1]],interpolation='nearest');ax.set_xlim(*lim[:2]);ax.set_ylim(*lim[2:]);ax.set_aspect('equal');ax.axis('off')
def contour(ax,a,style='solid',single=None,col=None):
 for k in ([single] if single else [1,2,3]):
  if np.any(a[s]==k):ax.contour(x,y,(a[s]==k).T,levels=[.5],colors=[col or colors[k-1]],linewidths=1.3,linestyles=style)
fig,axes=plt.subplots(2,4,figsize=(16,8));titles=['MRI','MRI + reference','MRI + 2D prediction','MRI + 3D prediction']
for row,lim in enumerate([full,zoom]):
 for c,a in enumerate([None,ref,p2,p3]):
  ax=axes[row,c];base(ax,lim)
  if a is not None:contour(ax,a)
  if row==0:ax.set_title(titles[c],fontsize=17,color=ink);ax.add_patch(Rectangle((zoom[0],zoom[2]),zoom[1]-zoom[0],zoom[3]-zoom[2],fill=False,edgecolor='white',linestyle='--',linewidth=1))
fig.subplots_adjust(left=.01,right=.99,top=.90,bottom=.08,wspace=.04,hspace=.05)
fig.suptitle(f'Case 358: aligned MRI overlays, sagittal slice {s} (zero-based)',fontsize=20,color=ink)
fig.legend(handles=[Line2D([0],[0],color=c,label=n,lw=2) for c,n in zip(colors,['Femoral cartilage','Medial tibial cartilage','Lateral tibial cartilage'])],loc='lower center',ncol=3,frameon=False,fontsize=13)
fig.savefig(o/'mri_overlay_comparison_358.png',dpi=200)
# Error-analysis crop: matching reference and prediction contours, with class-specific disagreement shading.
fig,axes=plt.subplots(1,2,figsize=(10,2.8));stats=[]
for ax,a,title in zip(axes,[p2,p3],['2D: lateral tibial cartilage','3D: lateral tibial cartilage']):
 base(ax,zoom);contour(ax,ref,single=3,col='#63F5CB');contour(ax,a,style='dashed',single=3,col='#FF64D8');ax.set_title(title,fontsize=16,color=ink)
 r=ref==3;b=a==3;tp=int((r&b).sum());fn=int((r&~b).sum());fp=int((b&~r).sum());stats.append({'tp':tp,'fn':fn,'fp':fp,'dice':2*tp/(int(r.sum())+int(b.sum()))})
fig.subplots_adjust(left=.02,right=.98,top=.88,bottom=.16,wspace=.08)
fig.legend(handles=[Line2D([0],[0],color='#63F5CB',label='Reference',lw=2),Line2D([0],[0],color='#FF64D8',label='Prediction',lw=2,linestyle='--')],loc='lower center',ncol=2,frameon=False,fontsize=14)
fig.savefig(o/'lateral_boundary_zoom_358.png',dpi=200)
meta={'shape':list(im.shape),'slice':s,'selection':'maximum reference lateral cartilage area; not chosen by prediction error','window':window.tolist(),'roi_mm':list(map(float,zoom)),'lateral_full_volume':stats}
(o/'overlay_metadata.json').write_text(json.dumps(meta,indent=2));print(meta)
