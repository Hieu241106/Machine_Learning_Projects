from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"outputs/image_segmentation"; OUT.mkdir(parents=True,exist_ok=True)
source=ROOT/"images/sample_landscape.png"
if not source.exists():
    w,h=480,300; im=Image.new("RGB",(w,h)); px=im.load()
    for y in range(h):
        for x in range(w):
            if y<150: px[x,y]=(int(65+70*y/150),int(145+65*y/150),int(205+35*y/150))
            else:
                ridge=190+int(25*np.sin(x/42))+int(12*np.sin(x/13)); px[x,y]=(int(35+30*(y-150)/150),int(105-35*(y-150)/150),int(55+10*np.sin(x/20))) if y>ridge else (95,115,130)
    ImageDraw.Draw(im).ellipse((350,35,405,90),fill=(250,220,120)); im.save(source)
img=Image.open(source).convert("RGB").resize((320,200)); arr=np.asarray(img,dtype=np.float32); pixels=arr.reshape(-1,3)
# K-means implemented here directly: initialize centers, assign pixels, update means until convergence
rng=np.random.default_rng(42); k=5; centers=pixels[rng.choice(len(pixels),k,replace=False)].copy()
for _ in range(30):
    dist=((pixels[:,None,:]-centers[None,:,:])**2).sum(axis=2); lab=dist.argmin(axis=1)
    new=np.array([pixels[lab==j].mean(axis=0) if np.any(lab==j) else centers[j] for j in range(k)])
    if np.allclose(new,centers,atol=0.5): centers=new; break
    centers=new
seg=np.clip(centers[lab].reshape(arr.shape),0,255).astype(np.uint8)
Image.fromarray(seg).save(OUT/"segmented_k5.png")
fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].imshow(arr.astype(np.uint8)); ax[0].set_title("Original image"); ax[1].imshow(seg); ax[1].set_title("K-Means image segmentation (K=5)")
for a in ax:a.axis("off")
fig.tight_layout(); fig.savefig(OUT/"segmentation_comparison.png",dpi=160); plt.close(fig)
print("Image segmentation saved to",OUT)
