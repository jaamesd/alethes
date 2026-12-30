# The logo with rounded corners: every corner is an arc of radius r. Overlaps are drawn as shapes, so it needs no blend modes
import math, subprocess, sys
from PIL import Image
L=[(400,156),(624,156),(336,858),(112,858)]; R=[(400,156),(624,156),(912,858),(688,858)]
def rnd(p, r, only=(0,1,2,3)):
    d=""; n=len(p)
    for i,(x,y) in enumerate(p):
        if i not in only: d+=f"{'L' if d else 'M'}{x} {y}"; continue
        a,b=p[i-1],p[(i+1)%n]; u=[(a[0]-x),(a[1]-y)]; v=[(b[0]-x),(b[1]-y)]; lu,lv=math.hypot(*u),math.hypot(*v); u=[q/lu for q in u]; v=[q/lv for q in v]
        ang=math.acos(u[0]*v[0]+u[1]*v[1]); t=r/math.tan(ang/2)
        s=1 if (u[0]*v[1]-u[1]*v[0])<0 else 0
        d+=f"{'L' if d else 'M'}{x+u[0]*t:.1f} {y+u[1]*t:.1f}A{r} {r} 0 0 {s} {x+v[0]*t:.1f} {y+v[1]*t:.1f}"
    return d+"z"
TOP=[(400,156),(624,156),(912,858),(112,858)]
def mark(r):
    # the feet are rounded one by one, the top as a single shape, so the crossing still fills it
    l,q,t=rnd(L,r,(2,3)),rnd(R,r,(2,3)),rnd(TOP,r,(0,1)); c='<circle cx="512" cy="612" r="112" fill="%s"%s/>'
    return (f'<defs><clipPath id="legl"><path d="{l}"/></clipPath><clipPath id="legr"><path d="{q}"/></clipPath><clipPath id="legt"><path d="{t}"/></clipPath></defs><g clip-path="url(#legt)"><path d="{l}" fill="#1fc4ff"/><path d="{q}" fill="#ff74cc"/><path d="{q}" fill="#1f59cc" clip-path="url(#legl)"/></g>'
      + c%("#ffc61a","") + c%("#1f981a",' clip-path="url(#legl)"') + c%("#ff5a15",' clip-path="url(#legr)"'))
def full(r): return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><rect width="1024" height="1024" fill="#f7f3ea"/>{mark(r)}</svg>'
if __name__=="__main__":
    S=Image.new("RGB",(4*540,720),"#f7f3ea")
    for i,r in enumerate((0.01,20,28,40)):
        open(f"out/design/logo-round/r{i}.svg","w").write(full(r))
        for j,w in enumerate((512,64,32)):
            p=f"out/design/logo-round/r{i}-{w}.png"; subprocess.run(["rsvg-convert","-w",str(w),f"out/design/logo-round/r{i}.svg","-o",p],check=True); S.paste(Image.open(p).convert("RGB"),(i*540+(0,60,160)[j],(0,560,576)[j]))
    S.save("out/design/logo-round/sheet.png")
