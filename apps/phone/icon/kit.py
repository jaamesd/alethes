# Shapes on a module grid, and a sheet of marks at real icon sizes.
from PIL import Image,ImageDraw,ImageFont
import subprocess,math
SKY,LIME,PINK,AMB,VIO,INK,PAP,GRN="#1cc8ff","#c4f032","#ff9ee5","#ffb52e","#6f55ff","#0d0e13","#f6f2ea","#12d98a"
def rect(x,y,w,h,f,o=""): return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{f}" {o}/>'
def circ(x,y,r,f,o=""): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{f}" {o}/>'
def poly(p,f,o=""): return f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a,b in p)}" fill="{f}" {o}/>'
def quart(x,y,u,c,f,r0=0):
    # quarter disc or ring in the cell at x,y with its centre on corner c (tl tr bl br)
    cx=x+(u if "r" in c else 0); cy=y+(u if "b" in c else 0); sx=-1 if "r" in c else 1; sy=-1 if "b" in c else 1
    if not r0: return f'<path d="M{cx} {cy}L{cx+sx*u} {cy}A{u} {u} 0 0 {1 if sx*sy>0 else 0} {cx} {cy+sy*u}Z" fill="{f}"/>'
    s=1 if sx*sy>0 else 0; return f'<path d="M{cx+sx*r0} {cy}L{cx+sx*u} {cy}A{u} {u} 0 0 {s} {cx} {cy+sy*u}L{cx} {cy+sy*r0}A{r0} {r0} 0 0 {1-s} {cx+sx*r0} {cy}Z" fill="{f}"/>'
def doc(bg,*b): return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024"><rect width="1024" height="1024" fill="{bg}"/>{"".join(b)}</svg>'
def mask(s):
    m=Image.new("L",(s*4,s*4),0); ImageDraw.Draw(m).rounded_rectangle((0,0,s*4-1,s*4-1),int(s*4*.224),fill=255); return m.resize((s,s),Image.LANCZOS)
def sheet(out,name,cols=4,pre="m-"):
    rows=-(-len(out)//cols); S=Image.new("RGB",(cols*600+20,rows*660+20),(214,214,216)); D=ImageDraw.Draw(S); F=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",34)
    for i,(k,v) in enumerate(out.items()):
        open(pre+k+".svg","w").write(v); subprocess.run(["rsvg-convert","-w","1024",pre+k+".svg","-o",pre+k+".png"],check=True); im=Image.open(pre+k+".png").convert("RGB"); x,y=30+i%cols*600,30+i//cols*660
        S.paste(im.resize((420,420),Image.LANCZOS),(x,y),mask(420)); yy=y
        for s in (120,60,29): S.paste(im.resize((s,s),Image.LANCZOS),(x+440,yy),mask(s)); yy+=s+24
        D.text((x,y+434),k,fill=(20,20,20),font=F)
    S.save(name)
