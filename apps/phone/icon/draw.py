# The overprint A: two inks that cross at the top, and a third, round one where the crossbar would be.
from kit import *
import sys
M='style="mix-blend-mode:multiply"'; C="#1fc4ff"; P="#ff74cc"; Y="#ffc61a"; PAPER="#f7f3ea"
def A(c=C,p=P,y=Y,bg=PAPER,top=196,w=196,foot=858,x=132,ty=156,r=100,cy=604,extra=""):
    # top: width of the crossing; w: width of a leg at the foot; x: where the left leg stands
    l=512-top/2; R=512+top/2
    return doc(bg,poly([(l,ty),(R,ty),(x+w,foot),(x,foot)],c,M),poly([(l,ty),(R,ty),(1024-x,foot),(1024-x-w,foot)],p,M),circ(512,cy,r,y,M),extra)
V={"F as it was":A(top=192,w=192,x=138,ty=170,foot=854,r=96,cy=600,c="#22c3ff",p="#ff7fd0",y="#ffc21f"),
"F1 heavier":A(top=224,w=224,x=112,r=112,cy=612),
"F2 sun touches":A(top=212,w=212,x=118,r=136,cy=640),
"F3 deeper inks":A(top=216,w=216,x=116,r=118,cy=620,c="#00b4ff",p="#ff4fb8",y="#ffbe00"),
"F4 white":A(top=216,w=216,x=116,r=118,cy=620,bg="#ffffff",c="#12bdff",p="#ff66c4",y="#ffc400"),
"F5 green and coral":A(top=216,w=216,x=116,r=118,cy=620,c="#2ad3a0",p="#ff7a6b",y="#ffcf2e"),
"F6 bigger sun":A(top=216,w=216,x=116,r=164,cy=664,c="#10bcff",p="#ff66c4",y="#ffc400"),
"F7 bar":doc(PAPER,poly([(404,156),(620,156),(332,858),(116,858)],"#10bcff",M),poly([(404,156),(620,156),(908,858),(692,858)],"#ff66c4",M),rect(262,556,500,130,"#ffc400",M))}
if len(sys.argv)>2: open(sys.argv[2],"w").write(next(v for k,v in V.items() if k.split()[0]==sys.argv[1]))
else: sheet(V,"sheet9.png",4,"p-")
