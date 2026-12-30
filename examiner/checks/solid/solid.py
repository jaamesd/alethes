"""Is the face a real 3D head in a real 3D scene, lit by this phone's screen?

    analyze(video_path, imu=None, schedule=None, capture=None, depth=None,
            situation="direct", video2=None, mirror=None) -> dict

Evidence for a human reviewer, each item with its own number, status and reason.
Every threshold was set on simulated clips and is provisional: see SOLID.md.

  device D   x right, y up, z out of the screen
  camera C   x image-right, y image-down, z forward; v_D = diag(-1,-1,1) v_C (front)
  template   canonical face, x image-right, y down, z away from the camera, mm
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("GLOG_minloglevel", "2")

import argparse
import atexit
import base64
import hashlib
import json
import math
import struct
import sys
import threading
import time
import urllib.request
import zlib
from dataclasses import dataclass, field

import cv2
import numpy as np

from shared import films

VERSION = "solid-1"

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_REV = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

FRONT = np.diag([-1.0, -1.0, 1.0])
BACK = np.diag([1.0, -1.0, -1.0])
SCREEN_MM = (65.1, 141.1)
# screen centre from the front camera, device axes; capture.json may override it
SCREEN_CENTRE_MM = (-4.0, -66.0, 0.0)
DEFAULT_FOV_DEG = 60.0
SAMPLE_FPS = 15.0
GAMMA = 2.2
G_TO_MM = 9806.65

# ---- thresholds: PROVISIONAL, set on simulated clips only
MIN_FRAMES = 20
MIN_FACE_PX = 90.0
MIN_POINTS = 35
# 1. motion
MIN_VIEW_CHANGE_DEG, MAX_VIEW_CHANGE_DEG = 7.0, 40.0
MIN_SHEET_VIEW_DEG = 8.0
MAX_SHEET_RESIDUAL_MM, MAX_SHEET_RESIDUAL_PX = 0.2, 0.6
GAIN_FLAT = 0.20
GAIN_SOLID = 0.33
MIN_RELIEF_CORRELATION = 0.5
MIN_RELIEF_POINTS = 200
MIN_PICTURE_EXPLAINED = 0.5
# people turn their heads after the phone: a low value is no evidence against them
FOLLOW_SOLID = 0.5
# without the phone going round the face, or the view changing in step with it, the share above is a ratio of noises
MIN_FOLLOW_TRAVEL_DEG, MIN_FOLLOW_CORRELATION = 7.0, 0.5
MIN_ACCEL_CORRELATION = 0.7
EYE_SPACING_MM = (45.0, 85.0)
# half of a small adult's: a head that moves against the phone as far as the phone itself looks half its size
TOO_SMALL_MM = 26.0
# of the filtered movement: below it the noise of the face points shows
MIN_SWAY_MM = 3.0
# 2. light
MIN_LIGHT_R2 = 0.15
MIN_TINT_SWING = 0.01
SHADING_SPREAD_MM = 8.0
MIN_LIGHT_READINGS, MIN_LIGHT_S = 60, 4.0
MIN_MAP_REPEAT = 0.55
# share of either half's colour changes that the other half's do not go along with
MIN_HALVES_APART = 0.2
HALVES_SOLID, HALVES_FLAT, HALVES_CORRELATION = 0.15, 0.04, 0.2
SHADING_SOLID, SHADING_FLAT, SHADING_CORRELATION = 0.35, 0.05, 0.25
FLAT_AT_MOST = 0.12
MAX_SCREEN_SHARE = 0.6
# 3. glint
MIN_GLINT_FACE_PX = 200.0
MIN_GLINT_R2 = 0.25
GLINT_TO_SKIN = 1.5
# 4. artefacts
MOIRE_PEAK = 3.6
EDGE_LINES = 0.55
# 5. learned model
PAD_ATTACK = 0.5
# 6. depth
DEPTH_SOLID, DEPTH_FLAT = 0.35, 0.2
# 7. mirror stereo
MAX_STEREO_DEG = 0.7
MAX_PLANE_SPREAD_DEG = 2.5
STEREO_SOLID, STEREO_FLAT = 0.35, 0.2
# replays reached 0.38, live faces 0.9
STRONG_LIGHT_R2 = 0.6
MIN_STEPS_S = 6.0
MIN_ODD_STEPS, ODD_STEP_SHARE = 3, 0.25
# against the colour changes of a whole view that follows the screen: a part short of its light shows less
MIN_PART_SWING = 0.5
MIN_EXPRESSION, MIN_EXPRESSION_AGREEMENT = 0.05, 0.5
HALVES_MAX = 1.5

# MediaPipe canonical face model (Apache-2.0): 468 vertices in 1/100 mm, then its triangles.
_CANON_V = "c-kG*YjhNa6$kLy+1+{U&dy_J_LYZ*q+m;dC}N9%yp+%!1mPf@@~#FjK~ajlj7kxSf>?SG6c8c;qCBdH1}!SsB#Hq=1J)oa5_#mYdF<|NHv5>Fo!#!gU;gKwd+&$)<^Bkwu5Z4NAods|3JKy$@|f?=%xP<PfFSP59LjZ`v`i@=h@)(+w<6+pT;d4gq;Oav2(Qd~2%@ZLqeKuj(Jn7R)TxcR&Qi4^H=P(R%++f`dvdwB_eL(AJ^OR1cV3hUqC`KR|CdaeerI5M+i1^X;&i;9W`vEg&*{tjglLi;%Wn&>WoL4)Cbu!1ur9WnQ^alY8ZIp?iZ0+b3H6bfb2C4xcN_hqV_-6KbC7f}T<KWCeRt~$Q%?N3YZ$waxz%54&XDdkvwd;zLG!pe$y2G%>|5ulNezr1mR~oj)iR|`bE)0#cjK#i=Zmv4pBjw?V&*p)vGCcR!9t0vT)Sv(mQHCi(*O4UU8^;}^*kDyXkK&`XMSt>EWawcPim6naI<(xc&778;5GYbW0=?{Kb0)t4hT15*)SnCv`-0@YO{@YeVKQV*`$5ttxT|yGh#)uG%`_qsrPgD5&pd9HD-8@$KRJm$s^+-dAB^Kuk7~id{OsI?>i2r|J^{H^j_C~QE=vU*11Pgi_G28WnRe`5gqIqt^GsYBKI1T_1nCWgfDVXOeQymk4n3e4@R1Vsp+_}B5=PxMl~fOy-Xb^_n42VZY7hxD_AW*U_RXQC(onivEG+FTg;=Oa?dB`-0&|-R{JEp#eG8C6mE8p)8e6o`@2+0=tp-$qBUldU%A<7ypSM>2ehvO*HV|lrP7+z+3<GhxLKU)_HNXtY0oIj%=T2!`*UIp*(6$GRfJods8yx+D6yWgg^L}N!YBL{{BkueuasU&Hgs1?uj)JHv&uiUbAfy1+SHJulj6R}X{OY*w`-Gq1A8Vlg0%`S_F6fP>(V#de|2~0i%c<4-*MFXCbhb!&ia<~MEJkt7q0x+LhArwW8!h!IpJ37jD3Unt!ZQHJ!3l~<{WxR_hxQ`!<8-9_ve44&9vMuH{Q69{e5b?KAL_+qO@V@K6hiN(!p_G>us6ue0y$v)ITEGkP0|H;FqM!2{CVNFB@D!m-NPOT_D-Emh{Kjp<Nq#_E{&iKg3@qcO*Xh)h9lfU8=nwIG>!K{Xt4~oM8ggvFJ$lZhluR!8GtsBpu-m(&5g^)CMZ1pSYS4R>zLF_Bry^bJuHVg4iB7l>3fJSC5GE;~d+_i^)aoN`82%k*(tS;AB^l7L${m_5A$!YtABJS8S(qpl~d@!ucvcP5qs7uj{#+PO&IGP5qGltBW88C5HG!ZBu-KGRk<=81EZs`Vyyde|nBvrTi2*-nPOa#^jrSbhYZ^TNk=71W$BsF^8u<cD&6$o4#zT&TW2iEnhYgeZK_wAKKO>p3i<{ydJhF6-Gh0Oz|5JhE^-z>#p8eN<y2|^@e+4>PTd|^l9=+<bot8hpHV?YySt)8tIXq3CW?(sp(bpRHaoPz`ZPT+7Rbp;X=xc>=Ms*PgKV;r1>Ogx|gR0cO1=mQes=1XP9?VHa|f$Q1AN(7#+l2xqI~M_vLK)SK9z3FCA)ICEpR#x?A{E;-(gsHph#Cgh)rT+F<d?{@apsq-)`t_!xeivGhijtZQqtGnAjzrNIc-A6weq!7qqbhPUy<gVnJ{yBvNw^q#Z4W3O69%<J0}D;E7mvGt7drZG3YHLyV6Vo1Iv>4-Tmf1vi2D=40dZ{%Il*}hl!%c7#r<9mf@XoqVo|4mPjeai8-TLyVCTN`?s8pQe4FYT|pM#bvwJNcr-3@RW@P2Epd3oY7kCN79K50K9#w(4i~jAv_l2RX-YF-NA~%^#8ZT7NN5Hd~Bsc|(k5t<v*+X1zWvzajInwmh&~OS68#ZyaKu5H;f=mT^}^S{yNMT6m$8b6v7P?^+R7ziolBC-PzJBnOOL&%xMw9>%VeVC*Ue#%|_d>`DiWJ;1}*2_lSbl40ys2F5OwU~Fjtj6LFov4u_;dya&$3rQHe+YV!&rD5#jHW*t#!PvPD7<=3TV^s@`tx;g?DGJ7xQ!w^v3dX+WhOw;{7`uyyu^|b@zU+swU)o^ob_T}Y&cWF6c`){v4aWXV!r0v`jICv0Y_$wyM^Z3$mIKC~cfi=QE*N{=17lN87(2%cV>|pX_5cZEBQ_ZOB?V&@8;q4$7|Sv+wu*tVC#^8{GyDIIwZT{q31dksj6Flb*tbX+yOxBplSvqBp<wKE3dS~4Ft(J2vEx}7yQUDvmeA1k6&kwEBBASgJ9K@6gsy{F=$hrA>whTd>QbQVX$iXS5TI){16^0yq3gpGbgiJF>tYeQF7ZOw2WaT}ybN7^cIcXChprO>&~>W<U8hUXwVi{m>sjbpNJH1VN$C2yAG)@9plghPu2U%JI_@^;`jj2I>J)Sx=Z3C-utV3!3ZUzF8oKVaLf0)abiF1+*JM6){oV^*>+_)Nau&LNNI=(-40L4z&~-KsU8^|gx|4yf^Zd}&Wrwa?Iq2FhK-YI15LIO$YBLQ{`+N{pWgzN14v1RCLDbniM6DAb>ZU@7S|>nMm4c;BHduO<gr#?gP*mlhXt5oN-s6L!%`_CPu|iQh3qJ?v!_O%;_*rX%pFtb^9BPN34hnuAq~T{713yCy{493D&;1JgJZXiW#di4FPr=W7X!tqC13xn){M<pqPdf=Yf3?BP4lA7eiG!023n$k(;H1XG$=954vP6QDjW#$*QE+mQ04F&PP9EanWU~)Wh9o$7DgY-ByWnKd1}B%=;N&4YoZM@LlUFG?S?++7V_a~uSAdg(8%~Z;;N%MhaI(S;CxZf<Y~tYLbrw#Zq~YWc3QnqpaB{UBPOi4X$t(#czp=o{5D6z+Y;f{L3!EHpfs>UKoDACFByEF}wIZCXli=k405j;V-2"
_CANON_F = "c-kG8WnfiT7KPUeP6@8TJrLX>K|+HCf<q|o?(PJF2M8g!Q#@E8KyY`LmbTQLPQ9I$=}cw5@aMj7y`1-6?zw00we}%x(gOXilFFpnUg6=+<R|_^wY<#{ZmT}JsDWPK%$}oCdQ)Se1&)JC=`~ALTvjb5y#}RSh3e(2?(M0XrmuAky6P9uG}c#fAnVJsrYcm$t)TK6<Y-pKuwuOOLD8-XO;c}Q^B_-Cj9%zEbj{yDF$!^%E4Z0n*HE>AqC5n8T}QND%X~x!c%9~DUa!^A0nKuZXL}=ex<xCX7$1T*si1o}(ls<llhqUI;VIA{1-h!UyS#$cO4XpMj)a1hMeV(g>pG242dKSALhIDc`90JV6su|~0OfaeC{`JL#BaKUuIQ=uK}UQKy25v^=UXHB##7n=t@mjtSUFwC>s(Q(YOifj9bbe})s!_G-BV{+vjNJ^`e0NKUv^JV))alIE6`<s1x?X0C;PCU>51Ob9w^y&peL&D2F|Tc%B{}I#kGNRLAh1aQ(VJQYNJ&u4NY-FsEyJ&*6CeT#k5`Xp;+&Lim8~lvWNB9!wc+Z4C)ZHMQ?ha*ZPW1>Ymy``#c;vsWIN}kzT4ry2SrB67>vPq($EA7T&G?x~sv^UeAU4tD-Brh$B=-E%ZMXLFI$$D82GH1J?|ytU^#8*Mu_YZ%y)FDyRZlsmahJCqM<%#Nn>#?ut?mO@YF_3X0;n@AoF2`&r%B0cgJ;LT9zx^?ggXb?en0-D1DecIy`R63*QW=T3TP4HWJZ&`CJltKs9QCQvxP)dQ7_oz2NLC%YR8HE<Uwr}jImlYCzfR7QKDtiB69&^XTON-t9~XLVW{c{P;G{sg)y`_q#e$qofN80x7Ve(Wv2tn>O!kD$l?H*{WhfakfewyB8bLIK_iZBu&B_fr?sOYP7TXuf}kUg|%(<(*EaYx+*{&@CT^t|`hD-Nr*TL=o(M8&n-=h>AKhzg<_Cm0A0sv}<NmXJ>GCkI^I**Ci-}zknvOeuq!9{zKMmfp+*j^r2e#o}0VB`spXNgzk9&)Q{R9;8xWBK+V<!Xn<Eh16A9LebVjpTzixXE%y7+bLx7wMO_C`%Uz(^9t#C&s0(<PV|7E-bqFfp$IuOp;_S`vVy)%uErmvUKeSc@oX;mbTkol=qM>{q551?eKIb5RtXld+g`sn<4b|f8<?#s4-a<~_DJYLWfEMbAGdj*sm823p(>T;JD2ZMX;*Ru+QEH|NP>5fLMscokab|{dW<ofh;iy$m4|>rR_o5d~)mOR-UGdk@R6X?&clAq+(>z^(hWImRoPu1~ZCy*lR9j`C!fp%=(|>ix51d!O=m*`0?)Ycu7v*(7S8^3K*G$cU`gt?dT+LjDp5K?A--!Mnfoco&;okGQEcf16Ra6Pe>*i2nUBnCC@aLL{7fggQJ3fun7w+yEoPdd(jqa#1&?H%Tl-pJ%Ui&+@^Jo@SiE~(pvzLyuS5qUPLS6`cN4+HZ0QK^a8aWOn`CaItW_p(Y)CT3(MhTkbASgfevV<DhO^xiuYXVVaq4K(^gVgm+D)|vLehYOQx}`|YSXK|B1_yH9vZ7W%W$2m7Jc~O#i?>u9N_KrHM5X*+&TE(kD6by4C5pX71-O{!x`?)_o?@V4-U4k^S6^Un$FaAcDGPMLrJ<SB={%>SPK#2TvCuqkhl=X3_uvsv@Q6G3#Szp!=&8>0tn>O)_I#ZBL0vr)s=}H*ZpWJ8tjY!LaR@YAHF$D0-G)xrh-X?8)fbA=XkT<+FVPHrt~a2Io(RprxwGMME%CT=$^m6_1*jE!GMHUi!H&$OUu8wzh00LB<*3>I)NB*ogv$9_=qHtPYrL-s-ZvN@%#W%LRm1CZxEfv`sS0>pHB?0?lHPmV$LPJ!^sbVj<9-WzhCk-S6C?4&idqNdbSiX;nmtTa?WdxiP-}6hr%;mOJkHadq%~TmmC!gRLu(XFErhr!wKj~N7J?cIHKTLwQy=>0boy6DDDAorRS+-ei!aQ;3#LMwoCwWOV>fX#zoEYBj#oBAML~V(Z{^*d{x(A4{8oEZQ)q-%vm(*QmBOmVP!m4e9Tka3x8l4F#G`vbJ;_K@P;IHHC=VmUG{*a)P!SM`#y33Ly|hICqSi*EK8KdzB%#j1HHW$=3<`BuC<nc+0MF<#&#1auLnvr2e+hGTuG!U94WTecL)q!wMV*Cf7S$!oWI>I9vZxh3C!Yt>1E-R~@}Z_dRrRO-qW1Drc?Iy<nK*3%v_Y%5$3{M;Zro#ID3SY3LG^J)?eugUC8MrGY1fRX2-Y-nA9k=C>zkq8fck2=$9R+vYO$7TBs9kKX;cZPc)1(spxz-%EJrPc4(g;+-ObN6LGLR+l<I2G1kP|>&P)Z)Ob6A0>bgBtk)%+_SGiuLyZnc1A$m?tUURuPnJ0wIQ=j}Z1=SE*MV37HDoq}tTioP&&^MtY%I12U;c}eej;agQa|ft`&iOpO_Y->Wr}Wsus47rx@<}I8azQf5Xf1>~c_*||<?)nYhpQ=`(iRHh4Aeq(_a(CEB(mrix(r?Nm(XP0@IY$zU)1azWrha26!baIF4!G-b|d+02oy{<Zi-rm^JL|k748Ui@F*xNdzDJfR-<O$r+&+!zJ;1lYuo4*sq~7A^#3xbwooIo*#sXVn?2SFyz&rgHuRVtGSQvsA!8Ize}m|6@u>M;$PBTAsbZ)8AaN{oCg^v3p}Py>3pMb99#D6(>m*cppW)uax%ZFo+#uA)P%XTnH$IW(61_Fv{oPy3p;@di%9?Q2)YWOIs6T{0;)Gr2xn5H`&e>Hc?Rp(Ggqh|aoU#y8&L8?mnfQN7qVnKDr(9Vd;6b;c-2NUyc@CMgIhk`a^G;<{9Mpoo(TA*cnXENko1s2F2mQt!W+GMnPNFKwZ#_lLgI;QZ|HtRwRGjjuvd5xYKylR0JgO&w%GpLvn~B;AZO{xarF*TVbM2?6O-Cg`YpA20-b@{x<KE(-o#eD@s3bDsaX+AE_S8nGsn0;~;wh8Jc-zT%D>-lTQ9Gd>T0+*^g(L1FYXxv^?f_^PdpzFvJxf2czYn1C{ssCuZK`9vSW%YG?n3Q_cvUt$<27ctY}5kofm>ul&GTetgl)_S31skC)JkYOe+y(?+Nwa+!(9TYmOxZlvPVU-N(9-XGE~Vepa?QU7Bb`*GGu9TP6pIxP;q+CT%3OcUcVKeorT&0ZKQ8UlHqHR;Rh)z6zMY1eLQOsnc*&(VK*~W5~?TkfIc~ZRQQ-gI9n&60e%m<L4IgKX4uUR^=EIEp!z|3IU6TA9p7^@o-^y6LQQ}^U|t^XF5aZEOwbRZ;r<mG%liAi%laSL!#mJ@{{a2S>~omR`Hal@1TPzj+7B(#RzGC&zMw<;Rl}i&UH~0pemsbmmB7m$(Tm2R4x|y^pPTRep6{&0v%8O)1^rB4Pjo}PAe!#G3QD9Wr=UWaO~RN#x-y$2LaUtub!9GD<4||TJ5JzPp{V0f7v`R|Op2YDS<+^l2B;HIXXd-L-pzb>8&w}#%bJs@(N6H|<ceN8s$o!q=R>`;o*A}=PcccRstmNwji5HXU&9-C|1?}0szJYPgW3oe=M2|}OG6uY|1|12GjB54?=5ED;?PF&*csF@CdmWr=R>B+P0)6qg&xuy$I^>R(Tn29w-ZsDp?LP~F3;|Jp52ek6em&bpy%|ZskrM5oHbDi&{Q9VmN03OSe>41Z*ps%SIO0=gCzUie#D)ZU{7|Vu0XfRMT6<4{pqB0@!xW&!B7)CD~11UDgWC$Itr!uZRircH`OKSy`gm9#ZapEK%r#J2UO|+YV#NRUUSrPs2^u?{Hux$c-033_*+^>4A4E_banrv*7{Z@p_>kcS~H7v@?~bRFL9f{agt7W&}dW!lITCwQz6pm5a<H^>NC`3|E(){%~#CQe?foa?gdd-aQdtMN?)V@g#IFH7eHMldtYNVd4ZO%p@N_na2He%G*;K4F8&63!3_AwTbThb=-<@KR@AT11$y`vGV_OI=JV77>6uzMk2(#X;r)-`0H_!lyB_KclkHi5q>q_y4F!;;i=fWI>G0p8u%WZO|1m0^(=)pjWp*n@mOh926#9g@_$eM;43B<ERzHs#2Yt%iRGV2TFSAlR-GyrVN9YIge|2WhFlNuz?DJw&D71(Dug)~^6O%w|*0e;0K?BH;N2!HGYT<3AKu7%!bd>Ke#dqfAJHvSHwOxwm9){Y)*_g^1PULJHg|>4}E}^>65w0`aenVGy1U+Ql{}pwe9UR2o#;}Wzp-27=iou(rai?=Q(|8Snq8$VMMz4!@JiYEPYBLngn(?R+^t7SOT(R`DZqO<E+Xtvy^u~C9$BG+#HXijJbeQ)?z~8|OnYDMJVxb$<eu7I-`wh6q6exlFJ&Ni_2cN^tvY9SE5z4}xSQ_;YZrsU*IFp(1sZRcbl#mIPfiro@#mPK{`1>W)Xy^+PYeT#vJKhnEj|8GRLTRt7$Y9a9$}#d-JyZv%BR#MY+3y(HuNyhAE~-7$L5-Mg>$scRGuv*1B76~Qum1ynCf-p"

_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
_EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# landmarks that hardly move with expression
_STEADY = [6, 168, 197, 195, 5, 4, 33, 133, 362, 263, 127, 356, 10, 151, 9, 234, 454, 93, 323, 109, 338, 54, 284, 117, 346, 50, 280]
_IRIS_A, _IRIS_B = 468, 473

_LOCK = threading.Lock()
_MODELS: dict = {}


def _canonical():
    v = np.frombuffer(zlib.decompress(base64.b85decode(_CANON_V)), "<i2").reshape(-1, 3) / 100.0
    f = np.frombuffer(zlib.decompress(base64.b85decode(_CANON_F)), "<u2").reshape(-1, 3).astype(int)
    v = v * [1.0, -1.0, -1.0]
    v = v - v[[33, 133, 362, 263]].mean(axis=0)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn *= np.where(fn[:, 2:] > 0, -1.0, 1.0)
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return v, f, n / np.linalg.norm(n, axis=1, keepdims=True)


CANON, TRIS, CANON_N = _canonical()
FACE_MM = float(CANON[454, 0] - CANON[234, 0])
IPD_MM = 63.0
TPL_SCALE = 2.0
TPL_SIZE = (400, 440)
TPL_ORIGIN = np.array([200.0, 170.0])


# ---------------------------------------------------------------- models

def _cache_dir():
    d = os.environ.get("ALETHES_VITALS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "boreal-vitals")
    os.makedirs(d, exist_ok=True)
    return d


def _fetch(url, sha256, name):
    path = os.path.join(_cache_dir(), name)
    if not os.path.isfile(path):
        part = f"{path}.{os.getpid()}.part"
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            f.write(r.read())
        os.replace(part, path)
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != sha256:
            raise RuntimeError(f"{name}: sha256 mismatch")
    return path


def _models():
    if not _MODELS:
        import mediapipe as mp
        from huggingface_hub import hf_hub_download
        from mediapipe.tasks.python import BaseOptions, vision

        yunet = cv2.FaceDetectorYN.create(hf_hub_download(YUNET_REPO, YUNET_FILE, revision=YUNET_REV), "", (320, 320), 0.6, 0.3, 50)
        path = os.environ.get("ALETHES_FACE_LANDMARKER") or _fetch(LANDMARKER_URL, LANDMARKER_SHA256, "face_landmarker.task")
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path), running_mode=vision.RunningMode.IMAGE, num_faces=1))
        atexit.register(lm.close)
        _MODELS.update(mp=mp, yunet=yunet, landmarker=lm)
    return _MODELS


def _detect(frame):
    """Largest face as x, y, w, h in frame pixels, or None."""
    h, w = frame.shape[:2]
    for side in (640, 320, 160):
        s = min(1.0, side / max(h, w))
        img = cv2.resize(frame, (max(16, round(w * s)), max(16, round(h * s))), interpolation=cv2.INTER_AREA)
        det = _models()["yunet"]
        det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = det.detect(img)
        if faces is not None and len(faces):
            return faces[int(np.argmax(faces[:, 2] * faces[:, 3]))][:4] / s
    return None


def _landmarks(frame, cx, cy, side):
    """478 landmarks in frame pixels from a square crop, or None."""
    x0, y0, s = int(round(cx - side / 2)), int(round(cy - side / 2)), max(32, int(round(side)))
    m = np.array([[1, 0, -x0], [0, 1, -y0]], np.float64)
    out = min(s, 384)
    m *= out / s
    crop = cv2.warpAffine(frame, m, (out, out), flags=cv2.INTER_AREA if out < s else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mp = _models()["mp"]
    res = _models()["landmarker"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None
    p = np.array([[q.x, q.y] for q in res.face_landmarks[0]], np.float64) * s + [x0, y0]
    return p


class FaceFinder:
    """Landmarks frame after frame, re-detecting only when the last crop no longer holds."""

    def __init__(self):
        self.box = None

    def __call__(self, frame):
        for attempt in range(2):
            if self.box is None:
                b = _detect(frame)
                if b is None:
                    return None
                self.box = (b[0] + b[2] / 2, b[1] + b[3] / 2, 1.6 * max(b[2], b[3]))
            lm = _landmarks(frame, *self.box)
            if lm is not None:
                lo, hi = lm[:468].min(0), lm[:468].max(0)
                self.box = (*(lo + hi) / 2, 1.5 * float((hi - lo).max()))
                return lm
            self.box = None
        return None


# ---------------------------------------------------------------- inputs

def described(path):
    """What can be used of a capture.json. It is optional, so a missing or broken part costs that part and nothing else."""
    from shared import picture
    from shared import made

    capture = picture.usable(made.told(path))[0]
    numbers = lambda v, n: isinstance(v, list) and len(v) == n and all(isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q) for q in v)
    # read here and by nobody else
    for part, name, fine in (("extra", "first_video_wall_ms", lambda v: numbers([v], 1)), ("screen", "centre_from_front_camera_mm", lambda v: numbers(v, 2)), ("back", "position_from_front_camera_mm", lambda v: numbers(v, 3))):
        if part in capture:
            within = capture[part] if isinstance(capture[part], dict) else {}
            capture[part] = {k: v for k, v in within.items() if k != name or fine(v)}
    return capture


def _matrix(k):
    """Whether these are a lens's four numbers."""
    return isinstance(k, dict) and all(isinstance(k.get(q), (int, float)) and math.isfinite(k[q]) for q in ("fx", "fy", "cx", "cy")) and min(k["fx"], k["fy"]) > 0


def intrinsics(capture, width, height, key="intrinsics"):
    capture = capture or {}
    k = capture.get(key)
    if _matrix(k):
        fr = capture.get("frame") or {}
        sx, sy = width / float(fr.get("width") or width), height / float(fr.get("height") or height)
        return np.array([[k["fx"] * sx, 0, k["cx"] * sx], [0, k["fy"] * sy, k["cy"] * sy], [0, 0, 1.0]]), "capture"
    if capture.get("hfov_deg") and key == "intrinsics":
        side = max(width, height) if capture.get("hfov_axis") == "long" else min(width, height)
        f, src = side / 2 / math.tan(math.radians(float(capture["hfov_deg"])) / 2), "capture.hfov_deg"
    else:
        f, src = min(width, height) / 2 / math.tan(math.radians(DEFAULT_FOV_DEG) / 2), "assumed"
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]]), src


def back_intrinsics(capture, width, height):
    """The back camera's matrix, from capture.json's `cameras` list or a `back` entry."""
    c = next((c for c in (capture or {}).get("cameras") or [] if isinstance(c, dict) and c.get("position") == "back"), None)
    b = (capture or {}).get("back") or {}
    if c:
        b = {"intrinsics": c.get("intrinsics"), "frame": {"width": c.get("width"), "height": c.get("height")}}
    return intrinsics({"intrinsics": b.get("intrinsics"), "frame": b.get("frame")}, width, height)[0]


def read_imu(path):
    """An IMU1 file as an (n, 14) array; see PROTOCOL.md section 5."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"IMU1":
        raise ValueError("not an IMU1 file")
    return np.array(list(struct.iter_unpack("<d13f", data[4:4 + (len(data) - 4) // 60 * 60])))


class Gyro:
    """Camera attitude integrated from the rotation rate, whose convention is not in doubt.
    `flip`: the picture was flipped, so camera and room axes both change hands."""

    def __init__(self, imu, axes=FRONT, flip=False):
        imu = np.asarray(imu, float)
        self.t = imu[:, 0]
        dt = np.diff(self.t, prepend=self.t[0])
        # nothing is known of a turn made while the readings were missing: attitudes compare only within one run
        starts = np.r_[0, films.breaks(self.t)]
        dt[starts] = 0.0
        self.runs = np.c_[self.t[starts], self.t[np.r_[starts[1:] - 1, len(self.t) - 1]]]
        w = imu[:, 1:4]
        mid = np.vstack([w[:1], (w[1:] + w[:-1]) / 2]) * dt[:, None]
        self.r = np.empty((len(imu), 3, 3))
        r = np.eye(3)
        for i, v in enumerate(mid):
            r = r @ cv2.Rodrigues(v)[0]
            self.r[i] = r
        self.axes = axes
        self.s = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
        self.acc = np.einsum("nij,nj->ni", self.r, imu[:, 4:7]) @ self.s * G_TO_MM
        self.rate = w

    def at(self, times):
        """World-from-camera rotations at the given times."""
        i = np.clip(np.searchsorted(self.t, times), 1, len(self.t) - 1)
        a = np.clip((times - self.t[i - 1]) / np.maximum(self.t[i] - self.t[i - 1], 1e-6), 0, 1)
        out = np.empty((len(times), 3, 3))
        for k, (j, w) in enumerate(zip(i, a)):
            step = cv2.Rodrigues(self.r[j - 1].T @ self.r[j])[0]
            out[k] = self.s @ self.r[j - 1] @ cv2.Rodrigues(step * w)[0] @ self.axes @ self.s
        return out

    def run_of(self, times):
        """Which unbroken run of readings each time falls in, -1 for none; the recording's own ends give 0.1 s."""
        lo, hi = self.runs.T.copy()
        lo[0] -= 0.1
        hi[-1] += 0.1
        i = np.searchsorted(lo, times, side="right") - 1
        return np.where((i >= 0) & (times <= hi[i]), i, -1)

    def covers(self, times):
        a, b = self.run_of(np.asarray(times)[[0, -1]])
        return len(self.t) > 50 and a == b >= 0


# ---------------------------------------------------------------- one pass over the video

@dataclass
class Tape:
    """What one pass over a video leaves behind."""

    width: int = 0
    height: int = 0
    t: list = field(default_factory=list)
    lm: list = field(default_factory=list)
    # frame -> template homography and the stabilised, contrast-normalised picture
    h: list = field(default_factory=list)
    tpl: list = field(default_factory=list)
    small: list = field(default_factory=list)
    small_scale: float = 1.0
    # colour samples, taken from more frames than the landmarks
    skin_t: list = field(default_factory=list)
    skin: list = field(default_factory=list)
    around: list = field(default_factory=list)
    eyes: list = field(default_factory=list)
    crops: list = field(default_factory=list)
    frames: int = 0
    seconds: float = 0.0

    @property
    def face_px(self):
        return float(np.median([_face_size(l) for l in self.lm])) if self.lm else 0.0


def _tpl_xy(canon):
    return canon[:, :2] * TPL_SCALE + TPL_ORIGIN


def _normalise(gray):
    g = gray.astype(np.float32)
    m = cv2.GaussianBlur(g, (0, 0), 9)
    s = cv2.GaussianBlur((g - m) ** 2, (0, 0), 14)
    return np.clip(128 + 45 * (g - m) / np.sqrt(s + 6.0), 0, 255).astype(np.uint8)


# light samples: one per canonical triangle
_LIGHT_XYZ = CANON[TRIS].mean(axis=1)
_LIGHT_N = CANON_N[TRIS].mean(axis=1)
_LIGHT_N /= np.linalg.norm(_LIGHT_N, axis=1, keepdims=True)
# picture positions around the head, in face widths from the point between the eyes
_AROUND = np.array([(x, y) for y in np.arange(-1.3, 1.31, 0.2) for x in np.arange(-1.7, 1.71, 0.2)])


def _sample(img, xy):
    xy = np.asarray(xy, np.float32).reshape(-1, 1, 2)
    out = cv2.remap(img, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1)).reshape(len(xy), -1)
    # at the rim the marker would be blended into a colour that looks measured
    out[((xy[:, 0] < 0) | (xy[:, 0] > np.array(img.shape[1::-1]) - 1)).any(axis=1)] = -1
    return out


def _face_size(lm):
    return float(np.linalg.norm(lm[454] - lm[234]))


def _frames(path):
    """(time, whether to run the landmarks on it, frame) at up to 30 frames a second.
    Seconds from the front camera's first picture where shared/films.py knows them, else from the film's own."""
    cap, own = cv2.VideoCapture(path), films.seconds(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= fps <= 1000:
        fps = 30.0
    step = max(1, int(round(fps / 30.0)))
    key = max(1, int(round(fps / step / SAMPLE_FPS))) * step
    i, first = 0, None
    try:
        while cap.grab():
            if own is not None and i >= len(own):
                break
            if i % step == 0:
                pts = cap.get(cv2.CAP_PROP_POS_MSEC)
                ok, frame = cap.retrieve()
                if not ok:
                    break
                first = pts if first is None else first
                yield float(own[i]) if own is not None else (pts - first) / 1000 if pts > first or i == 0 else i / fps, i % key == 0, frame
            i += 1
    finally:
        cap.release()


def _coarse(frame, size):
    """Linear RGB at about 2 mm per pixel on the face: wide enough to average noise, fine enough for a nose."""
    q = min(1.0, 75.0 / size)
    c = cv2.GaussianBlur(cv2.resize(frame, None, fx=q, fy=q, interpolation=cv2.INTER_AREA), (3, 3), 0)
    return _TO_LINEAR[c][:, :, ::-1], q


_TO_LINEAR = ((np.arange(256) / 255.0) ** GAMMA).astype(np.float32)


def _light_samples(tape, t, coarse, q, lm):
    size = _face_size(lm)
    mid = lm[[33, 133, 362, 263]].mean(axis=0)
    tape.skin_t.append(t)
    tape.skin.append(_sample(coarse, (lm[TRIS].mean(axis=1) + 0.5) * q - 0.5))
    tape.around.append(_sample(coarse, (mid + _AROUND * size + 0.5) * q - 0.5))


class Recorder:
    """Fills a Tape frame by frame; the only place that sees pictures."""

    def __init__(self, light=False):
        self.tape, self.light = Tape(), light
        self.crop_at, self.between = 0.0, []

    def in_between(self, t, frame):
        """A frame used for its colours only, at landmark positions interpolated later."""
        if self.tape.lm and not self.light:
            self.between.append((t, *_coarse(frame, _face_size(self.tape.lm[-1]))))

    def push(self, t, frame, lm):
        tape = self.tape
        h, w = frame.shape[:2]
        tape.width, tape.height = w, h
        between, self.between = self.between, []
        size = 0.0 if lm is None else _face_size(lm)
        hom = cv2.findHomography(lm[_STEADY], _tpl_xy(CANON[_STEADY]), 0)[0] if size >= 24 else None
        if hom is None:
            return
        tape.t.append(t)
        tape.lm.append(lm)
        tape.h.append(hom)
        if self.light:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tape.tpl.append(_normalise(cv2.warpPerspective(gray, hom, TPL_SIZE, flags=cv2.INTER_LINEAR)))
        s = min(1.0, 640.0 / max(h, w))
        tape.small_scale = s
        tape.small.append(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        if len(tape.t) > 1 and t - tape.t[-2] < 0.25:
            for tb, c, q in between:
                a = (tb - tape.t[-2]) / (t - tape.t[-2])
                _light_samples(tape, tb, c, q, (1 - a) * tape.lm[-2] + a * lm)
        _light_samples(tape, t, *_coarse(frame, size), lm)
        tape.eyes.append(_eye_glint(frame, lm))
        if t >= self.crop_at:
            self.crop_at = t + 0.8
            tape.crops.append((t, _context_crop(frame, lm), _pad_crops(frame, lm)))


def read_tape(path, max_seconds=None, ranges=None, flip=False, light=False):
    """Decodes once and keeps only what the checks need. `ranges`: [(start_s, end_s)] to use.
    `flip` undoes a mirror; `light` keeps landmarks only."""
    rec, finder = Recorder(light), FaceFinder()
    for t, is_key, frame in _frames(path):
        if max_seconds and t > max_seconds:
            break
        rec.tape.seconds = t
        # wall clocks in ms resolve no finer than this
        if ranges is not None and not any(a - 1e-4 <= t <= b + 1e-4 for a, b in ranges):
            continue
        if flip:
            frame = cv2.flip(frame, 1)
        rec.tape.frames += is_key
        if is_key:
            rec.push(t, frame, finder(frame))
        else:
            rec.in_between(t, frame)
    return rec.tape


# ---------------------------------------------------------------- 1. flat versus solid from motion

def _inv_h(h, xy):
    p = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(h).T
    return p[:, :2] / p[:, 2:]


def _apply_h(h, xy):
    p = np.c_[xy, np.ones(len(xy))] @ h.T
    return p[:, :2] / p[:, 2:]


def _poly(img, idx, pts, value):
    cv2.fillPoly(img, [np.round(pts[idx]).astype(np.int32)], value)


def _surface_at(pts, lm_tpl):
    """Canonical coordinates of template points by way of the landmark mesh; NaN off the face."""
    index = np.full(TPL_SIZE[::-1], -1, np.int32)
    order = np.argsort(-CANON[TRIS][:, :, 2].mean(axis=1))
    for k in order:
        cv2.fillConvexPoly(index, np.round(lm_tpl[TRIS[k]]).astype(np.int32), int(k))
    x, y = np.clip(np.round(pts).astype(int), 0, [TPL_SIZE[0] - 1, TPL_SIZE[1] - 1]).T
    tri = index[y, x]
    out = np.full((len(pts), 3), np.nan)
    ok = tri >= 0
    a, b, c = (lm_tpl[TRIS[tri[ok], k]] for k in range(3))
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    q = pts[ok]
    u = ((b[:, 1] - c[:, 1]) * (q[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (q[:, 1] - c[:, 1])) / d
    v = ((c[:, 1] - a[:, 1]) * (q[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (q[:, 1] - c[:, 1])) / d
    u, v = np.clip(u, -0.2, 1.2), np.clip(v, -0.2, 1.2)
    w = 1 - u - v
    out[ok] = u[:, None] * CANON[TRIS[tri[ok], 0]] + v[:, None] * CANON[TRIS[tri[ok], 1]] + w[:, None] * CANON[TRIS[tri[ok], 2]]
    return out


def track_face(tape, ref):
    """Texture points followed from one reference frame to every other.

    Landmarks only choose the region and undo a planar warp; the positions come from
    the picture, because a face mesh would put a head's shape onto a flat photo."""
    lm_tpl = _apply_h(tape.h[ref], tape.lm[ref][:468])
    mask = np.zeros(TPL_SIZE[::-1], np.uint8)
    _poly(mask, _OVAL, lm_tpl, 255)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    for idx in (_EYE_A, _EYE_B):
        c = lm_tpl[idx].mean(axis=0)
        _poly(mask, np.arange(len(idx)), c + (lm_tpl[idx] - c) * [1.35, 2.2], 0)
    # mouth, chin and jaw move with speech
    lips = lm_tpl[_LIPS]
    mask[int(max(0, lips[:, 1].min() - 8)):, :] = 0
    pts = cv2.goodFeaturesToTrack(tape.tpl[ref], 260, 0.006, 7, mask=mask, blockSize=7)
    if pts is None or len(pts) < MIN_POINTS:
        return None
    pts = pts.reshape(-1, 2)
    canon = _surface_at(pts, lm_tpl)
    keep = np.isfinite(canon[:, 0])
    pts, canon = pts[keep], canon[keep]
    n = len(tape.t)
    xy, ok = np.zeros((n, len(pts), 2)), np.zeros((n, len(pts)), bool)
    lk = dict(winSize=(23, 23), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01), minEigThreshold=1e-3)
    src = pts.astype(np.float32).reshape(-1, 1, 2)
    for i in range(n):
        if i == ref:
            xy[i], ok[i] = _inv_h(tape.h[i], pts), True
            continue
        fwd, s1, _ = cv2.calcOpticalFlowPyrLK(tape.tpl[ref], tape.tpl[i], src, src.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(tape.tpl[i], tape.tpl[ref], fwd, fwd.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        ok[i] = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(back - src, axis=2).ravel() < 0.6) & (np.linalg.norm(fwd - src, axis=2).ravel() < 30)
        xy[i] = _inv_h(tape.h[i], fwd.reshape(-1, 2))
    good = ok.mean(axis=0) > 0.4
    if good.sum() < MIN_POINTS:
        return None
    return {"ref": ref, "xy": xy[:, good], "ok": ok[:, good], "canon": canon[good]}


def _rodrigues(w):
    """(n, 3) rotation vectors to (n, 3, 3)."""
    th = np.linalg.norm(w, axis=1)
    k = w / np.maximum(th, 1e-12)[:, None]
    z = np.zeros(len(w))
    kx = np.stack([z, -k[:, 2], k[:, 1], k[:, 2], z, -k[:, 0], -k[:, 1], k[:, 0], z], 1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(th)[:, None, None] * kx + (1 - np.cos(th))[:, None, None] * (kx @ kx)


def _rotvec(r):
    return np.array([cv2.Rodrigues(m)[0].ravel() for m in r])


class Relief:
    """Bundle adjustment of the tracked points as one rigid surface: a tilted plane, plus
    a smooth bend, plus a share of a head's relief. Used for its sheet poses and residuals."""

    def __init__(self, tracks, k):
        self.k = k
        ref = tracks["ref"]
        keep = tracks["ok"].sum(axis=1) >= MIN_POINTS * 0.7
        self.frames = np.flatnonzero(keep)
        self.xy, self.ok = tracks["xy"][keep], tracks["ok"][keep]
        self.canon = tracks["canon"]
        f = k[0, 0]
        p = tracks["xy"][ref]
        self.ray = np.c_[(p[:, 0] - k[0, 2]) / f, (p[:, 1] - k[1, 2]) / k[1, 1], np.ones(len(p))]
        # millimetres per picture unit at the reference, by similarity with the canonical face
        c = self.canon[:, :2] - self.canon[:, :2].mean(0)
        q = p - p.mean(0)
        px_mm = math.sqrt(float((q ** 2).sum() / (c ** 2).sum()))
        self.px_mm = px_mm
        self.z0 = f / px_mm
        x = (p - p.mean(0)) / px_mm / 50.0
        self.smooth = np.c_[x, x ** 2, x[:, 0] * x[:, 1]]
        base = np.c_[np.ones(len(x)), self.smooth]
        h = self.canon[:, 2]
        self.head = h - base @ np.linalg.lstsq(base, h, rcond=None)[0]

    def depth(self, g):
        return self.z0 + self.smooth @ g[:-1] * 10.0 + g[-1] * self.head

    def _project(self, r, t, x):
        c = np.einsum("tij,nj->tni", r, x) + t[:, None]
        z = np.maximum(c[..., 2], 1e-3)
        u = np.stack([self.k[0, 0] * c[..., 0] / z + self.k[0, 2], self.k[1, 1] * c[..., 1] / z + self.k[1, 2]], -1)
        return u, c

    def solve(self, use, iters=25, start=None):
        """`use`: which shape parameters are free (the last is the head gain)."""
        n_t = len(self.xy)
        g = np.zeros(self.smooth.shape[1] + 1)
        r, t = np.tile(np.eye(3), (n_t, 1, 1)), np.zeros((n_t, 3))
        if start is not None:
            g, r, t = start["g"] * np.array(use, float), start["r"].copy(), start["t"].copy()
        use = np.flatnonzero(use)
        lam, cost = 1e-3, None
        w = self.ok.astype(float)
        fx, fy = self.k[0, 0], self.k[1, 1]
        basis = np.c_[self.smooth * 10.0, self.head]
        for it in range(iters):
            x = self.ray * self.depth(g)[:, None]
            u, c = self._project(r, t, x)
            e = self.xy - u
            d = np.linalg.norm(e, axis=2)
            s = 1.5 * max(0.05, float(np.median(d[self.ok])))
            hub = np.where(d <= s, 1.0, s / np.maximum(d, 1e-9)) * self.ok
            z = np.maximum(c[..., 2], 1e-3)
            jx = np.zeros(z.shape + (2, 3))
            jx[..., 0, 0], jx[..., 0, 2] = fx / z, -fx * c[..., 0] / z ** 2
            jx[..., 1, 1], jx[..., 1, 2] = fy / z, -fy * c[..., 1] / z ** 2
            rx = c - t[:, None]
            cr = np.zeros(z.shape + (3, 3))
            cr[..., 0, 1], cr[..., 0, 2], cr[..., 1, 0] = rx[..., 2], -rx[..., 1], -rx[..., 2]
            cr[..., 1, 2], cr[..., 2, 0], cr[..., 2, 1] = rx[..., 0], rx[..., 1], -rx[..., 0]
            jp = np.concatenate([jx @ cr, jx], -1)
            dray = np.einsum("tij,nj->tni", r, self.ray)
            jg = np.einsum("tnij,tnj->tni", jx, dray)[..., None] * basis[None, :, None, use]
            a = np.einsum("tnki,tn,tnkj->tij", jp, hub, jp, optimize=True)
            b = np.einsum("tnki,tn,tnkj->tij", jp, hub, jg, optimize=True)
            cc = np.einsum("tnki,tn,tnkj->ij", jg, hub, jg, optimize=True)
            ep = np.einsum("tnki,tn,tnk->ti", jp, hub, e, optimize=True)
            eg = np.einsum("tnki,tn,tnk->i", jg, hub, e, optimize=True)
            damp = lam * np.einsum("tii->ti", a)[:, :, None] * np.eye(6) + 1e-9 * np.eye(6)
            ai_b = np.linalg.solve(a + damp, b) if len(use) else np.zeros((n_t, 6, 0))
            ai_e = np.linalg.solve(a + damp, ep[..., None])[..., 0]
            if len(use):
                schur = cc - np.einsum("tki,tkj->ij", b, ai_b)
                schur += np.diag(lam * np.diag(cc) + 1e-9)
                dg = np.linalg.solve(schur, eg - np.einsum("tki,tk->i", b, ai_e))
            else:
                schur, dg = np.zeros((0, 0)), np.zeros(0)
            dp = ai_e - np.einsum("tki,i->tk", ai_b, dg)
            new_cost = float((np.minimum(d, s) * d)[self.ok].sum())
            if cost is not None and new_cost > cost * 1.0001 and lam < 1e3:
                g, r, t = last
                lam *= 8
                cost = None
                continue
            done = cost is not None and cost - new_cost < 1e-5 * cost and it > 5
            cost, last = new_cost, (g.copy(), r.copy(), t.copy())
            if done:
                break
            lam = max(lam / 4, 1e-7)
            g = g.copy()
            g[use] += dg
            r = _rodrigues(dp[:, :3]) @ r
            t = t + dp[:, 3:]
        out = {"g": g, "r": r, "t": t, "err": e, "hub": hub, "rms": float(np.sqrt((d[self.ok] ** 2).mean())), "median": float(np.median(d[self.ok]))}
        return out


# -- relief parallax, straight from the picture

_SIGMAS = (6.0, 3.0, 1.5)


def head_pose(lm, k):
    """Pose of the canonical head from the steady landmarks: x_c = R x + t."""
    a, b = CANON[_STEADY], np.asarray(lm[_STEADY], float)
    ok, rv, tv = cv2.solvePnP(a, b, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        # a head almost at the lens can leave it without an answer
        ok, rv, tv = cv2.solvePnP(a, b, k, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rv, tv = cv2.solvePnP(a, b, k, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    return cv2.Rodrigues(rv)[0], tv.ravel()


def view_directions(r, t):
    """Unit vectors from the head to the camera, in head axes. Turning the camera on the spot leaves them alone."""
    d = -np.einsum("tji,tj->ti", r, t)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _swing(d):
    """Extent of a set of directions along their main axis, 5th to 95th percentile, degrees."""
    m = d.mean(axis=0)
    m = m / np.linalg.norm(m)
    a = np.cross(m, [0.0, 1.0, 0.0] if abs(m[1]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    xy = np.degrees(np.c_[d @ a, d @ np.cross(m, a)])
    _, v = np.linalg.eigh(np.cov(xy.T))
    p = xy @ v[:, -1]
    return float(np.percentile(p, 95) - np.percentile(p, 5))


class ReliefFit:
    """Direct alignment of the rigid part of the face to one reference frame.

    The picture displacement is a homography, plus a bend, plus two numbers times the
    head relief that neither can explain. All skin texture votes at once, weighted by
    its own strength, so smooth skin does not read as flat for lack of features."""

    def __init__(self, tape, ref):
        self.ref = ref
        lm = _apply_h(tape.h[ref], tape.lm[ref][:468])
        mask = np.zeros(TPL_SIZE[::-1], np.uint8)
        _poly(mask, _OVAL, lm, 255)
        mask = cv2.erode(mask, np.ones((13, 13), np.uint8))
        for idx in (_EYE_A, _EYE_B):
            c = lm[idx].mean(axis=0)
            _poly(mask, np.arange(len(idx)), c + (lm[idx] - c) * [1.35, 2.2], 0)
        mask[int(max(0, lm[_LIPS][:, 1].min() - 8)):] = 0
        y, x = np.nonzero(mask)
        xy = np.c_[x, y][::3].astype(float)
        can = _surface_at(xy, lm)
        ok = np.isfinite(can[:, 0])
        self.xy, self.canon = xy[ok], can[ok]
        self.levels = []
        # turned far away, the landmarks fold over each other and leave no skin between them
        if len(self.xy) < MIN_RELIEF_POINTS:
            return
        u, v = ((self.xy - self.xy.mean(axis=0)) / 100.0).T
        o, z = np.ones(len(u)), np.zeros(len(u))
        smooth = np.c_[o, u, v, u * u, u * v, v * v]
        h = self.canon[:, 2]
        self.h = (h - smooth @ np.linalg.lstsq(smooth, h, rcond=None)[0]) / 5.0
        zeros = np.zeros_like(smooth)
        self.bx, self.by = np.c_[smooth, zeros, self.h, z], np.c_[zeros, smooth, z, self.h]
        i = self.xy.astype(int).T
        for s in _SIGMAS:
            g = cv2.GaussianBlur(tape.tpl[ref].astype(np.float32), (0, 0), s)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=1 / 8)[i[1], i[0]]
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=1 / 8)[i[1], i[0]]
            j = gx[:, None] * self.bx + gy[:, None] * self.by
            hi = np.linalg.inv(j.T @ j + 1e-3 * len(j) * np.eye(j.shape[1]))
            self.levels.append((g[i[1], i[0]], j, hi, gx, gy))

    def match(self, blurred):
        """(two parallax numbers in template pixels per 5 mm of relief, share of the picture explained)"""
        p = np.zeros(self.bx.shape[1])
        for (r0, j, hi, _, _), img in zip(self.levels, blurred):
            for _ in range(8):
                q = (self.xy + np.c_[self.bx @ p, self.by @ p]).astype(np.float32)
                v = cv2.remap(img, q[:, :1], q[:, 1:], cv2.INTER_LINEAR).ravel()
                e = r0 - v
                e = e - np.median(e)
                c = 1.5 * float(np.median(np.abs(e))) + 1.0
                w = np.minimum(1.0, c / np.maximum(np.abs(e), 1e-6))
                d = hi @ (j.T @ (w * e)) / w.mean()
                p += d
                if np.abs(d).max() < 0.01:
                    break
        return p[-2:], 1.0 - float(((w * e) ** 2).sum() / max(float(((w * (r0 - r0.mean())) ** 2).sum()), 1e-9))

    def expect(self, moved):
        """The same two numbers for a given displacement of every point, seen through the same texture."""
        _, j, hi, gx, gy = self.levels[-1]
        return (hi @ (j.T @ (gx * moved[:, 0] + gy * moved[:, 1])))[-2:]


def _smooth_time(x, t, s):
    w = np.exp(-0.5 * ((t[:, None] - t[None]) / s) ** 2)
    return (w @ x) / w.sum(axis=1, keepdims=True)


def relief_parallax(tape, k, poses, refs=4, frames=60):
    """Observed against expected relief parallax over many frame pairs."""
    n = len(tape.t)
    pick = np.unique(np.linspace(0, n - 1, min(frames, n)).astype(int))
    blurred = {i: [cv2.GaussianBlur(tape.tpl[i].astype(np.float32), (0, 0), s) for s in _SIGMAS] for i in pick}
    t = np.array(tape.t)
    blocks, quality, used = [], [], set()

    def one(ref):
        fit = ReliefFit(tape, ref)
        if not fit.levels:
            return np.empty((0, 6))

        def place(i, pose):
            c = fit.canon @ pose[0].T + pose[1]
            return _apply_h(tape.h[i], c[:, :2] / c[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2])

        base = place(ref, poses[ref])
        rows = []
        for i in pick:
            if i == ref:
                continue
            seen, share = fit.match(blurred[i])
            rows.append((t[i], *seen, *fit.expect(place(i, poses[i]) - base), share))
        return np.array(rows)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, min(4, cv2.getNumThreads()))) as ex:
        against = [int(pick[int(q * (len(pick) - 1))]) for q in np.linspace(0.12, 0.88, refs)]
        for ref, rows in zip(against, ex.map(one, against)):
            if not len(rows):
                continue
            quality.append(float(np.median(rows[:, 5])))
            rows = rows[rows[:, 5] > 0.3]
            if len(rows) < 10:
                continue
            used |= {t[ref], *rows[:, 0]}
            blocks.append(np.c_[rows[:, 0], _smooth_time(rows[:, 1:5], rows[:, 0], 0.2)])
    if not blocks:
        return None
    gains = [float((b[:, 1:3] * b[:, 3:5]).sum() / max((b[:, 3:5] ** 2).sum(), 1e-9)) for b in blocks]
    rows = np.concatenate(blocks)
    so, se, sx = (rows[:, 1:3] ** 2).sum(), (rows[:, 3:5] ** 2).sum(), (rows[:, 1:3] * rows[:, 3:5]).sum()
    # neighbouring frames share their expression, so whole seconds are resampled
    sec = np.floor(rows[:, 0]).astype(int)
    ids = np.unique(sec)
    a = np.array([[(rows[sec == s, 1:3] * rows[sec == s, 3:5]).sum(), (rows[sec == s, 3:5] ** 2).sum()] for s in ids])
    rng = np.random.default_rng(0)
    boot = a[rng.integers(0, len(ids), (400, len(ids)))].sum(axis=1)
    boot = boot[:, 0] / np.maximum(boot[:, 1], 1e-9)
    return {"gain": float(sx / max(se, 1e-9)), "correlation": float(sx / math.sqrt(max(so * se, 1e-12))), "low": float(np.percentile(boot, 5)), "high": float(np.percentile(boot, 95)),
            "gains": gains, "expected_px": float(np.sqrt(se / len(rows))), "seen_px": float(np.sqrt(so / len(rows))), "picture_explained": float(np.median(quality)), "pairs": len(rows), "used": np.isin(t, list(used))}


def solve_sheet(tape, k):
    """The best flat and smoothly bent sheets for the tracked points, whose poses need no head model."""
    size = np.array([_face_size(l) for l in tape.lm])
    tr = track_face(tape, int(np.argmin(np.abs(size - np.median(size)))))
    if tr is None:
        return None
    m = Relief(tr, k)
    if len(m.frames) < MIN_FRAMES:
        return None
    flat = m.solve([1, 1, 0, 0, 0, 0])
    bent = m.solve([1, 1, 1, 1, 1, 0], start=flat)
    centre = (m.ray * m.depth(bent["g"])[:, None]).mean(axis=0)
    # express the pose about the sheet's own centre
    t = np.einsum("tij,j->ti", bent["r"], centre) + bent["t"]
    return {"model": m, "flat": flat, "bent": bent, "r": bent["r"], "t": t}


# -- agreement with the IMU

def _detrend(x, t):
    a = np.c_[np.ones(len(t)), t - t.mean()]
    return x - a @ np.linalg.lstsq(a, x, rcond=None)[0]


def follow_gain(r, tr, t, gyro):
    """How much of the phone's travel round the face shows up as a new view of it.

    `told`: direction from the face to the phone in room axes, from the gyro and the
    face's place in the picture alone. `seen`: the same direction in the face's own axes,
    from its apparent pose. A head standing in the room gives 1; a picture with its own
    pose, or a head that turns along with the phone, about 0."""
    cam = gyro.at(t)
    seen = view_directions(r, tr)
    told = -np.einsum("tij,tj->ti", cam, tr)
    told /= np.linalg.norm(told, axis=1, keepdims=True)
    # bring the room axes onto the face axes at best, then compare swings about the mean
    u, _, vt = np.linalg.svd(seen.T @ told)
    told = told @ (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt).T
    m = told.mean(axis=0)
    m /= np.linalg.norm(m)
    p = np.eye(3) - np.outer(m, m)
    a, b = np.degrees(_detrend(seen, t) @ p), np.degrees(_detrend(told, t) @ p)
    power = float((b ** 2).sum())
    return {"gain": float((a * b).sum() / max(power, 1e-9)), "correlation": float((a * b).sum() / math.sqrt(max(power * float((a ** 2).sum()), 1e-12))),
            "phone_travel_deg": _swing(told), "view_change_deg": _swing(seen)}


def follows(fl):
    """Whether the view of the face changed because the phone went round it, which a played-back video does not do."""
    return fl["gain"] >= FOLLOW_SOLID and fl["phone_travel_deg"] >= MIN_FOLLOW_TRAVEL_DEG and fl["correlation"] >= MIN_FOLLOW_CORRELATION


def _sway_filters(fs, seconds=(3.0, 1.8)):
    """Two short filters that give the same thing, slow drift taken out: one from positions, one from accelerations.
    The first is the second difference of the other, so no edge of a band or of a stretch can part them."""
    n, of_pos, of_acc = int(max(seconds) * fs / 2), 0, 0
    for w in seconds:
        x = np.arange(-n, n + 1) / (w * fs / 2)
        a = np.convolve(np.where(abs(x) < 1, np.cos(np.pi / 2 * x), 0) ** 8, [1, -2, 1])
        b = np.convolve(a, [1, -2, 1]) * fs ** 2
        peak = np.abs(np.fft.rfft(b, 4096)).max()
        of_pos, of_acc = of_pos + b / peak, of_acc + np.r_[0, a, 0] / peak
    peak = np.abs(np.fft.rfft(of_pos, 4096)).max()
    return of_pos / peak, of_acc / peak


def metric_scale(pos_c, t, gyro):
    """Millimetres per assumed millimetre, from the accelerometer.

    pos_c: face position in camera axes at an assumed scale, not smoothed in time. In room axes the phone's
    acceleration must appear, negated, in the second derivative of that position; and
    CoreMotion reports minus the acceleration, so the two signs cancel. Both
    are compared as filtered positions, where the accelerometer's drift is gone.
    Only the longest part in which face and phone were both followed without a break is used.
    `range`: the smallest and largest answer from shorter stretches of it. `sideways`: the answer from the movement across
    the line of sight alone, its strongest two seconds left out; None if that leaves nothing."""
    fs = 50.0
    run = gyro.run_of(t)
    parts = np.split(np.arange(len(t)), np.union1d(films.breaks(t), np.flatnonzero(np.diff(run)) + 1).astype(int))
    part = max((p for p in parts if run[p[0]] >= 0), key=lambda p: t[p[-1]] - t[p[0]], default=None)
    if part is None or t[part[-1]] - t[part[0]] < 4.0:
        return None
    felt = gyro.run_of(gyro.t) == run[part[0]]
    t, pos_c, ta, ga = t[part], pos_c[part], gyro.t[felt], gyro.acc[felt]
    tu = np.arange(max(t[0], ta[0]), min(t[-1], ta[-1]), 1 / fs)
    if len(tu) < 4 * fs:
        return None
    world = np.einsum("tij,tj->ti", gyro.at(t), pos_c)
    of_pos, of_acc = _sway_filters(fs)
    through = lambda ts, x, k: np.stack([np.convolve(np.interp(tu + ts, *x(i)), k, "valid") for i in range(3)], 1)
    s = through(0.0, lambda i: (t, world[:, i]), of_pos)
    best = None
    for shift in np.arange(-0.06, 0.061, 0.02):
        p = through(shift, lambda i: (ta, ga[:, i]), of_acc)
        c = float((s * p).sum() / math.sqrt(max(float((s ** 2).sum() * (p ** 2).sum()), 1e-12)))
        if best is None or c > best[0]:
            best = c, p
    p = best[1]

    def answer(p, s):
        """What the movement says; seen = p / scale, with noise mostly in the accelerometer."""
        ps, ss, pp = (float((a * b).sum()) for a, b in ((p, s), (s, s), (p, p)))
        return {"correlation": ps / math.sqrt(max(ss * pp, 1e-12)), "scale": ps / max(ss, 1e-12), "phone_sway_mm": math.sqrt(pp / max(len(p), 1))}

    whole, n = answer(p, s), len(s)
    cut = int(min(fs, 0.4 * n))
    shorter = [answer(p[a:b], s[a:b])["scale"] for a, b in ((0, n - cut), (cut, n), (cut // 2, n - cut // 2), (0, n - cut // 2), (cut // 2, n))] + [whole["scale"]]
    # people bring the phone closer and lean towards it at once, and in one go
    sight = world.mean(axis=0) / np.linalg.norm(world.mean(axis=0))
    p, s = (a - np.outer(a @ sight, sight) for a in (p, s))
    power, k = np.r_[0, np.cumsum((p ** 2).sum(axis=1))], int(2 * fs)
    at = int(np.argmax(power[k:] - power[:-k])) if n > k else 0
    rest = np.r_[0:at, min(at + k, n):n]
    return {**whole, "range": [min(shorter), max(shorter)], "sideways": answer(p[rest], s[rest]) if len(rest) else None}


def track_background(tape):
    """Frame-to-frame matches outside the head and shoulders, in full-frame pixels."""
    out = []
    s = tape.small_scale
    prev = None
    for i, g in enumerate(tape.small):
        lm = tape.lm[i] * s
        c, w = lm[:468].mean(axis=0), _face_size(lm)
        mask = np.full(g.shape, 255, np.uint8)
        cv2.ellipse(mask, (int(c[0]), int(c[1] - 0.1 * w)), (int(0.95 * w), int(1.25 * w)), 0, 0, 360, 0, -1)
        cv2.rectangle(mask, (int(c[0] - 1.7 * w), int(c[1] + 0.6 * w)), (int(c[0] + 1.7 * w), g.shape[0]), 0, -1)
        if prev is not None and tape.t[i] - tape.t[i - 1] < 0.25:
            p = cv2.goodFeaturesToTrack(prev[0], 160, 0.01, 8, mask=prev[1])
            if p is not None and len(p) >= 12:
                q, a, _ = cv2.calcOpticalFlowPyrLK(prev[0], g, p, None, winSize=(17, 17), maxLevel=3)
                b, c2, _ = cv2.calcOpticalFlowPyrLK(g, prev[0], q, None, winSize=(17, 17), maxLevel=3)
                ok = (a.ravel() == 1) & (c2.ravel() == 1) & (np.linalg.norm(b - p, axis=2).ravel() < 0.5)
                if ok.sum() >= 12:
                    out.append((i - 1, i, p[ok].reshape(-1, 2) / s, q[ok].reshape(-1, 2) / s))
        prev = (g, mask)
    return out


def background_motion(tape, k, gyro):
    """Camera rotation seen in the background against the gyro, and how far behind the face the background lies."""
    t = np.array(tape.t)
    run = gyro.run_of(t)
    pairs = [p for p in track_background(tape) if run[p[0]] == run[p[1]] >= 0]
    if len(pairs) < MIN_FRAMES:
        return {"status": "cannot_tell", "reason": "too little texture around the head to follow"}
    cam = gyro.at(t)
    ki = np.linalg.inv(k)
    seen, told, face, back = [], [], [], []
    for a, b, p, q in pairs:
        x, y = np.c_[p, np.ones(len(p))] @ ki.T, np.c_[q, np.ones(len(q))] @ ki.T
        d = y[:, :2] - x[:, :2]
        n = len(x)
        # small rotation w of the points in camera axes, plus a shift for distant translation
        u, v = x[:, 0], x[:, 1]
        z, o = np.zeros(n), np.ones(n)
        rows = np.r_[np.c_[-u * v, 1 + u * u, -v], np.c_[-(1 + v * v), u * v, u]]
        rhs = np.r_[d[:, 0], d[:, 1]]
        w = np.ones(2 * n)
        for _ in range(5):
            sol = np.linalg.lstsq(rows * w[:, None], rhs * w, rcond=None)[0]
            e = np.hypot(*(rhs - rows @ sol).reshape(2, -1))
            w = np.tile(1 / np.sqrt(1 + (e / (1.5 * np.median(e) + 1e-6)) ** 2), 2)
        dt = t[b] - t[a]
        true = cv2.Rodrigues(cam[b].T @ cam[a])[0].ravel()
        seen.append(sol / dt)
        told.append(true / dt)
        # what is left once the gyro's rotation is removed comes from translation
        rot = cam[b].T @ cam[a]

        def left(p0, p1):
            c = np.c_[p0, np.ones(len(p0))] @ ki.T @ rot.T
            return (p1 - (c[:, :2] / c[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2])) / dt

        back.append(np.median(left(p, q), axis=0))
        face.append(np.median(left(tape.lm[a][_STEADY], tape.lm[b][_STEADY]), axis=0))
    seen, told = np.degrees(seen), np.degrees(told)
    seen, told = seen - seen.mean(0), told - told.mean(0)
    power = float((told ** 2).sum())
    out = {
        "rotation_correlation": float((seen * told).sum() / math.sqrt(max(power * float((seen ** 2).sum()), 1e-12))),
        "rotation_gain": float((seen * told).sum() / max(power, 1e-12)),
        "phone_rate_deg_s": float(np.sqrt((told ** 2).sum(axis=1).mean())),
    }
    face, back = np.array(face), np.array(back)
    fp = float((face ** 2).sum())
    out["face_shift_px_s"] = math.sqrt(fp / len(face))
    # 1 when the background is far away, 0 when it moves with the face as one sheet
    out["separation"] = 1.0 - float((face * back).sum()) / max(fp, 1e-9)
    out["status"] = "measured"
    return out


ASK_MOTION = "hold the head still and move the phone about 15 cm to each side, keeping the face in view"


def motion_evidence(tape, k, k_source, gyro):
    ev = {"status": "cannot_tell", "number": None, "number_means": "relief parallax of the face relative to a real head: about 1 a head, 0 a sheet, flat or bent",
          "frames": len(tape.t), "face_px": tape.face_px, "intrinsics": k_source}
    if len(tape.t) < MIN_FRAMES:
        ev["reason"] = "a face was found in too few frames"
        return ev, None
    if ev["face_px"] < MIN_FACE_PX:
        ev["reason"] = f"the face is {ev['face_px']:.0f} px wide; {MIN_FACE_PX:.0f} are needed"
        return ev, None
    t = np.array(tape.t)
    poses = [head_pose(l, k) for l in tape.lm]
    r, tr = np.array([p[0] for p in poses]), np.array([p[1] for p in poses])
    raw = tr
    r, tr = _steady_poses(r, tr, t)
    state = {"r": r, "tr": tr, "t": t}
    view = _swing(view_directions(r, tr))
    ev["view_change_deg"] = view
    ev["face_distance_mm"] = float(np.median(tr[:, 2]))
    rel = relief_parallax(tape, k, list(zip(r, tr)))
    sheet = solve_sheet(tape, k)
    if sheet:
        m = sheet["model"]
        ts = t[m.frames]
        mm = sheet["bent"]["median"] / m.px_mm
        ev["sheet"] = {"points": int(m.xy.shape[1]), "residual_mm": mm, "flat_rms_px": sheet["flat"]["rms"], "bent_rms_px": sheet["bent"]["rms"], "view_change_deg": _swing(view_directions(sheet["r"], sheet["t"]))}
    run = gyro.run_of(t) if gyro is not None and len(gyro.t) > 50 else np.full(len(t), -1)
    # the phone's path is known only within one unbroken run of its readings; the one with most of the face counts
    own = run == np.argmax(np.bincount(run[run >= 0], minlength=1))
    if own.sum() >= MIN_FRAMES:
        ev["follow"] = follow_gain(r[own], tr[own], t[own], gyro)
        if sheet and own[m.frames].sum() >= MIN_FRAMES:
            on = own[m.frames]
            ev["sheet"]["follow"] = follow_gain(sheet["r"][on], sheet["t"][on], ts[on], gyro)["gain"]
        # smoothing would take from the face's movement what the accelerometer still tells of the phone's
        scale = metric_scale(raw, t, gyro)
        if scale:
            ev["accelerometer"] = {**_in_mm(scale), "eye_spacing_range_mm": [v * IPD_MM for v in scale["range"]], "sideways": _in_mm(scale["sideways"])}
        ev["background"] = background_motion(tape, k, gyro)
    if rel is None:
        ev["reason"] = "the face could not be aligned from frame to frame"
        return ev, state
    ev.update({"number": rel["gain"], "interval": [rel["low"], rel["high"]], "correlation": rel["correlation"], "per_reference": rel["gains"],
               "expected_parallax_px": rel["expected_px"], "seen_parallax_px": rel["seen_px"], "picture_explained": rel["picture_explained"]})
    # a turn seen only in pictures that could not be aligned was not measured
    ev["view_change_aligned_deg"] = _swing(view_directions(r[rel["used"]], tr[rel["used"]]))
    ev["status"], ev["reason"] = judge_motion(ev)
    return ev, state


def judge_motion(ev):
    """(status, reason) from the measured numbers alone, so stored results can be judged again."""
    gain, (low, high), view = ev["number"], ev["interval"], ev["view_change_deg"]
    aligned = ev.get("view_change_aligned_deg", view)
    sheet, fl = ev.get("sheet"), ev.get("follow")
    px_mm = ev["face_px"] / FACE_MM
    moved = aligned >= MIN_VIEW_CHANGE_DEG
    sheet_moved = bool(sheet) and sheet["residual_mm"] <= max(MAX_SHEET_RESIDUAL_MM, MAX_SHEET_RESIDUAL_PX / px_mm) and sheet["view_change_deg"] >= MIN_SHEET_VIEW_DEG
    pct = f"{100 * max(gain, 0):.0f}% of a head's relief"
    if ev["picture_explained"] < MIN_PICTURE_EXPLAINED:
        return "cannot_tell", "the face could not be aligned well enough from frame to frame: blur, glare or something in front of it"
    # lack of relief alone is not enough: a sheet has to explain the points, over a turn the model is good for
    if sheet_moved and view <= MAX_VIEW_CHANGE_DEG and high < GAIN_FLAT:
        return "fail", f"the face shows {pct} as the view changes, and a sheet explains its movement"
    if not moved:
        return "cannot_tell", f"the face was seen from directions only {aligned:.0f} deg apart, too little to tell relief; {ASK_MOTION}"
    if low < GAIN_SOLID or ev["correlation"] < MIN_RELIEF_CORRELATION:
        return "cannot_tell", f"the face shows {pct} (range {low:.2f} to {high:.2f}), not clear enough; {ASK_MOTION}"
    if fl and not follows(fl):
        why = "the phone hardly went round it" if fl["phone_travel_deg"] < MIN_FOLLOW_TRAVEL_DEG else "the head turned by itself"
        return "pass", f"the face shows {pct} as the view changes, but {why}, so a played-back video of one is not excluded here"
    return "pass", f"the face shows {pct} as the view changes" + ("" if fl else "; without an IMU a played-back video of a turning head is not excluded")


def _steady_poses(r, tr, t, s=0.12):
    """Light smoothing in time; landmark jitter would otherwise pass for a change of view."""
    base = r[len(r) // 2]
    v = _rotvec(np.einsum("tij,kj->tik", r, base))
    return np.einsum("tij,jk->tik", _rodrigues(_smooth_time(v, t, s)), base), _smooth_time(tr, t, s)


# ---------------------------------------------------------------- 2. light response

def screen_light(schedule, t, lag_s, key, fade_s=0.08, exposure_s=0.02):
    """Linear RGB shown by one half of the screen at the given video times."""
    at = np.array([s["t_ms"] for s in schedule], float) / 1000.0 + lag_s
    rgb = (np.array([s.get(key) or s["rgb"] for s in schedule], float) / 255.0) ** GAMMA
    out = np.zeros((len(t), 3))
    for d in (-exposure_s / 2, 0.0, exposure_s / 2):
        i = np.clip(np.searchsorted(at, t + d, side="right") - 1, 0, len(at) - 1)
        a = np.clip((t + d - at[i]) / fade_s, 0, 1)[:, None]
        out += (a * rgb[i] + (1 - a) * rgb[np.maximum(i - 1, 0)]) / 3
    return out


def _chroma(rgb, t, ok=None):
    """Two differences of relative change between channels. Movement and exposure change all
    channels alike and drop out; the answer to the light stays linear however strong it is."""
    l = rgb / np.maximum(_lowpass(rgb, t, ok), 1e-4)
    return np.stack([l[..., 0] - l[..., 1], l[..., 2] - l[..., 1]], -1)


def _lowpass(x, t, ok=None, s=0.7):
    """`ok`: (times, points), which readings to count."""
    w = np.exp(-0.5 * ((t[:, None] - t[None]) / s) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    if ok is None:
        return (w @ x.reshape(len(t), -1)).reshape(x.shape)
    return (w @ np.where(ok[..., None], x, 0).reshape(len(t), -1)).reshape(x.shape) / np.maximum(w @ ok.astype(float), 1e-9)[..., None]


def _highpass(x, t, ok=None):
    """NaN where a reading does not count."""
    out = x - _lowpass(x, t, ok)
    return out if ok is None else np.where(ok[..., None], out, np.nan)


def _measured(rgb, dark):
    """Which readings are of something in the picture that is neither too dark nor burnt out."""
    return (rgb.min(axis=2) > dark) & (rgb.max(axis=2) < 0.93)


def _seconds(t):
    """Time between neighbouring readings; an interruption is not time in view."""
    b = films.breaks(t)
    return float(t[-1] - t[0] - (t[b] - t[b - 1]).sum()) if len(t) else 0.0


def _filmed(schedule, t, lags):
    """The colours that can have been on the screen while the readings were made, under any of the delays."""
    at = np.array([q["t_ms"] for q in schedule]) / 1000.0
    # two more before the first: the one that was still shown, and the one it faded from
    first = max(0, int(np.searchsorted(at, t[0] - max(lags), side="right")) - 2)
    return schedule[first:int(np.searchsorted(at, t[-1] - min(lags), side="right"))]


def _apart(a, b):
    """How much either half's drive moves without the other's, as a share of its own: 0 where one tells the other."""
    out = []
    for x, y in ((a, b), (b, a)):
        rest = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        out.append(float((rest ** 2).sum() / max((y ** 2).sum(), 1e-12)))
    return min(out)


def _colour_changes(schedule):
    """Seconds at which either half of the screen changes its colour."""
    shown = [(tuple(q["rgb"]), tuple(q.get("rgb2") or q["rgb"])) for q in schedule]
    return np.array([q["t_ms"] / 1000.0 for q, a, b in zip(schedule[1:], shown, shown[1:]) if a != b])


def _drive(schedule, t, lag, near):
    """High-passed colour drive of the two halves: (n, 2) each."""
    out = []
    for key in ("rgb", "rgb2"):
        s = screen_light(schedule, t, lag, key) * near[:, None]
        out.append(_highpass(np.stack([s[:, 0] - s[:, 1], s[:, 2] - s[:, 1]], -1), t))
    return out


def _r2(x, y):
    c = np.linalg.lstsq(x, y, rcond=None)[0]
    return 1.0 - float(((y - x @ c) ** 2).sum() / max(float((y ** 2).sum()), 1e-12)), c


# skin the camera sees squarely and that neither blinks, talks nor grows hair
_LIGHT_USE = ((_LIGHT_N[:, 2] < -0.25) & (_LIGHT_XYZ[:, 1] > -62) & ~((np.abs(_LIGHT_XYZ[:, 1] - 1) < 10) & (np.abs(np.abs(_LIGHT_XYZ[:, 0]) - 32) < 19))
              & ~((np.abs(_LIGHT_XYZ[:, 0]) < 30) & (np.abs(_LIGHT_XYZ[:, 1] - 72) < 14)))


def _slid(schedule, t):
    """The schedule out of step by thirty amounts, wrapped round the view."""
    span = t[-1] - t[0]
    for s in np.linspace(1.5, max(span - 1.5, 1.6), 30):
        moved = [dict(q, t_ms=(q["t_ms"] / 1000 - t[0] + s) % span * 1000 + t[0] * 1000) for q in schedule if t[0] * 1000 - 500 <= q["t_ms"] <= t[-1] * 1000]
        yield sorted(moved, key=lambda q: q["t_ms"])


def _answer(t, skin, seen, near, schedule, lags):
    """How the face's colour follows the screen's: (its course at every point, over the whole face, share explained, coefficients,
    which delay, share that 95 of 100 schedules slid out of step stay below)."""
    y = _highpass(_chroma(skin, t, seen), t, seen)
    mean = np.nanmedian(y, axis=1)
    fits = [_r2(np.concatenate(_drive(schedule, t, l, near), axis=1), mean) for l in lags]
    k = int(np.argmax([f[0] for f in fits]))
    null = [max(0.0, *(_r2(np.concatenate(_drive(moved, t, l, near), axis=1), mean)[0] for l in lags)) for moved in _slid(schedule, t)]
    return y, mean, *fits[k], k, float(np.percentile(null, 95))


def screen_shading(xyz, n, pose, centre_mm, situation="direct"):
    """Irradiance of each half of the screen on points of the canonical head, up to one constant."""
    x = xyz @ pose[0].T + pose[1]
    m = n @ pose[0].T
    out = []
    for half in (1, -1):
        e = np.zeros(len(x))
        for a in (-0.25, 0.25):
            for b in (0.125, 0.375):
                p = FRONT @ (np.asarray(centre_mm) + [a * SCREEN_MM[0], half * b * SCREEN_MM[1], 0])
                d = p - x
                r = np.linalg.norm(d, axis=1)
                e += np.clip((d * m).sum(1) / r, 0, None) * np.clip(-d[:, 2] / r, 0, None) / r ** 2
        out.append(e)
    return out


def _partial(y, x, base, w):
    """Slope and correlation of y on x once `base` is taken out of both."""
    sw = np.sqrt(w)[:, None]
    q, _ = np.linalg.qr(base * sw)
    a, b = y * sw[:, 0], x * sw[:, 0]
    a, b = a - q @ (q.T @ a), b - q @ (q.T @ b)
    return float((a * b).sum() / max((b * b).sum(), 1e-12)), float((a * b).sum() / math.sqrt(max((a * a).sum() * (b * b).sum(), 1e-24)))


def _spread(xyz, s):
    """Averaging over neighbours on the face, s in millimetres."""
    k = np.exp(-0.5 * ((xyz[:, None] - xyz[None]) ** 2).sum(-1) / s ** 2)
    return k / k.sum(axis=1, keepdims=True)


def _smooth_map(xyz):
    x, y = xyz[:, 0] / 60, xyz[:, 1] / 60
    return np.c_[np.ones(len(x)), x, y, x * x, x * y, y * y]


def light_evidence(tape, state, schedule, capture, situation):
    ev = {"status": "cannot_tell", "number": None, "number_means": "slope of the difference between light from the upper and lower half of the screen on a head's shape: 1 a head, 0 a sheet"}
    if not schedule:
        ev["reason"] = "no schedule of screen colours was given"
        return ev
    t = np.array(tape.skin_t)
    short = lambda t: len(t) < MIN_LIGHT_READINGS or _seconds(t) < MIN_LIGHT_S
    if state is None or short(t):
        ev["reason"] = "the face was seen for too short a time"
        return ev
    if (capture or {}).get("wb_locked") is False:
        ev["white_balance"] = "not locked, so colours drift"
    skin = np.stack(tape.skin)
    seen = _measured(skin, 0.002)
    ok = _LIGHT_USE & (seen.mean(axis=0) > 0.9)
    if ok.sum() < 150:
        ev["reason"] = "too much of the face is over- or underexposed"
        return ev
    # the median over the face needs most of it
    shown = seen[:, ok].mean(axis=1) > 0.5
    t, skin, seen, around = t[shown], skin[shown][:, ok], seen[shown][:, ok], np.stack(tape.around)[shown]
    if short(t):
        ev["reason"] = "the face was seen for too short a time in a light that can be measured"
        return ev
    lags = np.arange(-0.05, 0.301, 0.0167)
    schedule = _filmed(schedule, t, lags)
    changes = _colour_changes(schedule)
    if ((changes > t[0]) & (changes < t[-1])).sum() < 2:
        ev["reason"] = "the screen changed its colours too seldom while the face was in view"
        return ev
    dist = np.interp(t, state["t"], np.linalg.norm(state["tr"], axis=1))
    near = (np.median(dist) / dist) ** 2
    y, mean, r2, coef, k, p95 = whole = _answer(t, skin, seen, near, schedule, lags)
    block = np.floor(t).astype(int) % 2 == 0
    everything = np.ones(len(t), bool)
    # told apart in the whole view and in both halves of it, for each of these is judged by itself
    halves = min(_apart(a[q], b[q]) for a, b in (_drive(schedule, t, lag, near) for lag in lags) for q in (everything, block, ~block)) >= MIN_HALVES_APART
    ev.update({"explained": r2, "explained_by_shifted_schedules_p95": p95, "lag_ms": round(1000 * float(lags[k])), "tint_swing": float(np.sqrt((mean ** 2).mean()))})
    ev["lit_by_screen"] = bool(r2 > MIN_LIGHT_R2 and r2 > 1.5 * p95 and max(np.diag(coef[:2] + coef[2:])) > 0)

    def screen_is_there(p, own):
        """Whether the answer that the whole view gives to the screen, delay and colours alike, is in this part too, whatever other light is beside it."""
        def like(plan):
            want = np.concatenate(_drive(plan, t[p], lags[k], near[p]), axis=1) @ coef
            return float((want * own).sum() / math.sqrt(max((want ** 2).sum() * (own ** 2).sum(), 1e-18)))
        return like(schedule) > np.percentile([like(moved) for moved in _slid(schedule, t[p])], 95)

    def look(pieces):
        """Every one of these parts of the view by itself, if the screen changed in it."""
        out = []
        for p in pieces:
            if ((changes > t[p[0]]) & (changes < t[p[-1]])).sum() < 2:
                continue
            _, own, share, _, _, by_luck = whole if len(p) == len(t) else _answer(t[p], skin[p], seen[p], near[p], schedule, lags)
            steps, elsewhere, unlike = _steps(own, t[p], changes, lags, lambda lag: sum(_drive(schedule, t[p], lag, near[p])))
            swing = float(np.sqrt((own ** 2).mean()))
            against = swing > MIN_TINT_SWING and share < 0.5 * MIN_LIGHT_R2 + by_luck and elsewhere + unlike >= max(MIN_ODD_STEPS, ODD_STEP_SHARE * steps)
            if against and ev["lit_by_screen"]:
                # room light that comes on drowns the screen's; only a part as colourful as the rest and without a trace of the screen counts
                against = swing >= MIN_PART_SWING * ev["tint_swing"] and not screen_is_there(p, own)
            out.append({"from_s": float(t[p[0]]), "to_s": float(t[p[-1]]), "explained": share, "explained_by_shifted_schedules_p95": by_luck, "tint_swing": swing,
                        "seen": steps, "at_other_times": elsewhere, "to_other_colours": unlike, "against": bool(against)})
        return out

    # a cut also makes steps, so only long unbroken parts are looked at. A lamp, a television or the sun behind leaves makes them as well,
    # with or without the walls: they are told, they can keep the light from speaking for a face, and never speak against one
    whole_parts = _settled(t)
    ev["settled_parts"] = look(whole_parts)
    worst = lambda parts: max((q for q in parts if q["against"]), key=lambda q: q["at_other_times"] + q["to_other_colours"], default=None)
    odd = worst(ev["settled_parts"]) or (worst(look(_windows(t, whole_parts))) if ev["lit_by_screen"] else None)
    if odd:
        ev["steps"] = odd
    if not ev["lit_by_screen"]:
        ev["reason"] = "the face's colour does not follow the known screen colours: too little screen light, or not this screen's"
        return ev
    if odd:
        ev["contradicted_in_passing"] = True
    # each half's own share, or that of both together, point by point, along the colour direction the whole face shows
    d = np.concatenate(_drive(schedule, t, lags[k], near), axis=1)
    parts, strength = [d[:, :2] @ coef[:2], d[:, 2:] @ coef[2:]], [float(np.trace(coef[:2])), float(np.trace(coef[2:]))]
    if not halves:
        parts, strength = [sum(parts)], [sum(strength)]

    def sums(sel, values, valid):
        x, m = np.stack([p[sel] for p in parts], -1), valid[sel].astype(float)
        return np.einsum("np,ncq,ncr->pqr", m, x, x, optimize=True), np.einsum("np,ncq,npc->pq", m, x, np.nan_to_num(values[sel]), optimize=True)

    def solved(a, b):
        return np.linalg.solve(a + 1e-12 * np.eye(len(parts)), b[..., None])[..., 0].T

    def maps(sel, values, valid):
        return solved(*sums(sel, values, valid))

    g, g0, g1 = (maps(s, y, seen) for s in (everything, block, ~block))
    xyz, nrm = _LIGHT_XYZ[ok], _LIGHT_N[ok]
    screen = (capture or {}).get("screen") or {}
    centre = list(screen.get("centre_from_front_camera_mm") or SCREEN_CENTRE_MM[:2]) + [0.0]
    # a head that turns meets the screen from all these sides; how near it was is taken out of the answer already
    far = np.linalg.norm(state["tr"], axis=1)
    held = [i for i in np.unique(np.linspace(0, len(far) - 1, 25).astype(int))]
    eu, el = np.mean([np.array(screen_shading(xyz, nrm, (state["r"][i], state["tr"][i]), centre)) * (far[i] / np.median(far)) ** 2 for i in held], axis=0)
    base = _smooth_map(xyz)
    bright = np.log(np.maximum(np.nanmedian(np.where(seen[..., None], skin, np.nan), axis=0).mean(axis=1), 1e-3))
    base_b = np.c_[base, bright, bright ** 2]
    w = np.ones(len(xyz))
    total = np.maximum(g.mean(axis=0), 0.02)
    halves_of_clip = g0.mean(0), g1.mean(0)
    both = min(block.sum(), (~block).sum()) >= MIN_FRAMES and min(np.std(q) for q in halves_of_clip) > 1e-9
    ev["map_repeatability"] = float(np.corrcoef(*halves_of_clip)[0, 1]) if both else math.nan
    # the same with whole seconds drawn again: glasses, hair and a turning head each spoil some of them
    by_second = [np.stack(q) for q in zip(*(sums(np.floor(t) == q, y, seen) for q in np.unique(np.floor(t))))]
    rng, n = np.random.default_rng(0), len(by_second[0])
    draws = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(200)]
    redrawn = [solved(*(np.tensordot(q, v, 1) for v in by_second)) for q in draws]

    def spread_of(slope_of):
        return [float(v) for v in np.percentile([slope_of(m) for m in redrawn], [5, 95])]
    # shading of the summed light, with whatever follows printed brightness taken out
    by_half = 1.0, 1.0
    if not halves:
        # one colour for both, or one half that changes less than the other
        common = (d[:, :2] + d[:, 2:]) / 2
        by_half = [max(0.0, float((v * common).sum() / max((common ** 2).sum(), 1e-12))) for v in (d[:, :2], d[:, 2:])]
    shade = np.log(np.maximum(by_half[0] * eu + by_half[1] * el, 1e-9))
    spread = _spread(xyz, SHADING_SPREAD_MM)

    def against_shade(m):
        return _partial(spread @ np.log(np.maximum(m.mean(axis=0), 0.02)), spread @ shade, base_b, w)

    s, c = against_shade(g)
    ev["shading"] = {"slope": s, "range": spread_of(lambda m: against_shade(m)[0]), "correlation": c}
    if halves and min(strength) > 0:
        def diff(m):
            a, b = strength[0] * m[0], strength[1] * m[1]
            return (a - b) / np.maximum(np.abs(a + b), 0.05 * (strength[0] + strength[1]))

        lit = eu + el > 1e-9  # a point the screen cannot reach has no share of either half
        want = np.where(lit, eu - el, 0) / np.where(lit, eu + el, 1)
        dm = diff(g)
        lim = np.median(np.abs(dm - np.median(dm))) * 6
        good = (np.abs(dm - np.median(dm)) < lim + 1e-6) & lit
        near_by = _spread(xyz[good], SHADING_SPREAD_MM)

        def against_head(m):
            return _partial(near_by @ np.clip(diff(m)[good] - np.median(dm), -lim, lim), near_by @ want[good], base[good], w[good])

        slope, corr = against_head(g)
        parts_s = [against_head(m)[0] for m in (g0, g1)]
        # the same map against the head turned upside down, for scale
        ev.update({"number": slope, "halves": {"slope": slope, "range": spread_of(lambda m: against_head(m)[0]), "correlation": corr, "slope_in_each_half_of_the_clip": parts_s,
                   "vertical_gradient": float(np.polyfit(xyz[:, 1] / 60, dm, 1)[0]), "expected_contrast": float(np.std(want[lit])) if lit.any() else 0.0}})
    # beside and above the head, clear of hair and shoulders
    valid = _measured(around, 0.004)
    ax, ay = _AROUND.T
    region = (valid.mean(axis=0) > 0.9) & (ay < 0.4) & ((np.abs(ax) > 0.85) | (ay < -1.05))
    if region.sum() >= 5:
        around, valid = around[:, region], valid[:, region]
        ga = maps(everything, _highpass(_chroma(around, t, valid), t, valid), valid)
        ev["background_response"] = float(np.median(ga.mean(axis=0)) / max(float(np.median(total)), 1e-3))
    # share of the face's light that comes from the screen, at the brightness each half had while the face was measured
    white = [float(screen_light(schedule, t, lags[k], key).mean()) for key in ("rgb", "rgb2")]
    white = white if halves else [sum(white) / 2]
    ev["screen_share_of_light"] = float(np.median(total)) * sum(a * b for a, b in zip(strength, white)) / 2
    ev["response"] = {"lag_s": float(lags[k]), "strength": float(np.median(total)) * sum(strength) / 2}
    ev["status"], ev["reason"] = judge_light(ev)
    if not halves:
        ev["number"], ev["number_means"] = ev["shading"]["slope"], "slope of the screen's light on a head's shading: about 1 a head, 0 a sheet"
    return ev


def judge_steps(ev):
    """(status, reason) where a part of a view that follows the screen shows no trace of it, or None. It keeps the light from supporting, no more."""
    q = ev.get("steps")
    if not q or not ev.get("contradicted_in_passing"):
        return None
    return "cannot_tell", f"from {q['from_s']:.1f} to {q['to_s']:.1f} s the light on the face changes colour in steps that are not the screen's; another lamp does that too"


def judge_light(ev):
    """(status, reason) from the measured numbers alone, for a face that answers the screen."""
    status, reason = judge_shape(ev)
    # part of a view may show another light than the rest
    return (status, reason) if status == "fail" else judge_steps(ev) or (status, reason)


def judge_shape(ev):
    """The same without a look at the parts of the view."""
    rep, h, sh = ev["map_repeatability"], ev.get("halves"), ev["shading"]
    plain = sh["slope"] < SHADING_FLAT and sh.get("range", [0, 0])[1] < FLAT_AT_MOST
    # one that could not be measured is NaN and compares false either way
    noisy = not rep >= MIN_MAP_REPEAT
    if ev["explained"] < STRONG_LIGHT_R2:
        # a display's glass mirrors this phone's screen onto part of a played-back face
        return "cannot_tell", "the face answers the screen only in part; a reflection off glass does the same"
    if h:
        a, b = h["slope_in_each_half_of_the_clip"]
        if noisy:
            return "cannot_tell", "the face answers the screen, but the map of the answer is too noisy to show a shape"
        if HALVES_SOLID <= h["slope"] <= HALVES_MAX and h["correlation"] >= HALVES_CORRELATION and min(a, b) > 0:
            return "pass", "light from the upper and lower half of the screen falls on the face as on a head"
        # a real face now and then answers without a clear shape; a sheet does so in every part of the view, and to both halves together
        if plain and h["slope"] < HALVES_FLAT and max(a, b) < HALVES_SOLID and h.get("range", [0, 0])[1] < FLAT_AT_MOST:
            return "fail", "light from the two halves of the screen falls on the face as on a sheet, without a head's shape"
        return "cannot_tell", "the face answers the screen; the shape in the answer is not clear"
    if ev["screen_share_of_light"] > MAX_SCREEN_SHARE:
        return "cannot_tell", "the face answers the screen; the room is so dark that shading and skin brightness cannot be told apart with one colour"
    if noisy:
        return "cannot_tell", "the face answers the screen, but the map of the answer is too noisy to show a shape"
    if SHADING_SOLID <= sh["slope"] <= HALVES_MAX and sh["correlation"] >= SHADING_CORRELATION:
        return "pass", "the screen's light falls on the face as on a head"
    if plain:
        # two of four real faces look like this, so by itself it is held against nobody
        return "cannot_tell", "the screen's light shows no head's shape on the face; with one colour that happens to real faces too"
    return "cannot_tell", "the face answers the screen; the shape in the answer is not clear"


def _settled(t):
    """Indices of each part of the view that is long enough and has no gap."""
    parts = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) >= 0.3) + 1)
    return [k for k in parts if len(k) and t[k[-1]] - t[k[0]] >= MIN_STEPS_S]


def _windows(t, parts):
    """Pieces of the shortest length that is judged, two seconds apart, of every longer part."""
    return [p[(t[p] >= a) & (t[p] <= a + MIN_STEPS_S + 1e-9)] for p in parts if t[p[-1]] - t[p[0]] > MIN_STEPS_S + 1 for a in np.arange(t[p[0]], t[p[-1]] - MIN_STEPS_S + 1e-9, 2.0)]


def _steps(y, t, changes, lags, drive, fade_s=0.1):
    """Sharp jumps of the face's colour: (how many, how many when the screen's stays, how many the other way than the screen's).
    The last two are told for the delay under which the fewest disagree."""
    v = np.diff(y, axis=0)
    d = np.linalg.norm(v, axis=1)
    limit = 6 * np.median(d) + 1e-6
    if not np.percentile(d, 97) > limit:
        return 0, 0, 0
    at = np.flatnonzero(d > limit)
    # one change can take a few pictures
    at = np.array([g[np.argmax(d[g])] for g in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)])
    odd = []
    for lag in lags:
        near = ((changes[None] + lag < t[at + 1, None]) & (changes[None] + lag + fade_s > t[at, None])).any(axis=1)
        against = (np.diff(drive(lag), axis=0)[at] * v[at]).sum(axis=1) < 0
        odd.append((int((~near).sum()), int((near & against).sum())))
    return len(at), *min(odd, key=sum)


# ---------------------------------------------------------------- 3. eye glint

def _eye_glint(frame, lm):
    """Per eye: linear RGB of the brightest spot on the iris above the iris itself, and where it sits."""
    out = np.full((2, 5), np.nan)
    for i, c in enumerate((_IRIS_A, _IRIS_B)):
        p, r = lm[c], float(np.linalg.norm(lm[c + 1:c + 5] - lm[c], axis=1).mean())
        if r < 2.5:
            continue
        n = int(math.ceil(r))
        x0, y0 = int(round(p[0])) - n, int(round(p[1])) - n
        crop = frame[max(y0, 0):y0 + 2 * n + 1, max(x0, 0):x0 + 2 * n + 1]
        if min(x0, y0) < 0 or crop.shape[:2] != (2 * n + 1, 2 * n + 1):
            continue
        lin = _TO_LINEAR[crop][:, :, ::-1].astype(np.float64)
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1] / r
        disc = xx ** 2 + yy ** 2 < 0.8
        g = cv2.GaussianBlur(lin.sum(axis=2), (0, 0), max(0.5, 0.08 * r))
        g[~disc] = -1
        y, x = np.unravel_index(int(np.argmax(g)), g.shape)
        spot = (xx - xx[y, x]) ** 2 + (yy - yy[y, x]) ** 2 < max(0.12, 1.0 / r) ** 2
        out[i] = *(lin[spot].mean(axis=0) - np.median(lin[disc], axis=0)), xx[y, x], yy[y, x]
    return out


def glint_evidence(tape, schedule, light):
    ev = {"status": "cannot_tell", "number": None, "number_means": "how much more strongly the highlight in the eyes follows the screen colours than the skin does"}
    if tape.face_px < MIN_GLINT_FACE_PX:
        ev["reason"] = f"the face is {tape.face_px:.0f} px wide; a highlight on the cornea needs about {MIN_GLINT_FACE_PX:.0f}"
        return ev
    if not schedule or not light.get("lit_by_screen"):
        ev["reason"] = "the screen's light is not seen on the face, so a highlight could not be tied to it"
        return ev
    e, t = np.stack(tape.eyes), np.array(tape.t)
    lag, skin = light["response"]["lag_s"], light["response"]["strength"]
    eyes = []
    for i in range(2):
        ok = np.isfinite(e[:, i, 0]) & (e[:, i, :3].min(axis=1) > 0.004)
        if ok.sum() < 40:
            eyes.append({"frames": int(ok.sum())})
            continue
        y = _highpass(np.clip(_chroma(e[ok, i, :3], t[ok]), -2, 2), t[ok])
        d = np.concatenate(_drive(schedule, t[ok], lag, np.ones(int(ok.sum()))), axis=1)
        r2, c = _r2(d, y)
        eyes.append({"frames": int(ok.sum()), "explained": r2, "strength": float(sum(np.trace(c[j:j + 2]) for j in range(0, len(c), 2)) / 2), "at": [round(float(v), 2) for v in np.median(e[ok, i, 3:], axis=0)]})
    ev["eyes"] = eyes
    good = [q for q in eyes if q.get("explained", 0) >= MIN_GLINT_R2 and q["strength"] > 0]
    if len(good) == 2:
        ratio = min(q["strength"] for q in good) / max(skin, 1e-3)
        ev["number"] = ratio
        if light["screen_share_of_light"] > MAX_SCREEN_SHARE:
            ev["reason"] = "both eyes show a highlight in the screen's colours, but in a dark room so would a printed one"
        elif ratio >= GLINT_TO_SKIN:
            ev["status"], ev["reason"] = "pass", "both eyes show a highlight that is the screen itself"
        else:
            ev["reason"] = "the bright spot in the eyes changes colour no more than the skin does, as a printed highlight would"
    else:
        ev["reason"] = "no highlight in the screen's colours was made out in both eyes; glasses, closed lids or a turned gaze can hide it"
    return ev


# ---------------------------------------------------------------- 4. replay artefacts

_CTX = 256
_CTX_SPAN = 4.4


def _context_crop(frame, lm):
    """(edge map of the surroundings laid out on the face's own plane, native-resolution skin patch)"""
    size = _face_size(lm)
    h, _ = cv2.findHomography(lm[_STEADY], CANON[_STEADY][:, :2] / FACE_MM, 0)
    scale = _CTX / _CTX_SPAN
    m = np.array([[scale, 0, _CTX / 2], [0, scale, _CTX / 2], [0, 0, 1.0]]) @ h
    q = min(1.0, scale * 2 / size)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
    ctx = cv2.warpPerspective(small, m @ np.diag([1 / q, 1 / q, 1.0]), (_CTX, _CTX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    seen = cv2.warpPerspective(np.full_like(small, 255), m @ np.diag([1 / q, 1 / q, 1.0]), (_CTX, _CTX), flags=cv2.INTER_NEAREST)
    c = lm[[50, 280, 6]].mean(axis=0)
    n = int(np.clip(size * 0.5, 32, 256)) // 2 * 2
    x0, y0 = int(c[0] - n / 2), int(c[1] - n / 2)
    patch = gray[max(y0, 0):y0 + n, max(x0, 0):x0 + n]
    return ctx, seen, patch if patch.shape == (n, n) else None


def _moire_peak(patch):
    """Strongest isolated peak of the skin's spectrum over its neighbourhood, in robust deviations."""
    n = len(patch)
    g = patch.astype(np.float32)
    g = g - cv2.GaussianBlur(g, (0, 0), n / 24)
    s = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g * np.outer(np.hanning(n), np.hanning(n))))) + 1.0).astype(np.float32)
    f = np.hypot(*np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(np.fft.fftfreq(n))))
    d = s - cv2.medianBlur(s, 5)
    band = (f > 6.0 / n) & (f < 0.42)
    # the block grid of the video codec sits on the axes
    axis = np.abs(np.fft.fftshift(np.fft.fftfreq(n))) < 1.5 / n
    band[axis] = False
    band[:, axis] = False
    v = d[band]
    return float(v.max() / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-6))


def _edge_lines(ctx, seen):
    """Straight edges that keep their place on the face's plane while the view changes: how much of each side of a frame round the face they fill."""
    acc = {}
    for axis in (0, 1):
        rows = []
        for c in ctx:
            g = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.0)
            d = cv2.Sobel(g, cv2.CV_32F, 1 - axis, axis, scale=1 / 8)
            rows.append(np.abs(d) / (np.abs(d) + 4.0) * np.sign(d))
        ok = np.mean([(cv2.erode(s, np.ones((7, 7), np.uint8)) > 0) for s in seen], axis=0) > 0.7
        acc[axis] = np.abs(np.mean(rows, axis=0)) * ok
    out = {}
    u = _CTX / _CTX_SPAN
    mid = _CTX / 2
    for name, axis, lo, hi in (("left", 0, 0, mid - 0.62 * u), ("right", 0, mid + 0.62 * u, _CTX), ("top", 1, 0, mid - 0.7 * u), ("bottom", 1, mid + 0.75 * u, _CTX)):
        m = acc[axis] if axis == 0 else acc[axis].T
        best = 0.0
        # lines across the face's height or width, up to 12 degrees off square
        a, b = int(mid - 0.6 * u), int(mid + 0.6 * u)
        ys = np.arange(a, b)
        for slope in np.linspace(-0.2, 0.2, 21):
            for x0 in np.arange(max(lo, 2), min(hi, _CTX - 2)):
                x = np.round(x0 + slope * (ys - mid)).astype(int)
                if x.min() < 0 or x.max() >= _CTX:
                    continue
                best = max(best, float((m[ys, x] > 0.35).mean()))
        out[name] = best
    return out


def artefact_evidence(tape):
    ev = {"status": "cannot_tell", "number": None, "number_means": "sides of a straight frame that stays fixed to the face (paper edge or bezel), 0 to 4"}
    ctx = [c[1] for c in tape.crops]
    if len(ctx) < 5:
        ev["reason"] = "the face was seen for too short a time"
        return ev
    patches = [c[2] for c in ctx if c[2] is not None and len(c[2]) >= 48]
    if len(patches) >= 5:
        ev["moire_peak"] = float(np.median([_moire_peak(p) for p in patches]))
    ev["edges"] = _edge_lines([c[0] for c in ctx], [c[1] for c in ctx])
    sides = sum(v >= EDGE_LINES for v in ev["edges"].values())
    ev["number"] = sides
    ev["refresh_banding"] = "not measured"
    if ev.get("moire_peak", 0) >= MOIRE_PEAK:
        ev["status"], ev["reason"] = "fail", "the skin carries a regular fine pattern, as when a display or halftone print is filmed"
    elif sides >= 2:
        # shoulders, hair and a wall behind a steady head do this too, so it is never held against anyone
        ev["reason"] = "straight edges on two or more sides stay with the face; worth a look for a sheet's border or a bezel"
    else:
        ev["reason"] = "no frame or fine regular pattern was found; a good replay need not show either"
    return ev


# ---------------------------------------------------------------- 5. learned anti-spoofing model

PAD_BASE = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/"
PAD_MODELS = [
    ("MiniFASNetV2.onnx", "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907", 2.7),
    ("MiniFASNetV1SE.onnx", "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676", 4.0),
]


def _pad_crops(frame, lm):
    """80x80 crops at the two models' own margins, shifted to stay inside the picture as upstream does."""
    b = _detect(frame)
    if b is None:
        return None
    h, w = frame.shape[:2]
    out = []
    for _, _, scale in PAD_MODELS:
        s = min((h - 1) / b[3], (w - 1) / b[2], scale)
        nw, nh = b[2] * s, b[3] * s
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        x0 = min(max(cx - nw / 2, 0), w - 1 - nw)
        y0 = min(max(cy - nh / 2, 0), h - 1 - nh)
        out.append(cv2.resize(frame[int(y0):int(y0 + nh) + 1, int(x0):int(x0 + nw) + 1], (80, 80)))
    return out


def pad_evidence(tape):
    ev = {"status": "cannot_tell", "number": None, "number_means": "probability of a live face from MiniFASNet V2 and V1SE, mean over frames", "advisory": True, "model": "MiniFASNetV2+V1SE (yakhyo/face-anti-spoofing, release `weights`)"}
    crops = [c[2] for c in tape.crops if c[2] is not None][:16]
    if len(crops) < 3:
        ev["reason"] = "too few usable frames"
        return ev
    try:
        if "pad" not in _MODELS:
            _MODELS["pad"] = [cv2.dnn.readNetFromONNX(_fetch(PAD_BASE + n, h, n)) for n, h, _ in PAD_MODELS]
    except Exception as e:
        ev["reason"] = f"model unavailable: {str(e)[:120]}"
        return ev
    live = np.zeros(len(crops))
    for i, net in enumerate(_MODELS["pad"]):
        # raw 0-255 BGR, no scaling: dividing by 255 breaks these weights
        for j, c in enumerate(crops):
            net.setInput(c[i].astype(np.float32).transpose(2, 0, 1)[None])
            z = net.forward().ravel()
            p = np.exp(z - z.max())
            live[j] += p[1] / p.sum() / len(PAD_MODELS)
    ev["number"] = float(live.mean())
    if live.mean() < PAD_ATTACK:
        ev["status"], ev["reason"] = "fail", "looks like a filmed display or print to a model trained on those"
    else:
        ev["status"], ev["reason"] = "pass", "looks live to the model, which misses most paper and all silicone masks"
    return ev


# ---------------------------------------------------------------- 6. depth camera

def read_depth(path):
    """A DPT1 file as a list of {t_s, depth_m (h, w), k}; the format is specified in SOLID.md."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"DPT1":
        raise ValueError("not a DPT1 file")
    out, at = [], 4
    while at + 28 <= len(data):
        t, w, h, fx, fy, cx, cy = struct.unpack_from("<dHH4f", data, at)
        at += 28
        if at + 2 * w * h > len(data):
            break
        out.append({"t_s": t, "depth_m": np.frombuffer(data, "<f2", w * h, at).reshape(h, w).astype(np.float32), "k": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])})
        at += 2 * w * h
    return out


_RIM = (CANON[:, 1] < 45) & (CANON_N[:, 2] < -0.35)


def relief_of_points(p):
    """Relief gain and eye spacing of 468 measured points in millimetres, some of them NaN."""
    ok = np.isfinite(p).all(axis=1) & _RIM
    if ok.sum() < 80:
        return None
    a, b = CANON[ok], p[ok]
    # similarity onto the canonical face, robustly, so that the shape error is free of the pose
    w = np.ones(len(a))
    for _ in range(6):
        ma, mb = np.average(a, axis=0, weights=w), np.average(b, axis=0, weights=w)
        u, s, vt = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
        d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        r = u @ d @ vt
        q = (b - mb) @ r
        # sideways scale only, or a flat face would drag it down
        scale = float((w[:, None] * q[:, :2] * (a - ma)[:, :2]).sum() / (w[:, None] * (a - ma)[:, :2] ** 2).sum())
        if not 1e-6 < scale < math.inf:
            return None
        e = np.linalg.norm(q / scale - (a - ma), axis=1)
        w = 1.0 / np.maximum(1.0, e / (2 * np.median(e) + 1e-6))
    base = _smooth_map(a)
    gain, corr = _partial(q[:, 2] / scale, a[:, 2], base, w)
    return gain, corr, scale * IPD_MM


def depth_evidence(tape, depth, k):
    ev = {"status": "cannot_tell", "number": None, "number_means": "relief in the depth maps relative to a real head: about 1 a head, 0 a sheet, flat or bent"}
    if not depth:
        ev["reason"] = "no depth maps were recorded"
        return ev
    t = np.array(tape.t)
    if not len(t):
        ev["reason"] = "no face was measured to look for in the depth maps"
        return ev
    rows = []
    for d in depth:
        i = int(np.argmin(np.abs(t - d["t_s"])))
        if abs(t[i] - d["t_s"]) > 0.05:
            continue
        lm = np.c_[tape.lm[i][:468], np.ones(468)] @ np.linalg.inv(k).T
        xy = lm @ d["k"].T
        z = cv2.remap(d["depth_m"], xy[:, :1].astype(np.float32), xy[:, 1:2].astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).ravel() * 1000.0
        # some cameras write zero for a depth they could not measure
        r = relief_of_points(lm * np.where(z > 0, z, np.nan)[:, None])
        if r:
            rows.append(r)
    if len(rows) < 5:
        ev["reason"] = "the depth maps do not cover the face"
        return ev
    g, c, ipd = np.median(rows, axis=0)
    ev.update({"number": float(g), "correlation": float(c), "maps_used": len(rows), "eye_spacing_mm": float(ipd)})
    if g < DEPTH_FLAT:
        ev["status"], ev["reason"] = "fail", "the depth camera sees a sheet where the face is"
    elif g > DEPTH_SOLID and c > 0.6:
        ev["status"], ev["reason"] = "pass", "the depth camera sees a head"
    else:
        ev["reason"] = "the depth maps are not clear"
    return ev


# ---------------------------------------------------------------- 7. direct view against mirror view

def _open_signals(lm):
    """Mouth and eye opening, relative to the face."""
    w = np.linalg.norm(lm[:, 454] - lm[:, 234], axis=1)
    mouth = np.linalg.norm(lm[:, 13] - lm[:, 14], axis=1) / w
    eyes = (np.linalg.norm(lm[:, 159] - lm[:, 145], axis=1) + np.linalg.norm(lm[:, 386] - lm[:, 374], axis=1)) / w
    return np.c_[mouth, eyes]


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt(max((a * a).sum() * (b * b).sum(), 1e-18)))


def stereo_rays(lm_front, lm_back, k_front, k_back, n, d):
    """Rays to the same landmarks in front-camera axes. The mirror turns the front camera
    into a second camera at 2dn looking along reflected rays. Front landmarks are from the
    flipped picture. Returns origin of the virtual camera, its directions, directions of the back camera."""
    f = np.c_[lm_front, np.ones(len(lm_front))] @ np.linalg.inv(k_front).T * [-1.0, 1.0, 1.0]
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    b = np.c_[lm_back, np.ones(len(lm_back))] @ np.linalg.inv(k_back).T
    b = b / np.linalg.norm(b, axis=1, keepdims=True) @ (FRONT @ BACK).T
    return 2 * d * n, f - 2 * np.outer(f @ n, n), b


def _meet(o1, d1, o2, d2):
    """Midpoints of the shortest links between ray pairs, and the links as angles seen from the cameras."""
    w = o1 - o2
    b = (d1 * d2).sum(1)
    d, e = d1 @ w, d2 @ w
    q = np.maximum(1 - b * b, 1e-9)
    s, t = (b * e - d) / q, (e - b * d) / q
    p1, p2 = o1 + s[:, None] * d1, o2 + t[:, None] * d2
    gap = np.linalg.norm(p1 - p2, axis=1)
    return (p1 + p2) / 2, np.degrees(gap / np.maximum((np.abs(s) + np.abs(t)) / 2, 1.0)), np.minimum(s, t)


def stereo_evidence(tape, tape2, k, k2, mirror, capture, gyro):
    ev = {"status": "cannot_tell", "number": None, "number_means": "median angle in degrees by which the two views of the same landmarks miss each other"}
    if not mirror or len(tape.t) < MIN_FRAMES or len(tape2.t) < MIN_FRAMES:
        ev["reason"] = "needs the mirror plane from shared/rigid.py and a face in both views"
        return ev
    mt = np.array([m["t_ms"] for m in mirror]) / 1000.0
    mn, md = np.array([m["n"] for m in mirror], float), np.array([m["d_mm"] for m in mirror], float)
    t1, t2 = np.array(tape.t), np.array(tape2.t)
    pairs = []
    for i, t in enumerate(t1):
        j, m = int(np.argmin(np.abs(t2 - t))), int(np.argmin(np.abs(mt - t)))
        if abs(t2[j] - t) < 0.02 and abs(mt[m] - t) < 0.04:
            pairs.append((i, j, m))
    if len(pairs) < MIN_FRAMES:
        ev["reason"] = "the two videos and the mirror plane share too few moments"
        return ev
    ev["frames"] = len(pairs)
    if gyro is not None and gyro.covers(t1):
        tm = mt[[p[2] for p in pairs]]
        # the gyro was flipped with the picture; the plane is in unflipped axes
        world = np.einsum("tij,tj->ti", gyro.at(tm), mn[[p[2] for p in pairs]] * [-1.0, 1.0, 1.0])
        world = world / np.linalg.norm(world, axis=1, keepdims=True)
        mean = world.mean(axis=0) / np.linalg.norm(world.mean(axis=0))
        ev["mirror_plane_spread_deg"] = float(np.degrees(np.arccos(np.clip(world @ mean, -1, 1))).mean())
        if ev["mirror_plane_spread_deg"] > MAX_PLANE_SPREAD_DEG:
            ev["reason"] = "one flat mirror does not explain all frames; it may be curved or warped"
            return ev
    given = ((capture or {}).get("back") or {}).get("position_from_front_camera_mm")

    def rays(i, j, m, n=None, d=None):
        return stereo_rays(tape.lm[i][:468][_STEADY], tape2.lm[j][:468][_STEADY], k, k2, mn[m] if n is None else n, md[m] if d is None else d)

    def offset(rows):
        """The back camera's place that lets all ray pairs meet best; linear, as the miss is a triple product."""
        a, b = [], []
        for o, u, v in rows:
            c = np.cross(u, v)
            s = np.linalg.norm(c, axis=1, keepdims=True)
            a.append(c / np.maximum(s, 1e-6))
            b.append(a[-1] @ o)
        a, b = np.concatenate(a), np.concatenate(b)
        w = np.ones(len(b))
        for _ in range(6):
            p = np.linalg.solve((a * w[:, None]).T @ a + 1e-3 * len(a) * np.eye(3) * 1e-3, (a * w[:, None]).T @ b)
            e = np.abs(a @ p - b)
            w = 1.0 / np.maximum(1.0, e / (1.5 * np.median(e) + 1e-6))
        return p

    def miss(rows, at):
        return float(np.median([np.median(_meet(o, u, at, v)[1]) for o, u, v in rows]))

    true = [rays(*p) for p in pairs]
    fitted = offset(true)
    at = FRONT @ np.asarray(given, float) if given else fitted
    ev["back_camera_mm"] = {"used": [round(float(v), 1) for v in FRONT @ at], "from": "capture" if given else "fitted", "fitted": [round(float(v), 1) for v in FRONT @ fitted], "plausible": bool(np.linalg.norm(fitted) < 80)}
    deg = miss(true, at)
    n = len(pairs)
    shift = [miss([rays(pairs[a][0], pairs[(a + s) % n][1], pairs[a][2]) for a in range(0, n, 2)], at) for s in np.linspace(n // 5, n - n // 5, 7).astype(int)]
    tilt = [miss([rays(i, j, m, n=cv2.Rodrigues(np.radians(5.0) * np.array(ax, float))[0] @ mn[m]) for i, j, m in pairs[::2]], at) for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
    ev.update({"number": deg, "miss_px": math.radians(deg) * k[0, 0], "null_shifted_deg": float(np.median(shift)), "null_tilted_plane_deg": float(np.median(tilt))})
    ahead = []
    for i, j, m in pairs:
        o, u, v = stereo_rays(tape.lm[i][:468], tape2.lm[j][:468], k, k2, mn[m], md[m])
        p = _meet(o, u, at, v)[0]
        # the back camera looks away from the screen, so the head stands on the -z side with x reversed
        ahead.append(p)
    rel = [relief_of_points(p @ (FRONT @ BACK)) for p in ahead]
    rel = np.array([r for r in rel if r])
    s1, s2 = _open_signals(np.array([tape.lm[p[0]] for p in pairs])), _open_signals(np.array([tape2.lm[p[1]] for p in pairs]))
    ev["expression_agreement"] = {"mouth": round(_corr(s1[:, 0], s2[:, 0]), 3), "eyes": round(_corr(s1[:, 1], s2[:, 1]), 3)}
    # blinking or talking in one view that the other does not show
    amount = [[float(np.percentile(s[:, j], 98) - np.percentile(s[:, j], 2)) for s in (s1, s2)] for j in (0, 1)]
    ev["expression_agreement"]["amount"] = {"mouth": [round(v, 3) for v in amount[0]], "eyes": [round(v, 3) for v in amount[1]]}
    unlike = [name for j, name in ((0, "mouth"), (1, "eyes")) if max(amount[j]) >= MIN_EXPRESSION and max(amount[j]) > 2 * min(amount[j]) and _corr(s1[:, j], s2[:, j]) < MIN_EXPRESSION_AGREEMENT]
    if len(rel) < 10:
        ev["reason"] = "the landmarks could not be placed in space"
        return ev
    g, c, ipd = np.median(rel, axis=0)
    ev.update({"relief": float(g), "relief_correlation": float(c), "eye_spacing_mm": float(ipd)})
    if deg > MAX_STEREO_DEG and deg > 0.5 * ev["null_shifted_deg"]:
        ev["status"], ev["reason"] = "fail", "the direct view and the mirror view do not show the same face in the same place at the same time"
    elif deg > MAX_STEREO_DEG:
        ev["reason"] = "the two views agree only roughly"
    elif g < STEREO_FLAT:
        ev["status"], ev["reason"] = "fail", "seen from both sides at once, the face is a sheet"
    elif unlike:
        ev["status"], ev["reason"] = "fail", f"the {' and '.join(unlike)} move in one view and not in the other"
    elif not EYE_SPACING_MM[0] <= ipd <= EYE_SPACING_MM[1]:
        ev["status"], ev["reason"] = "fail", f"measured across both views the eyes are {ipd:.0f} mm apart, which is not a human size"
    elif g > STEREO_SOLID:
        ev["status"], ev["reason"] = "pass", "both views agree on one solid head of human size"
    else:
        ev["reason"] = "both views agree, but the relief is not clear"
    return ev


# ---------------------------------------------------------------- summary

def _in_mm(scale):
    return scale and {"correlation": scale["correlation"], "phone_sway_mm": scale["phone_sway_mm"], "eye_spacing_mm": scale["scale"] * IPD_MM}


def scale_evidence(motion):
    """Size of the face from the accelerometer: a small screen or photo gives itself away."""
    ev = {"status": "cannot_tell", "number": None, "number_means": "distance between the eyes in millimetres, from the accelerometer and the picture"}
    a = motion.get("accelerometer")
    if not a:
        ev["reason"] = "needs an IMU and the face for at least 4 s without a break"
        return ev
    eyes = a["eye_spacing_mm"]
    # what a shorter stretch of the same movement would have said
    low, high = a.get("eye_spacing_range_mm") or (eyes, eyes)
    ev.update({"number": eyes, "range": [low, high], "correlation": a["correlation"], "phone_sway_mm": a["phone_sway_mm"], "sideways": a.get("sideways")})

    def told(q):
        return q["phone_sway_mm"] >= MIN_SWAY_MM and q["correlation"] >= MIN_ACCEL_CORRELATION

    def tiny(q, most):
        # a head that moves on its own as well looks smaller by up to the share the phone does not explain
        return q["eye_spacing_mm"] > 0 and most / q["correlation"] ** 2 < TOO_SMALL_MM

    if a["phone_sway_mm"] < MIN_SWAY_MM:
        ev["reason"] = f"the phone swayed only {a['phone_sway_mm']:.0f} mm, slow drift left out; quicker movement is needed"
    elif not told(a):
        ev["reason"] = "the face's movement in the picture is not mainly the phone's own"
    elif EYE_SPACING_MM[0] <= low and high <= EYE_SPACING_MM[1]:
        ev["status"], ev["reason"] = "pass", "the face has a human size; so does a life-size print"
    elif low > 0 and tiny(a, high):
        q = a.get("sideways")
        if q and told(q) and tiny(q, q["eye_spacing_mm"]):
            ev["status"], ev["reason"] = "fail", f"the eyes are {eyes:.0f} mm apart, as on a phone's screen"
        else:
            ev["reason"] = f"the eyes seem {eyes:.0f} mm apart, but not from sideways movement at more than one time; a head that leans to the phone as it comes closer looks that small, so its size is unclear"
    elif eyes > EYE_SPACING_MM[1]:
        ev["reason"] = f"the eyes seem {eyes:.0f} mm apart; a head that moves with the phone looks that large, so its size is unclear"
    elif eyes < EYE_SPACING_MM[0]:
        ev["reason"] = f"the eyes seem {eyes:.0f} mm apart; a head that moves against the phone looks that small, so its size is unclear"
    else:
        ev["reason"] = "the face's size comes out differently in parts of the view, so it is unclear"
    return ev


def judge_scale(ev):
    """scale_evidence again from its stored numbers."""
    a = {"eye_spacing_mm": ev["number"], "eye_spacing_range_mm": ev.get("range"), "sideways": ev.get("sideways"), "correlation": ev.get("correlation"), "phone_sway_mm": ev.get("phone_sway_mm")}
    return scale_evidence({"accelerometer": a if ev["number"] is not None else None})


def summarise(ev):
    """Conservative: one clear contradiction is enough to refuse, and `solid` needs relief plus a reason to exclude a replay."""
    st = {k: v["status"] for k, v in ev.items()}
    # what is only advice is told beside the answer and does not make it
    why = [f"{k}: {v['reason']}" for k, v in ev.items() if v["status"] == "fail" and not v.get("advisory")]
    stereo_flat = st.get("mirror_stereo") == "fail" and ev["mirror_stereo"].get("relief", 1) < STEREO_FLAT and "sheet" in ev["mirror_stereo"]["reason"]
    if st["motion"] == "fail" or st["depth"] == "fail" or stereo_flat:
        if st["motion"] != "pass" or st["depth"] == "fail":
            return {"status": "flat", "reasons": why}
    if why:
        return {"status": "inconsistent", "reasons": why}
    if "pass" not in (st["motion"], st["depth"], st.get("mirror_stereo")):
        return {"status": "cannot_tell", "reasons": [f"motion: {ev['motion']['reason']}"]}
    follow = ev["motion"].get("follow")
    backing = []
    if st["motion"] == "pass" and follow and follows(follow):
        backing.append("motion: the view of the face changes as the phone's own path says it should")
    if st["light"] == "pass":
        backing.append(f"light: {ev['light']['reason']}")
    if st["depth"] == "pass":
        backing.append(f"depth: {ev['depth']['reason']}")
    if st.get("mirror_stereo") == "pass":
        backing.append(f"mirror_stereo: {ev['mirror_stereo']['reason']}")
    if st["scale"] == "pass" and ev["light"].get("lit_by_screen") and ev["light"]["explained"] >= STRONG_LIGHT_R2:
        backing.append("scale, light: a face of human size that answers this screen's colours")
    head = [f"motion: {ev['motion']['reason']}"] if st["motion"] == "pass" else []
    if ev["light"].get("contradicted_in_passing"):
        return {"status": "cannot_tell", "reasons": head + [f"light: {ev['light']['reason']}"]}
    if backing:
        return {"status": "solid", "reasons": head + backing, "not_excluded": "a worn or rigid mask: only pulse, blinking and expression can speak to that"}
    return {"status": "cannot_tell", "reasons": head + ["a played-back video of a moving head is not excluded: the head turned with the phone, and light and size gave no answer"]}


# decimals of a number in the report; every decision is made before
_DECIMALS = {"face_px": 0, "face_distance_mm": 0, "view_change_deg": 1, "view_change_aligned_deg": 1, "phone_travel_deg": 1, "phone_sway_mm": 1, "eye_spacing_mm": 1, "eye_spacing_range_mm": 1, "face_shift_px_s": 1, "moire_peak": 1, "miss_px": 1,
             "flat_rms_px": 2, "bent_rms_px": 2, "per_reference": 2, "expected_parallax_px": 2, "seen_parallax_px": 2, "picture_explained": 2, "phone_rate_deg_s": 2, "screen_share_of_light": 2,
             "edges": 2, "mirror_plane_spread_deg": 2, "tint_swing": 4, "from_s": 2, "to_s": 2, "vertical_gradient": 4, "expected_contrast": 4, "response": 17}


def rounded(v, decimals=_DECIMALS, places=3):
    """Evidence as it goes into the report."""
    if isinstance(v, dict):
        return {k: rounded(x, decimals, decimals.get(k, places)) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [rounded(x, decimals, places) for x in v]
    if not isinstance(v, float) or not math.isfinite(v):
        return v
    return round(v, places) if places else round(v)


def analyze(video_path, imu=None, schedule=None, capture=None, depth=None, situation="direct", video2=None, mirror=None, max_seconds=None, ranges=None):
    """See SOLID.md.

    video2: the back camera's video (reflected recordings). Where shared/films.py does not know when
    either film's pictures were taken, both are held to begin together.
    mirror: the mirror plane per frame in front-camera axes, [{"t_ms", "n", "d_mm"}], from shared/rigid.py.
    ranges: use only [(start_s, end_s), ...], for recordings that mix situations."""
    if situation not in ("direct", "reflected"):
        raise ValueError("situation must be 'direct' or 'reflected'")
    t0 = time.perf_counter()
    flip = situation == "reflected"
    tape2 = None
    with _LOCK:
        tape = read_tape(video_path, max_seconds, ranges, flip=flip)
        # a time known for one film only says nothing of how the two lie to each other
        if video2 and flip and (films.walls(video_path) is None) == (films.walls(video2) is None):
            tape2 = read_tape(video2, max_seconds, ranges, light=True)
        t1 = time.perf_counter()
        out = {"version": VERSION, "situation": situation, "frames_sampled": tape.frames, "frames_with_face": len(tape.t), "seconds_of_video": round(tape.seconds, 2), "face_px": round(tape.face_px)}
        k, src = intrinsics(capture, max(tape.width, 1), max(tape.height, 1))
        if flip:
            k[0, 2] = tape.width - 1 - k[0, 2]
        out["inputs"] = {"imu": imu is not None and len(imu) > 50, "schedule": bool(schedule), "intrinsics": src, "depth": bool(depth), "back_camera": tape2 is not None, "mirror_plane": bool(mirror), "clock_corrected": bool((capture or {}).get("clock_corrected"))}
        gyro = Gyro(imu, flip=flip) if out["inputs"]["imu"] else None
        motion, state = motion_evidence(tape, k, src, gyro)
        light = light_evidence(tape, state, schedule, capture, situation)
        ev = {"motion": motion, "scale": scale_evidence(motion), "light": light, "glint": glint_evidence(tape, schedule, light), "artefacts": artefact_evidence(tape), "depth": depth_evidence(tape, depth, k), "model": pad_evidence(tape)}
        if flip:
            # light comes back off the mirror along another path; its tests assume the direct one
            light.pop("contradicted_in_passing", None)
            if light["status"] != "cannot_tell":
                light["status"] = "cannot_tell"
                light["reason"] = "the face answers the screen; the shape test does not apply to light that came by way of a mirror" if light.get("lit_by_screen") else "the screen's light was not made out on the face; by way of a mirror little of it arrives"
            if tape2 is not None:
                k2 = back_intrinsics(capture, max(tape2.width, 1), max(tape2.height, 1))
                ev["mirror_stereo"] = stereo_evidence(tape, tape2, k, k2, mirror, capture, gyro)
            else:
                ev["mirror_stereo"] = {"status": "cannot_tell", "number": None, "reason": "needs the back camera's video, on the front one's clock"}
    out["evidence"] = {k: rounded(v, {**_DECIMALS, "number": {"scale": 1, "glint": 2}.get(k, 3)}) for k, v in ev.items()}
    out["solid"] = summarise(ev)
    # None: not answered, for want of a schedule or of enough video
    out["solid"]["lit_by_this_screen"] = light.get("lit_by_screen")
    out["seconds"] = {"read": round(t1 - t0, 2), "total": round(time.perf_counter() - t0, 2)}
    return out


def longest_view(stretches, situation, path):
    """(start_s, end_s) of the longest footage of one situation without a break in the film, or None"""
    t, views = films.seconds(path), []
    usual = None if t is None else films.interval(t)
    for s in stretches:
        if s["situation"] != situation:
            continue
        a, b = (s["from"] / 1000.0, s["to"] / 1000.0) if "from" in s else (s["from_s"], s["to_s"])
        if t is None:
            views.append((a, b))
            continue
        own = t[(t >= a - 1e-4) & (t <= b + 1e-4)]
        views += [(float(v[0]), float(v[-1])) for v in np.split(own, films.breaks(own, usual)) if len(v)]
    return max(views, key=lambda v: v[1] - v[0], default=None)


def _manifest(d, report):
    """The verified manifest in the shape shared/picture.py reads."""
    from shared import fast

    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    return fast.common(manifest, report) if fast.is_fast(manifest) else manifest


def load_bundle(d, report=None, situation="direct", path=None):
    """(video path, keyword arguments of analyze) from a validated bundle directory. Reads only.
    `report`: the structural verifier's JSON, when the bundle has no report.json yet: its slots, segments and emitters.
    `path`: the front camera's film, if it is not work/video.mp4.
    A recording that mixes views is cut to its longest stretch of `situation`."""
    from shared import picture

    ranges, path = None, path or os.path.join(d, "work", "video.mp4")
    capture = described(os.path.join(d, "capture.json"))
    if report is None:
        with open(os.path.join(d, "report.json")) as f:
            whole = json.load(f)
        report = whole["structural"]
        best = longest_view((whole.get("content") or {}).get("stretches") or [], situation, path)
        ranges = [best] if best else None
    slots, walls, manifest = report["slots"], films.walls(path), _manifest(d, report)
    # the film's seconds count from its own first picture; the phone's word is of the first picture of either camera
    t0_ms = float(walls[0]) if walls is not None and len(walls) else (capture.get("extra") or {}).get("first_video_wall_ms") or min((s["t_ms"] for s in slots), default=0.0)
    # the phone's sensors have their own clock; without its place in time they cannot be laid beside the film
    capture = picture.clocked(capture, picture.signed_origin(d, manifest), t0_ms if walls is not None and len(walls) else None)
    shift, imu = capture.get("pts_to_wall_ms"), np.zeros((0, 14))
    if shift is not None:
        imu = picture.read_imu(d, manifest)
        imu[:, 0] += (float(shift) - t0_ms) / 1000.0
    lit = report.get("emitters") is None or report["emitters"] & 1
    schedule = [{"t_ms": s["t_ms"] - t0_ms, **{q: s[q] for q in ("rgb", "rgb2", "torch_level") if s.get(q)}} for s in sorted(slots, key=lambda s: s["index"])] if lit else None
    return path, {"imu": imu, "schedule": schedule, "capture": capture, "ranges": ranges}


def mirror_from_rigid(collector, first_frame_ms):
    """The mirror plane per frame, for `mirror`, from a filled rigid.Collector whose times are wall milliseconds."""
    from shared import rigid

    collector.choose_frames()
    if not collector.solutions:
        return []
    chosen = rigid.select_branches(collector.solutions)
    normals = np.array([rigid.reflection_of(r)[0] for r, _, _ in chosen])
    _, _, dist = rigid.fit_offset(normals, np.array([t for _, t, _ in chosen]))
    return [{"t_ms": float(w - first_frame_ms), "n": n.tolist(), "d_mm": float(d)} for w, n, d in zip(collector.times, normals, dist)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Is the face a real 3D head lit by this phone's screen? See SOLID.md.")
    ap.add_argument("path", help="a video, or a validated bundle directory")
    ap.add_argument("--imu", help="IMU1 file on the video's clock")
    ap.add_argument("--schedule", help="JSON list of {t_ms, rgb, rgb2?}")
    ap.add_argument("--capture", help="capture.json")
    ap.add_argument("--depth", help="DPT1 file")
    ap.add_argument("--mirror", help="JSON list of {t_ms, n, d_mm} from shared/rigid.py")
    ap.add_argument("--video2", help="the back camera's video")
    ap.add_argument("--situation", choices=["direct", "reflected"], default="direct")
    ap.add_argument("--from-s", type=float, default=None)
    ap.add_argument("--to-s", type=float, default=None)
    a = ap.parse_args(argv)
    if os.path.isdir(a.path):
        path, kw = load_bundle(a.path, situation=a.situation)
    else:
        path, kw = a.path, {}
        if a.imu:
            kw["imu"] = read_imu(a.imu)
        if a.capture:
            kw["capture"] = described(a.capture)
        for key in ("schedule", "mirror"):
            if getattr(a, key):
                with open(getattr(a, key)) as f:
                    kw[key] = json.load(f)
        if a.depth:
            kw["depth"] = read_depth(a.depth)
    if a.video2:
        kw["video2"] = a.video2
    if a.from_s is not None or a.to_s is not None:
        kw["ranges"] = [(a.from_s or 0.0, a.to_s if a.to_s is not None else 1e9)]
    json.dump(analyze(path, situation=a.situation, **kw), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
