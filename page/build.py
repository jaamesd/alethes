# Puts the figures, links and references into the article: python3 page/build.py
import os, re, subprocess
here = os.path.dirname(os.path.abspath(__file__)); page = open(here + "/article.html").read()
heads = re.findall(r'<h([23]) id="([\w-]+)">(.*?)</h\1>', page)
page = page.replace("<!--NAV-->", '<nav aria-label="Sections">' + "".join(f'<a{" class=" + chr(34) + "sub" + chr(34) if n == "3" else ""} href="#{i}">{t}</a>' for n, i, t in heads) + "</nav>")
page = re.sub(r"<figure.*?</figure>", lambda m: f'<div class="cell">{m[0]}</div>', page, flags=re.S)

# ---- the figures are drawn in figures/, one file each, from one kit
import sys, importlib
sys.dont_write_bytecode = True; sys.path.insert(0, here + "/figures"); import kit
ART = dict(WHOLE="whole", OVER="over", SLICE="slice_", ACT="act", CATCH="catch", TRADE="trade", PRESS="press")
SMALL = dict(PHOTO="stalin.photo", V1="phone.side", V4="phone.front", V5="phone.back", A1="abuse.a1", A2="abuse.a2", N2="notary.after", NET1="net.one", NET2="net.three", G1="sat.g1", G2="sat.g2", G3="sat.g3")
SIZE = dict(stalin=(840, 696), abuse=(420, 150), net=(420, 206), notary=(442, 240))
for slot, n in ART.items():
    if f"<!--{slot}-->" in page:
        m = importlib.import_module(n); (h, wide_), (g, phone_) = m.wide(), m.phone()
        page = page.replace(f"<!--{slot}-->", kit.svg(wide_, kit.W, h, m.LABEL, "w") + kit.svg(phone_, kit.P, g, m.LABEL, "n"))
for slot, f in SMALL.items():
    n, fn = f.split(".")
    if f"<!--{slot}-->" in page:
        m = importlib.import_module(n); w, h = SIZE.get(n, (300, 256)); page = page.replace(f"<!--{slot}-->", kit.svg(getattr(m, fn)(), w, h, m.LABELS[fn], "s"))
page = page.replace("<body>\n", "<body>\n" + kit.defs() + "\n")
open(here + "/public/art.css", "w").write("".join(open(f"{here}/figures/{q}").read() for q in ("style.css", "styleX.css") if os.path.exists(f"{here}/figures/{q}")))

# ---- references, numbered by first use
REFS = dict(
 title='Texas Department of Insurance. <a href="https://tdi.texas.gov/title/owners-policy.html">Owner’s title insurance policy</a>.',
 ammeba='N. Dufour et al. <a href="https://arxiv.org/abs/2405.11697">AMMeBa: a large-scale survey and dataset of media-based misinformation in-the-wild</a>. 2024.',
 bellingcat='Bellingcat. <a href="https://www.bellingcat.com/news/2023/12/08/images-of-syrian-civil-war-take-on-a-second-life-in-gaza-conflict/">Images of Syrian civil war take on a second life in Gaza conflict</a>. 2023.',
 tianjin='Full Fact. <a href="https://fullfact.org/online/china-explosion-video-ukraine/">Video of 2015 explosion in China being mislabelled as Ukraine</a>. 2022.',
 niseko='ViralPress. <a href="https://viralpress.com/174285/blizzard-hits-snowboarders-in-japan-as-heavy-storms-blanket-popular-ski-slopes">Blizzard hits snowboarders in Japan as heavy storms blanket popular ski slopes</a>. 2025. <a href="https://x.com/social_brains/status/2137070227980718158">Shared as Lake Tahoe</a> in December 2026.',
 dit='W. Peebles and S. Xie. <a href="https://arxiv.org/abs/2212.09748">Scalable diffusion models with transformers</a>. ICCV, 2023.',
 sora='OpenAI. <a href="https://openai.com/index/video-generation-models-as-world-simulators/">Video generation models as world simulators</a>. 2024.',
 causvid='T. Yin et al. <a href="https://arxiv.org/abs/2412.07772">From slow bidirectional to fast autoregressive video diffusion models</a>. 2024.',
 ltx='Y. HaCohen et al. <a href="https://arxiv.org/abs/2501.00103">LTX-Video: realtime video latent diffusion</a>. 2024.',
 shot='G. E. Healey and R. Kondepudy. <a href="https://doi.org/10.1109/34.276126">Radiometric CCD camera calibration and noise estimation</a>. <i>IEEE Transactions on Pattern Analysis and Machine Intelligence</i>, 1994.',
 valid='T. D. Do, S. Zelenty, M. Gonzalez-Franco and R. P. McMahan. <a href="https://doi.org/10.3389/frvir.2023.1248915">VALID: a perceptually validated Virtual Avatar Library for Inclusion and Diversity</a>. Frontiers in Virtual Reality, 2023. The avatars are under the <a href="avatar-license.txt">MIT license</a>.',
 gotcha='G. Mittal, C. Hegde and N. Memon. <a href="https://arxiv.org/abs/2210.06186">Gotcha: real-time video deepfake detection via challenge-response</a>. IEEE EuroS&amp;P, 2024.',
 challenges='<a href="https://arxiv.org/abs/2610.16417">Not all challenges are equal: evaluating interactive liveness detection against real-time face swaps</a>. 2026.',
 prnu='J. Lukáš, J. Fridrich and M. Goljan. Digital camera identification from sensor pattern noise. <i>IEEE Transactions on Information Forensics and Security</i>, 2006.',
 enf='C. Grigoras. Applications of ENF criterion in forensic audio, video, computer and telecommunication analysis. <i>Forensic Science International</i>, 2007.',
 amigo='A. Varshavsky, A. Scannell, A. LaMarca and E. de Lara. <a href="https://doi.org/10.1007/978-3-540-74853-3_15">Amigo: proximity-based authentication of mobile devices</a>. UbiComp, 2007.',
 warrants='A. D. Nichols. <a href="https://open.bu.edu/items/9fc7365d-c50d-4835-b8b6-f1095eb6d5f3">Truth warrants: a market-based approach to combat misinformation</a>. Boston University, 2025.',
 privacypass='A. Davidson, J. Iyengar and C. A. Wood. <a href="https://www.rfc-editor.org/rfc/rfc9576">The Privacy Pass architecture</a>. RFC 9576, June 2024.',
 bitmind='K. J. Miyachi and D. Uys. <a href="https://arxiv.org/abs/2607.13234">Continuously evolving deepfake detection</a>. 2026.',
 coalition='Coalition. <a href="https://www.coalitioninc.com/en-gb/announcements/uk-coalition-adds-deepfake-response-endorsement">Deepfake response endorsement</a>. December 2025.',
 luo='Z. Luo et al. <a href="https://arxiv.org/abs/2610.26681">From short clips to real-time streams: identity-aware supervision and context-efficient generation for video face swapping</a>. 2026.',
 nikon='Digital Camera World. <a href="https://www.digitalcameraworld.com/photography/photojournalism/nikon-revokes-all-c2pa-image-authenticity-certificates-after-major-vulnerability-exposed">Nikon revokes all C2PA image authenticity certificates after major vulnerability exposed</a>. 2025.',
 sony='D. Buchanan. <a href="https://www.da.vidbuchanan.co.uk/blog/sony-backdoor.html">Write-up on the Sony α7 IV</a>, December 2026. On what remains untested, see <a href="https://www.digitalcameraworld.com/tech/artificial-intelligence/a-hacker-used-ai-to-reveal-sonys-anti-ai-authenticity-certificate-could-the-entire-camera-industry-face-this-issue">Digital Camera World</a>.',
 pixel='D. Buchanan. <a href="https://www.da.vidbuchanan.co.uk/blog/android-c2pa.html">C2PA cameras do not survive contact with reality</a>. August 2026.',
 apple='Apple Security Engineering and Architecture. <a href="https://security.apple.com/blog/apple-reference-image/">Apple Reference Image</a>. September 2026.',
 ipt='Investigatory Powers Tribunal. <a href="https://investigatorypowerstribunal.org.uk/judgement/1-mr-vincent-kearney-2-british-broadcasting-corporation-v-1-chief-constable-of-the-police-service-of-northern-ireland-2-chief-constable-of-durham-constabulary-3-security-service-4-governme/">Apple Inc and others v Home Secretary</a>, [2026] UKIPTrib 9. On secrecy, <a href="https://www.legislation.gov.uk/ukpga/2016/25/section/255">Investigatory Powers Act 2016, s. 255(8)</a>.',
stanford='D. De Lorenzo, S. Lo and P. Enge. <a href="https://web.stanford.edu/group/scpnt/pnt/PNT09/presentation_slides/7_De%20Lorenzo_Secure_Civil_GNSS.pdf">A Secure Civil GNSS</a>. Stanford PNT Symposium, 2009.',
    psiaki='M. Psiaki et al. <a href="https://gps.mae.cornell.edu/psiaki_etal_ieee_taes_submission_dec2011.pdf">GPS Spoofing Detection via Dual-Receiver Correlation of Military Signals</a>. 2011.',
    sas='European GNSS Service Centre. <a href="https://www.gsc-europa.eu/node/7834">Galileo Signal Authentication Service underway</a>.',
    osnma='European Space Agency. <a href="https://gssc.esa.int/navipedia/index.php/Galileo_Open_Service_Navigation_Message_Authentication">Galileo Open Service Navigation Message Authentication</a>.',
 deng='M. Deng and R. Spangler. <a href="https://www.tdcommons.org/dpubs_series/3213/">Blockchain-based notarization for detection of forged multimedia content</a>. Technical Disclosure Commons, 2020.',
 about='Google. <a href="https://blog.google/products/search/about-this-image-google-search/">Get helpful context with About this image</a>. 2023.',
 facts='Google. <a href="https://blog.google/products/search/google-search-new-fact-checking-features/">3 new ways to check images and sources online</a>. 2023.',
 raise_='YouTube. <a href="https://blog.youtube/inside-youtube/the-four-rs-of-responsibility-raise-and-reduce/">The four Rs of responsibility, part 2: raising authoritative content and reducing borderline content and harmful misinformation</a>. 2019.',
 noise='P. F. Michael, Z. Hao, S. Belongie and A. Davis. <a href="https://arxiv.org/abs/2507.23002">Noise-coded illumination for forensic and photometric video analysis</a>. <i>ACM Transactions on Graphics</i>, 2025.')
order = list(dict.fromkeys(re.findall(r"\[@(\w+)\]", page)))
assert set(order) <= set(REFS), set(order) - set(REFS)
page = re.sub(r'<a class="ref">\[@(\w+)\]', lambda m: f'<a class="ref" href="#r{order.index(m[1]) + 1}">[{order.index(m[1]) + 1}]', page)
assert "[@" not in page, "a reference without its link"
page = page.replace("<!--REFS-->", "\n" + "\n".join(f'<li id="r{i + 1}">{REFS[k]}</li>' for i, k in enumerate(order)) + "\n")

# ---- the code: set REPO to its address once anyone can open it
REPO = "https://github.com/jaamesd/alethes"
page = page.replace("<!--CODE-->", f'<a href="{REPO}">Source code</a>' if REPO else "")
assert "<!--" not in page
open(here + "/public/index.html", "w").write(page)
subprocess.run(["rsvg-convert", "-w", "180", here + "/logo.svg", "-o", here + "/public/icon.png"], check=True)
