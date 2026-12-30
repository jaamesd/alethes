from kit import *
LABELS = dict(photo="Four men beside a canal in 1937: Voroshilov, Molotov, Stalin and Nikolai Yezhov. In the altered version Yezhov is gone, and there is water where he stood.")
def photo():
    """the photo and its altered version on top of each other, so that only the man who was removed comes and goes"""
    return ('<image href="yezhov-1.jpg" width="840" height="696"/><image href="yezhov-2.jpg" width="840" height="696" opacity="0">'
            '<animate attributeName="opacity" values="0;0;1;1;0" keyTimes="0;.45;.5;.95;1" dur="5s" repeatCount="indefinite"/></image>')
def preview(): return svg(photo(), 840, 696, LABELS["photo"], "s"), 706
