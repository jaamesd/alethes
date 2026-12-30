"""People, hands, devices and rooms, cut in ink the way D cuts them. kit.py imports this file at its end; figures only import kit.
Every drawing is a list of cuts on two inks: i ink, w paper, h hatching, f fine hatching, r paper hatching in ink, v wall lines, c cast shadow.
Light is a second plate: flat color printed over the finished ink drawing."""
import re
import math
import kit as K

def _f(v): return K.f(round(v, 2))
_KIND = dict(i="p-i", w="p-w", h="p-h", f="p-f", r="p-r", v="p-v", c="p-c", t="p-t", e="p-w", g="p-g", o="p-o")
def cuts(l): return "".join(f'<path class="{_KIND[k]}" d="{d}"/>' for k, d in l)
def _small(l):
    """the same block cut for a small print: no fine hatching, wider lines"""
    return [({"h": "H", "r": "R", "v": "V", "c": "C", "o": "O"}.get(k, k), d) for k, d in l if k != "f"]
_KIND.update(O="p-o2", H="p-h2", R="p-r2", V="p-v2", C="p-c2")

"""D's portrait, from the front. Eyes at (91, 123) and (152, 121), chin at y 236, shoulders from -73 to 318."""
_COAT = [
    ('i', 'M53 234L66 225 84 218 168 216 198 228 207 243 285 272Q310 281 318 305L356 463H-105L-73 321Q-65 289 -39 278L30 254Z'),
    ('w', 'M69 236Q98 267 137 261Q163 260 193 236L175 318 142 415 88 348Z'),
    ('h', 'M73 242Q119 302 189 248L185 277Q111 317 76 264Z'),
    ('i', 'M76 237Q117 289 187 241L184 253Q121 304 76 247Z'),
    ('w', 'M21 265L53 237 73 226 80 258 148 417 61 299 83 295 81 292ZM210 244L186 221 169 260 143 413 199 290 181 285Z'),
    ('i', 'M31 264L66 236 74 258 124 371 66 301 96 297ZM203 246L188 235 175 263 151 382 196 293 174 289Z'),
    ('h', 'M69 222Q76 252 116 269L97 269 89 277 74 261ZM54 296L89 299 138 402ZM205 247L181 287 197 279Z'),
    ('r', 'M-41 285L24 265 51 308 8 294 -8 342ZM212 255L288 280 245 285 210 315Z'),
    ('w', 'M-46 294Q-18 327 -24 397L-29 351ZM-43 302L-17 337 -30 313ZM282 289Q250 306 243 359L257 321ZM273 310L258 356 262 323ZM36 320L77 348 60 343ZM37 330L73 354 49 341ZM234 320L202 344 222 323Z'),
]
_EYES = [
    ('w', 'M74 124Q88 112 106 126Q90 134 74 124ZM137 124Q154 108 173 119Q158 131 137 124Z'),
    ('i', 'M72 123L79 121Q93 111 107 126Q91 118 82 124L86 127ZM136 124Q148 106 169 116L177 114 171 120 165 123 166 119Q151 115 136 124Z'),
    ('i', 'M78 126Q91 132 103 127Q93 134 78 126ZM139 125Q153 128 165 123Q154 131 139 125ZM77 118Q92 108 104 120Q91 111 77 118ZM139 117Q150 107 164 111Q150 108 139 117ZM88 135L104 131Q99 135 88 135ZM143 132L167 128Q156 135 143 132Z'),
    ('i', 'M85.9 122.7a5.1 5.1 0 1 0 10.2 0a5.1 5.1 0 1 0 -10.2 0ZM146.9 120.5a5.1 5.1 0 1 0 10.2 0a5.1 5.1 0 1 0 -10.2 0Z'),
    ('w', 'M91.0 121.6a1.5 1.5 0 1 0 3.0 0a1.5 1.5 0 1 0 -3.0 0ZM152.0 119.3a1.5 1.5 0 1 0 3.0 0a1.5 1.5 0 1 0 -3.0 0Z'),
]
_HEAD = [
    ('w', 'M75 159L75 197 67 237Q77 269 124 270Q162 270 189 238L178 218 176 153Z'),
    ('h', 'M76 167L74 205 68 239 104 265 128 271 162 255 177 208 179 165Z'),
    ('i', 'M78 184L92 223 115 245 142 246 158 234Q162 226 177 220L175 168ZM78 188L73 202 68 228 59 238 74 235Z'),
    ('w', 'M147 258Q170 238 176 205L179 220 185 235Z'),
    ('i', 'M176 179L175 218 188 240 194 236 181 217Z'),
    ('i', 'M54 136Q38 115 32 137Q28 155 43 174Q49 184 61 174L67 190Q72 202 96 222L109 232Q117 238 133 235Q143 234 151 226L185 192Q193 180 196 170Q209 177 216 152Q226 116 204 120L195 129 203 70 161 38 73 44 44 84Z'),
    ('w', 'M56 143Q43 122 36 136Q32 150 43 166Q47 176 56 171L59 166ZM193 145Q207 119 214 126Q223 137 211 157Q205 169 195 166Z'),
    ('i', 'M50 143Q40 132 38 148Q43 140 45 147L44 154Q51 151 52 161L55 156ZM201 136Q213 123 214 139Q208 132 206 142L208 150Q201 148 200 159L196 156Z'),
    ('w', 'M55 98L66 70Q103 79 133 60L162 53Q177 69 189 72L195 112 193 139 188 167 180 185Q171 200 145 223Q138 230 128 231L115 230Q108 228 96 217L73 194 64 174 61 149Z'),
    ('h', 'M52 99L65 64 139 51 168 39 197 75 196 143 190 176 176 197 143 227 130 231 150 207 153 193 173 170 163 153 176 136 183 123 167 97 164 69 151 60 124 71 72 82 64 117 59 158Z'),
    ('i', 'M180 73L188 124 182 144 174 155 183 150 176 174 148 209 166 198 183 183 194 154 200 108 195 73ZM66 150L74 181 89 205 72 191 62 163Z'),
    ('f', 'M61 127L67 138 83 151 73 170 68 167ZM78 170L89 193 96 200 83 178ZM95 210L115 221 134 220 142 213 134 230 118 233Z'),
    ('h', 'M66 111Q84 98 104 113L116 115 111 133 102 120 76 123ZM131 113L144 101 174 104 184 116 166 117 139 123 132 140 125 119Z'),
    ('i', 'M65 112Q75 99 90 99L107 102 113 108 106 110 90 106 78 107ZM131 107L137 101 161 97Q175 97 183 109L171 105 157 104 138 109Z'),
    ('i', 'M72 108L79 101 90 99 80 103ZM132 105L144 99 167 97 149 100Z'),
    ('eyes', ''),
    ('f', 'M145 133L169 129 157 139 142 135ZM83 131L102 134 99 138 87 137Z'),
    ('h', 'M125 111L134 123 130 136 140 157 132 164 116 165 126 154 121 132Z'),
    ('i', 'M121 127L125 149 130 156 123 157 129 161 136 157 129 143ZM109 148Q102 158 110 163Q105 157 109 148ZM112 160Q116 158 120 162L126 163 136 158Q143 158 142 162L136 161 124 167 118 164 111 164Z'),
    ('f', 'M116 165L130 166 132 178 121 177Z'),
    ('i', 'M122 167L123 176 120 176ZM143 157L153 175 152 169Z'),
    ('i', 'M96 186L105 184Q113 180 119 180L124 182 130 179Q136 179 145 183L151 183 146 186 130 188 117 188 104 187 98 189Z'),
    ('w', 'M110 185L119 184 125 185 131 184 141 185 128 186Z'),
    ('f', 'M105 187L117 191 141 187 134 195 115 194Z'),
    ('i', 'M111 194Q123 198 137 192L131 198 121 199ZM143 190L146 187 142 195Z'),
    ('h', 'M113 196L137 195 129 203 117 201Z'),
    ('i', 'M145 144L149 142 146 146ZM89 146L92 145 90 148Z'),
    ('i', 'M47 138Q34 126 36 107Q25 96 30 84Q21 74 30 60Q27 42 43 42Q40 26 57 26Q63 10 79 15Q89 0 111 8Q128 -5 143 6Q167 2 173 17Q190 12 196 33Q211 37 210 56Q223 63 215 82Q224 99 213 109L207 126 197 136 192 151 189 128 185 105Q185 95 178 87Q186 76 170 70L159 59Q143 71 120 66Q102 81 85 71Q65 83 58 108L59 146Z'),
    ('i', 'M27 79Q14 62 34 52Q21 61 27 79ZM79 15Q95 -3 112 5Q92 3 84 18ZM179 20Q202 13 203 44Q199 24 179 20ZM36 109L46 135 38 129ZM212 98Q214 120 204 123Z'),
    ('w', 'M45 49Q50 24 81 32Q61 31 45 49ZM68 26Q83 10 108 24Q86 17 68 26ZM94 17Q119 4 136 17Q114 10 94 17ZM104 39Q137 9 158 34Q137 17 104 39ZM40 84Q45 59 70 54Q53 61 40 84ZM55 58Q75 34 108 43Q75 41 55 58ZM69 60Q83 48 99 50L84 53ZM81 67Q105 70 129 45Q106 74 81 67ZM113 59Q137 27 159 50Q136 32 113 59ZM160 31Q185 25 193 53Q182 32 160 31ZM166 46Q181 43 186 62Q179 49 166 46ZM188 73Q204 86 193 105Q199 87 188 73ZM201 58Q214 71 204 83Q209 69 201 58ZM33 79Q29 61 46 57Q33 63 33 79Z'),
    ('i', 'M61 68Q64 83 80 88Q62 85 61 68ZM78 66Q98 81 115 71Q88 88 78 66ZM150 57Q173 87 179 69L158 53Z'),
    ('w', 'M42 86Q40 64 57 55Q39 63 42 86ZM55 86Q56 66 78 63Q59 68 55 86ZM69 44Q77 34 102 34L81 38ZM145 20Q162 17 168 27Q160 20 145 20ZM136 56Q150 41 160 57Q152 46 136 56ZM187 42Q202 46 204 65Q197 47 187 42ZM67 25L78 18 86 17ZM185 70Q202 74 202 99Q200 75 185 70Z'),
    ('r', 'M34 84Q53 86 44 117L36 109ZM169 58Q187 70 183 86L176 73ZM205 98L214 93 210 109 196 125ZM61 44Q68 36 88 34Z'),
    ('i', 'M44 94Q25 89 26 112Q19 95 37 90ZM80 71Q107 98 130 61L111 72Q97 82 80 71ZM53 108Q49 74 75 70Q53 77 53 108ZM136 59Q153 50 162 76Q159 50 136 59ZM50 54Q30 32 60 18Q26 30 50 54Z'),
]
"""D's portrait from the side, facing right; the hand that holds a phone, on edge and from the front"""
_PROFILE = [
    ('i', 'M46 141L146 171 132 219 136 255 201 322H-6L2 250 38 225Z'),
    ('w', 'M49 148L142 178 128 222 130 250 150 294 43 253Z'),
    ('h', 'M51 169L138 201 129 229 131 265 109 248 90 211 91 252 57 233Z'),
    ('i', 'M76 168Q91 204 130 247L128 221 157 205ZM58 197L75 240 64 224Z'),
    ('i', 'M52 109L97 40 167 34 200 65Q208 88 204 106L200 117Q203 133 221 151Q227 158 218 161L204 165 204 173Q211 181 204 185L200 187Q209 194 202 198L198 201Q207 225 188 231Q177 236 150 225L103 202Q87 193 80 177Z'),
    ('w', 'M70 114L119 60 181 48 198 72Q204 93 201 103L196 116Q198 135 219 154Q224 159 201 162L197 166 201 174 204 180 195 184 201 194 194 200 196 210Q200 236 166 226L116 207 96 194 86 171 72 160Z'),
    ('h', 'M85 108L124 37 196 55 201 90 180 65 157 79 139 104 129 137 119 150 131 165 118 189 139 202 175 221 105 204 87 177Z'),
    ('i', 'M91 158L98 187Q101 198 137 212L113 195 103 168ZM103 143L114 138 121 157 125 131 133 125 124 97 115 104Z'),
    ('f', 'M161 104L197 110 195 124 190 117 172 120 151 137ZM175 137L190 132 185 141 171 146ZM188 156L199 165 201 173 191 179 183 170ZM148 203L168 214 194 218 190 227 169 227Z'),
    ('i', 'M154 115Q170 102 192 103L199 106 195 113 180 110ZM165 123Q177 112 192 118Q179 115 165 123ZM166 128Q180 118 196 120L199 117 197 124 193 125 197 130 190 130Q183 135 169 132L183 130 189 126 181 125Z'),
    ('i', 'M189 123Q185 133 192 130L193 124ZM171 138L187 134 182 138ZM193 134L206 153 198 150Z'),
    ('i', 'M183 153Q175 165 189 165Q179 161 183 153ZM186 161Q189 157 196 161L205 161 199 166 195 166ZM176 163L185 179 180 166ZM177 186L191 180Q200 174 205 180L205 183 184 186ZM180 188L199 187 202 191 190 191ZM186 198L201 196 196 201Z'),
    ('h', 'M184 189L203 190 201 195 185 195Z'),
    ('i', 'M158 145L162 143 161 147Z'),
    ('i', 'M45 185Q30 172 27 152Q15 142 14 119Q2 105 9 81Q3 61 22 56Q19 40 36 35Q37 19 58 21Q65 4 85 11Q104 -4 121 8Q137 0 159 10Q175 5 188 20Q207 19 211 35Q228 51 207 69Q199 84 178 77L169 72Q153 84 133 75L126 94Q128 110 112 117L112 144 104 154 94 136 72 148 80 183 53 169Z'),
    ('w', 'M14 98Q13 77 52 67Q23 78 14 98ZM26 65Q37 32 82 38Q43 38 26 65ZM48 38Q55 19 90 24Q59 24 48 38ZM79 30Q104 8 137 26Q107 13 79 30ZM71 57Q101 20 146 49Q102 27 71 57ZM105 52Q140 53 162 69Q143 51 105 52ZM128 13Q157 10 169 36Q153 18 128 13ZM165 19Q192 21 192 46Q185 24 165 19ZM177 42Q209 54 208 34Q217 59 177 42ZM158 47Q191 72 209 54Q193 78 158 47ZM105 65Q152 77 143 61Q147 82 105 65ZM111 76Q101 100 67 98Q104 105 111 76ZM73 75Q49 79 41 112Q44 81 73 75ZM24 128Q54 138 62 158Q46 135 24 128Z'),
    ('i', 'M153 69Q164 93 192 79Q171 97 153 69ZM198 30Q224 25 221 55Q231 24 198 30ZM99 99Q142 110 135 71Q146 112 99 99Z'),
    ('w', 'M104 151Q91 115 74 126Q58 140 82 169Q93 182 103 168Z'),
    ('i', 'M75 143Q72 124 90 136L99 154Q93 146 88 154L93 163 84 159 84 145 89 144Q80 131 75 143Z'),
    ('i', 'M-10 259L33 210 51 203 134 251 137 263Q174 294 183 337L213 459H-5Z'),
    ('w', 'M42 214L131 254 160 296 115 266 134 292 81 257 37 241Z'),
    ('i', 'M47 221L122 256 148 285 107 260 122 279 85 257 41 236Z'),
    ('r', 'M58 249L105 270 157 341 99 297 55 289Z'),
    ('w', 'M24 290Q74 240 120 317Q75 252 24 290ZM132 308L157 373 145 322ZM121 320L131 383 129 346Z'),
]
_SIDE = [
    ('i', 'M155 293L162 262Q156 241 164 218L174 185Q180 179 185 193L184 217 193 205Q207 200 211 208Q215 212 211 219Q218 222 214 232Q219 238 214 243Q218 253 211 259Q209 270 194 283L190 306Z'),
    ('w', 'M159 291L166 263Q159 244 167 219L176 188Q185 181 179 222L196 206 207 207 211 213 208 220 212 223 212 231 209 233 213 238 211 242 208 244Q218 254 202 261Q197 277 190 279L187 298Z'),
    ('h', 'M167 258L174 234 179 240 195 250 207 252 200 266 186 283 168 268Z'),
    ('i', 'M175 193Q176 190 180 191L181 198 175 201 173 200 179 197 179 192ZM165 232L170 221 181 220 175 225ZM168 238L175 232 180 232 175 235ZM176 246Q174 258 189 273L176 264Z'),
    ('i', 'M204 217L217 220 210 220ZM201 232L214 233 210 235ZM203 243L215 244 206 246Z'),
    ('i', 'M202 201Q183 201 176 209Q167 215 176 222Q164 232 174 237Q168 248 181 250Q181 260 197 258L203 249Q210 243 206 235Q212 227 206 220Q213 206 202 201Z'),
    ('w', 'M202 204Q179 205 174 216Q174 222 185 218L199 214 205 218Q209 209 202 204ZM202 219Q175 221 172 230Q174 238 188 231L201 230 205 232Q208 223 202 219ZM201 233Q174 234 176 244Q178 248 188 244L199 244 203 246Q207 238 201 233ZM198 247Q181 246 184 253Q186 257 195 255Z'),
    ('i', 'M176 218L180 212 187 211 180 214ZM175 232L179 226 185 225 179 228ZM179 243L183 238 188 238 184 239ZM193 208L197 210 195 213ZM194 224L199 226 197 228Z'),
    ('f', 'M189 237L208 234 204 246 198 243 192 245ZM186 250L201 247 195 257 187 256Z'),
    ('i', 'M58 432L130 314 144 307 153 276 197 290 191 326 178 347 176 432Z'),
    ('w', 'M152 280L192 293 189 296ZM147 303L189 315 182 316ZM136 320L163 336 148 330Z'),
]
_HOLD = [
    ('i', 'M181 314L171 285 181 251 229 237Q241 228 244 207Q255 199 260 212Q264 220 258 235L263 280Q262 296 248 312L256 340 199 352Z'),
    ('w', 'M181 297L228 244 246 213Q258 199 258 220L253 236 260 276Q259 295 244 311L251 334 204 347Z'),
    ('h', 'M189 299L249 240 243 267 258 270 253 282 244 311 251 345 208 347Z'),
    ('i', 'M245 252Q250 266 254 269L245 265ZM240 279L231 299 248 285ZM251 221L254 209 255 218Z'),
    ('i', 'M162 212Q149 215 151 237Q143 245 151 256Q148 270 159 275Q159 286 174 292Q192 294 184 280Q193 270 186 264Q193 255 181 247Q188 238 177 231L165 225Z'),
    ('w', 'M161 219Q154 221 154 234L175 246Q186 248 179 238L164 228ZM154 239Q144 249 162 255L181 264Q189 263 183 254L164 243ZM154 256Q151 267 163 271L181 278Q189 278 184 269L167 262ZM163 274Q165 284 178 288Q187 291 182 283Z'),
    ('f', 'M154 220L163 226 166 239 154 234ZM154 239L168 245 169 257 152 250ZM155 259L165 264 173 275 155 267Z'),
    ('i', 'M168 239L174 237 180 242 173 239ZM174 256L180 254 184 260 180 256ZM176 270L181 271 184 275 180 272Z'),
    ('i', 'M187 331L257 308 266 332 276 338 284 380H182L190 365Z'),
    ('w', 'M191 333L255 312 253 315ZM197 359L264 337 258 342Z'),
]
def _person(): return _COAT + _headcuts()
def _headcuts(eyes=None, head=None):
    return [c for k, d in (head or _HEAD) for c in ((eyes or _EYES) if k == "eyes" else [(k, d)])]
_SIL = ["M54 136Q38 115 32 137Q28 155 43 174Q49 184 61 174L67 190 72 202 68 228 53 234 30 254-39 278Q-65 289-73 321L-105 463H356L318 305Q310 281 285 272L207 243 188 230 178 214 185 192Q193 180 196 170Q209 177 216 152Q226 116 204 120L195 60H50Z",
        "M47 138Q34 126 36 107Q25 96 30 84Q21 74 30 60Q27 42 43 42Q40 26 57 26Q63 10 79 15Q89 0 111 8Q128-5 143 6Q167 2 173 17Q190 12 196 33Q211 37 210 56Q223 63 215 82Q224 99 213 109L207 126 197 136Z"]
_SIL.append(_COAT[4][1])                                    # the collar stands out behind the neck
def patterns():
    """the hatchings; once per page"""
    def one(i, w, d, color, deg, sw):
        return f'<pattern id="k-{i}" width="{w}" height="{w}" patternUnits="userSpaceOnUse"{f""" patternTransform="rotate({deg})" """ if deg else " "}><path class="p-l{color}" stroke-width="{sw}" d="M{d} -1V{w+1}"/></pattern>'
    return K._def("k-hatches", lambda: "".join(one(*a) for a in (
        ("h", 4, 2, "i", 32, 1.1), ("f", 3, 1, "i", 32, .7), ("r", 4, 2, "w", 32, .85), ("v", 5, 2, "i", 0, .85), ("c", 4, 2, "i", -32, 1.3),
        ("h2", 8, 4, "i", 32, 2.4), ("r2", 9, 4, "w", 32, 2), ("v2", 11, 4, "i", 0, 1.8), ("c2", 9, 4, "i", -32, 3)))
        + "".join(f'<pattern id="k-{n}-{c}" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate({-32 if c == "sun" else 32})"><path style="stroke:{_hue(c)}" fill="none" stroke-width="{w}" d="M2 -1V5"/></pattern>' for n, w in (("g1", 2.8), ("g2", 1.3)) for c in ("sky", "sun", "leaf", "teal", "lime")))
def _use(i, x=0, y=0, k=1, more=""):
    t = (f"translate({_f(x)} {_f(y)})" if x or y else "") + (f" scale({round(k, 4)})" if k != 1 else "")
    return f'<use href="#{i}"' + (f' transform="{t.strip()}"' if t else "") + f"{more}/>"
def _thing(i, l, small=False):
    """a block of cuts, stored once under its name"""
    patterns(); i = f"k-{i}{'-s' if small else ''}"
    return K._def(i, lambda: f'<g id="{i}">{cuts(_small(l) if small else l)}</g>')
def _sil():
    return K._def("k-sil", lambda: '<clipPath id="k-silc">' + "".join(f'<path d="{d}"/>' for d in _SIL) + '</clipPath><g id="k-sil">' + "".join(f'<path d="{d}"/>' for d in _SIL) + "</g>")

SCENE_H = .875                                              # height of a scene for its width
_ROOM = [("w", "M0 0H320V280H0Z"), ("v", "M0 0H14V127H0ZM83 0H122V217H83ZM0 127H83V217H0ZM281 0H320V217H281Z"), ("i", "M14 0H19V122H77V0H83V127H14ZM19 40H77V45H19ZM281 0H284V217H281ZM291 0H292V217H291Z"),
         ("h", "M0 227H320V280H0Z"), ("w", "M0 217H320V227H0Z"), ("i", "M0 215H320V219H0ZM0 223H320V225H0Z")]
def _shadowless(i, shape, x, y, k, w, h):
    """a mask that cuts the person's shadow out of the light on the wall"""
    return K._def(i, lambda: f'<mask id="{i}" maskUnits="userSpaceOnUse" x="0" y="0" width="{w}" height="{h}"><path fill="#fff" d="M0 0H{w}V{h}H0Z"/>{_use(shape, x, y, k, ' fill="#000"')}</mask>')
def _scene(code, small, lit_from):
    i = f"k-sc-{code}{'-s' if small else ''}{'-r' if lit_from == 'right' else ''}"; sx = 131 if lit_from == "left" else 97
    def make():
        coat, head, room = _thing("coat", _COAT, small), _thing("head", _headcuts(), small), _thing("room", _ROOM, small); l = K.cells(code); _sil(); k = 320 / K.GRID[0]
        o = _use(room) + _use("k-sil", sx, 27, .78, f' class="p-c{"2" if small else ""}"') + f'<g class="p-wall" mask="url(#{_shadowless("k-m-scene" + lit_from[0], "k-sil", sx, 27, .78, 320, 280)})">{_use(l, 0, 0, k)}</g>'
        o += f'<g transform="translate(114 18) scale(.78)" class="p-plate">{_use(coat)}{_use(head)}<g clip-path="url(#k-silc)" class="p-wash">{_use(l, -114/.78 - 8, -18/.78 + 6, k/.78)}</g></g>'
        return f'<g id="{i}" class="p-plate">{o}</g>'
    return K._def(i, make)
def scene(x, y, w, code, T=10, shift=0, lit_from="left"):
    """the room and the person lit by the pattern of code; top left at x, y, w wide and .875 w high.
    Any width: under 120 it takes the block cut for small prints. code may be a list, shown in turn (T seconds for all, first one without animation).
    lit_from: "left" or "right", the side the projector stands on; the shadow falls to the other."""
    codes = [code] if isinstance(code, str) else code; b = [_use(_scene(c, w < 120, lit_from), 0, 0, w / 320) for c in codes]
    return f'<g transform="translate({_f(x)} {_f(y)})" clip-path="url(#{K.clip(w, w * SCENE_H)})">{b[0] if len(b) == 1 else K.swap(b, T, 0, shift)}</g>'

# ---- devices: plain housings, lens at x, y ---------------------------------------------------------
_TURN = dict(r=0, d=90, l=180, u=270)
_BODY = dict(
    projector=("M-62 -17Q-62 -20 -59 -20H-11Q-8 -20 -8 -17V-13H-3Q0 -13 0 -10V10Q0 13 -3 13H-8V17Q-8 20 -11 20H-59Q-62 20 -62 17Z", "M-55 -11H-34M-55 -5.5H-34M-55 0H-34M-55 5.5H-34M-55 11H-34M-8 -13V13M-4 -13V13", ""),
    camera=("M-62 -17Q-62 -20 -59 -20H-25Q-22 -20 -22 -17V-12H-14V-15Q-14 -18 -11 -18H-3Q0 -18 0 -15V15Q0 18 -3 18H-11Q-14 18 -14 15V12H-22V17Q-22 20 -25 20H-59Q-62 20 -62 17Z", "M-18 -12V12M-14 -12V12M-5 -18V18M-56 13H-28", "M-50 -10H-34V2H-50Z"))
_BODY["camera-top"] = ("M-54 -27Q-54 -30 -51 -30H-27Q-24 -30 -24 -27V-15H-20V-17Q-20 -18 -19 -18H-3Q0 -18 0 -15V15Q0 18 -3 18H-19Q-20 18 -20 17V15H-24V18L-20 20V27Q-20 30 -23 30H-51Q-54 30 -54 27Z", "M-22 -15V15M-15 -18V18M-5 -18V18M-49 -24V4", "M-46 14H-32V24H-46Z")
def _device(n, x, y, way, k, lit, tilt=0):
    if n == "camera" and way in "ud": n = "camera-top"
    i = f"k-{n}{'-p' if lit else ''}"; a, l, w = _BODY[n]; q = "p" if lit else "g"
    K._def(i, lambda: f'<g id="{i}"><path class="p-{q}ink" d="{a}"/><path class="p-{q}cut" d="{l}"/>' + (f'<path class="p-{q}pap" d="{w}"/>' if w else "") + "</g>")
    r = _TURN[way] if way != "l" else 0; t = f"translate({_f(x)} {_f(y)})" + (f" scale({-k} {k})" if way == "l" else f" scale({k})" if k != 1 else "") + (f" rotate({r - tilt})" if r or tilt else "")
    return f'<use href="#{i}" transform="{t}"/>'
def projector(x, y, way="r", k=1, lit=False):
    """tip of the lens at x, y; faces r, l, u, d; 62 long, 40 across. lit=True inside a picture, where ink stays ink in the dark"""
    return _device("projector", x, y, way, k, lit)
def camera(x, y, way="r", k=1, lit=False, tilt=0):
    """like projector; from the side, but from above when it faces up or down (54 long, 60 across); tilt: degrees that its lens is raised"""
    return _device("camera", x, y, way, k, lit, tilt)

# ---- hands ------------------------------------------------------------------------------------------
"""A finger is its joints: (x, y, half width) from the root to the tip. _Finger turns them into D's cuts: a heavy ink edge, more of it on
the side away from the light, paper inside, hatching along the shaded side and a wedge at every joint.
A hand stands on its wrist at 0, 0, fingers up, 200 high: a right hand, palm to the viewer, so its thumb points right."""
def _spline(p, n=4):
    """the joints with n steps between them, passing through every one"""
    q = [tuple(2 * a - b for a, b in zip(p[0], p[1]))] + p + [tuple(2 * a - b for a, b in zip(p[-1], p[-2]))]; o = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i-1:i+3]
        for j in range(n):
            t = j / n; o.append(tuple(.5 * (2*B + (C-A)*t + (2*A-5*B+4*C-D)*t*t + (3*B-A-3*C+D)*t**3) for A, B, C, D in zip(a, b, c, d)))
    return o + [p[-1]]
def _n(v): return K.f(round(v, 1))
def _smooth(p, closed=True):
    """an outline through the middles of a polygon's sides"""
    m = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(p, p[1:] + p[:1])]
    return f"M{_n(m[-1][0])} {_n(m[-1][1])}" + "".join(f"Q{_n(a[0])} {_n(a[1])} {_n(b[0])} {_n(b[1])}" for a, b in zip(p, m)) + "Z"
def _poly(p): return "M" + "L".join(f"{_n(x)} {_n(y)}" for x, y in p) + "Z"
SHADE = (.86, .5)                                           # the way the light goes: from the upper left
class _Finger:
    def __init__(s, joints, tip=.8, round_=False):
        s.round = round_; s.j = joints; s.c = _spline(joints); s.tip = tip; s.nr = []
        for i, (x, y, r) in enumerate(s.c):
            a, b = s.c[max(i-1, 0)], s.c[min(i+1, len(s.c)-1)]; q = math.hypot(b[0]-a[0], b[1]-a[1]) or 1; s.nr.append((-(b[1]-a[1]) / q, (b[0]-a[0]) / q))
        s.side = 1 if sum(n[0] * SHADE[0] + n[1] * SHADE[1] for n in s.nr) > 0 else -1
    def edge(s, g=0, dx=0, dy=0):
        """the outline, grown by g and moved"""
        L = [(x + n[0]*(r+g) + dx, y + n[1]*(r+g) + dy) for (x, y, r), n in zip(s.c, s.nr)]; Q = [(x - n[0]*(r+g) + dx, y - n[1]*(r+g) + dy) for (x, y, r), n in zip(s.c, s.nr)]
        (x, y, r), (nx, ny) = s.c[-1], s.nr[-1]; ux, uy = ny, -nx; r += g; h = r * s.tip
        cap = [(x + nx*r*.82 + ux*h*.75 + dx, y + ny*r*.82 + uy*h*.75 + dy), (x + nx*r*.3 + ux*h*1.12 + dx, y + ny*r*.3 + uy*h*1.12 + dy), (x - nx*r*.3 + ux*h*1.12 + dx, y - ny*r*.3 + uy*h*1.12 + dy), (x - nx*r*.82 + ux*h*.75 + dx, y - ny*r*.82 + uy*h*.75 + dy)]
        if not s.round: return L + cap + Q[::-1]
        (x, y, r), (nx, ny) = s.c[0], s.nr[0]; ux, uy, r = -ny, nx, r + g                   # a folded finger's knuckle is round too
        return L + cap + Q[::-1] + [(x + nx*r*a + ux*r*h + dx, y + ny*r*a + uy*r*h + dy) for a, h in ((-.8, .62), (-.25, .92), (.35, .92), (.85, .55))]
    def at(s, t, across=0):
        """a point: t in joints from the root (1.5 = halfway between the second and third), across from -1 (lit edge) to 1 (shaded edge)"""
        i = min(int(t * 4), len(s.c) - 1); k = min(t * 4 - i, 1) if i < len(s.c) - 1 else 0; a, b = s.c[i], s.c[min(i+1, len(s.c)-1)]; n = s.nr[i]
        x, y, r = (p + (q - p) * k for p, q in zip(a, b)); return x + n[0]*r*across*s.side, y + n[1]*r*across*s.side
    def shade(s, a=0, z=None, w=.95):
        """hatching along the shaded edge, from joint a to joint z, coming to a point"""
        z = len(s.j) - 1 if z is None else z; n = 7; T = [a + (z - a) * i / n for i in range(n + 1)]
        return ("h", _poly([s.at(t, 1) for t in T] + [s.at(t, 1 - w * (.55 + .45 * math.sin(math.pi * (.15 + .8 * i / n)))) for i, t in reversed(list(enumerate(T)))]))
    def crease(s, t, a=1, z=-.45, h=.16, bow=.1):
        """a wedge across joint t, from the edge a, running out at z"""
        p, q, m, k = s.at(t, a), s.at(t, z), s.at(t + bow, (a + z) / 2), s.at(t + bow + h, (a + z) / 2)
        return f"M{_n(p[0])} {_n(p[1])}Q{_n(m[0])} {_n(m[1])} {_n(q[0])} {_n(q[1])}Q{_n(k[0])} {_n(k[1])} {_n(s.at(t+h, a)[0])} {_n(s.at(t+h, a)[1])}Z"
    def cuts(s, creases=(1, 2), hat=(0, None, .95), more="", ink=2.6):
        o = [("i", _smooth(s.edge(ink, .9, .6))), ("w", _smooth(s.edge()))]
        if hat: o.append(s.shade(*hat))
        d = "".join(s.crease(t) + s.crease(t + .02, -1, -.55, .1) for t in creases) + more
        return o + ([("i", d)] if d else [])
def _straight(x, y, l, r, deg, bend=0):
    """a stretched finger seen from the palm: root, two joints, tip; l long"""
    o = [(x, y, r)]; a = math.radians(deg)
    for q, k in ((.2, 1.0), (.21, .93), (.17, .97), (.17, .87), (.13, .88)):
        x += math.sin(a) * l * q; y -= math.cos(a) * l * q; o.append((x, y, r * k)); a += math.radians(bend)
    return _Finger(o, .95)

def _grown(P, g=2.6, dx=.9, dy=.6):
    """a polygon pushed out by g"""
    o = []
    for i, (x, y) in enumerate(P):
        a, b = P[i-1], P[(i+1) % len(P)]; q = math.hypot(b[0]-a[0], b[1]-a[1]) or 1; o.append((x + (b[1]-a[1])/q*g + dx, y - (b[0]-a[0])/q*g + dy))
    return o
_ROOT = dict(index=(30, -100, 76, 11.2, 7), middle=(6, -106, 86, 11.6, 0), ring=(-17.5, -102, 78, 11, -6), little=(-39, -90, 60, 9.4, -15))
_PALM = [(-27, 16), (-28, -4), (-37, -24), (-46, -48), (-50, -76), (-49, -92), (-39, -99), (-28, -103), (-17, -109), (-6, -110), (6, -113), (18, -110), (30, -108), (41, -101), (43.5, -88), (42, -72), (44, -56), (44, -38), (36, -18), (28, -2), (27, 16)]
def _raised(up):
    """a raised right hand, palm to the viewer; up: the stretched fingers of index, middle, ring, little. The others are folded and the thumb lies across them"""
    full = len(up) == 4; line, paper, late, halo = [], [], [], []
    for n in ("little", "ring", "middle", "index"):
        if n in up:
            x, y, l, r, d = _ROOT[n]; d = d if full else dict(index=8, middle=-6)[n] if len(up) == 2 else 3
            g = _straight(x, y + 8, l + 8, r, d); a, b, *c = g.cuts((.62, 1.85, 3.3), (.4, 5, .9)); line.append(a); halo.append(("e", _smooth(g.edge(5.4, .9, .6)))); paper.append(b); late += c
    if full:
        t = _Finger([(18, -26, 17), (38, -42, 16.5), (54, -60, 13), (66, -78, 12), (74, -94, 11.2), (79, -106, 9.4)], .95)
        a, b, *c = t.cuts((3,), (1.4, 5, .8)); line.append(a); halo.append(("e", _smooth(t.edge(5.4, .9, .6)))); paper.append(b); late += c
    o = halo + [("e", _smooth(_grown(_PALM, 5.4)))] + line + [("i", _smooth(_grown(_PALM)))] + paper + [("w", _smooth(_PALM))] + late
    # heel of the hand in shade, the ball of the thumb, the lines of the palm
    if full:
        o += [("h", "M27 14L27 0 34 -16 26 -22 18 -12 8 -6 4 14ZM42 -88L43 -72 38 -58 30 -66 34 -80Z"),
              ("i", "M-2 -10Q-6 -42 14 -62Q26 -73 42 -72Q28 -69 18 -59Q-1 -40 -2 -10ZM-47 -74Q-30 -67 -8 -72Q9 -77 15 -91Q12 -75 -6 -69Q-30 -62 -47 -74ZM-38 -45Q-16 -47 4 -58Q18 -67 41 -70Q18 -63 6 -55.500Q-14 -44 -38 -45Z"),
              ("i", "M-24 2Q0 9 26 2Q0 13 -24 2Z")]
        return o
    fold = dict(little=[(-40.5, -95, 8.8), (-40, -88, 9.6), (-37, -74, 9.4), (-34, -62, 8.6), (-32, -55, 7)], ring=[(-20.5, -107, 10.2), (-20, -99, 11.2), (-17, -84, 11), (-14, -70, 10), (-12, -62, 8)], middle=[(3.5, -112, 10.6), (4, -104, 11.6), (5, -87, 11.3), (6, -72, 10.4), (7, -63, 8)])
    for n in ("middle", "ring", "little"):
        if n in up: continue
        g = _Finger(fold[n], .8, True); o += g.cuts((2.2,), (.2, 4, .8))
    # the thumb across the folded fingers, growing out of its ball
    t = _Finger([(17, -8, 11.5), (32, -30, 14.5), (37, -53, 13), (22, -65, 11.8), (4, -69, 11), (-10, -71, 9)] if len(up) == 2 else [(17, -8, 11.5), (33, -30, 14.5), (39, -54, 13), (25, -66, 11.8), (8, -71, 11), (-6, -73, 9)], .95)
    a, b, *c = t.cuts((3,), (1, 5, .75)); d = 0 if len(up) == 2 else 4
    o += [a, b, ("w", "M0 -6Q14 -24 22 -48L36 -52 40 -30 27.500 -4 27 8 2 8Z")] + c
    o += [("i", f"M{-5+d} {-79-d*.4}Q{-17+d} {-80-d*.4} {-18+d} {-71-d*.4}Q{-17+d} {-65-d*.4} {-7+d} {-66-d*.4}L{-6+d} {-67.500-d*.4}Q{-14+d} {-67-d*.4} {-15.500+d} {-71-d*.4}Q{-14+d} {-77.500-d*.4} {-5+d} {-77.500-d*.4}Z"),
          ("i", "M24 -53Q12 -40 9 -16Q17 -38 29 -50ZM-37 -56Q-24 -48 -12 -56L20 -52Q0 -51 -16 -43Q-32 -42 -37 -56Z"),
          ("h", "M27 14L27 0 33 -14 22 -20 10 -12 -8 -8 -20 -14 -16 14Z"), ("i", "M-24 2Q0 9 26 2Q0 13 -24 2ZM-44 -44Q-34 -35 -22 -35Q-36 -29 -44 -44Z")]
    return o
def _back():
    """the same hand from behind, laid flat: fingers up, close together, thumb to the left; for the hand over the mouth"""
    root = dict(index=(-29, -98, 78, 11.4, -3), middle=(-6, -104, 87, 11.8, -.5), ring=(17, -100, 80, 11.4, 1.5), little=(38, -87, 62, 9.8, 4)); o, paper, late = [], [], []
    P = [(-27, 16), (-28, -4), (-37, -20), (-42, -40), (-42, -72), (-42, -88), (-39, -100), (-28, -106), (-6, -111), (18, -108), (33, -100), (47, -91), (50, -76), (47, -48), (38, -24), (29, -4), (28, 16)]
    t = _Finger([(-14, -20, 16), (-38, -36, 15), (-55, -54, 12.6), (-64, -70, 12), (-71, -85, 11), (-75, -95, 9.4)], .95)
    for n in ("little", "ring", "middle", "index"):
        x, y, l, r, d = root[n]; g = _straight(x, y + 8, l + 8, r, d); a, b, *c = g.cuts((), (.8, 5, .8)); o.append(a); paper.append(b); late += c
        # knuckle folds and the nail
        q = lambda t, a: " ".join(_n(v) for v in g.at(t, a))
        late.append(("i", "".join(f"M{q(t, .62)}Q{q(t+b, .05)} {q(t, -.6)}Q{q(t+b*1.8, .05)} {q(t, .62)}Z" for t, b in ((1.7, .3), (2.2, -.26), (3.5, .2))) + f"M{q(4.2, .66)}Q{q(4.05, 0)} {q(4.2, -.62)}L{q(4.95, -.55)}L{q(4.3, -.42)}Q{q(4.2, 0)} {q(4.35, .5)}L{q(4.95, .6)}Z"))
    a, b, *c = t.cuts((), (1, 4.6, .8)); q = lambda u, a: " ".join(_n(v) for v in t.at(u, a))
    o = [a] + o + [("i", _smooth(_grown(P)))] + [b] + paper + [("w", _smooth(P))] + c + late
    for (x, y) in ((-28, -92), (-5, -97), (18, -94), (38, -82)): o.append(("i", f"M{x+9} {y+3}Q{x+7} {y-7} {x-3} {y-8}Q{x+4} {y-3} {x+4} {y+5}Z"))
    return o + [("i", f"M{q(3.1, .6)}Q{q(3.35, 0)} {q(3.1, -.6)}Q{q(3.55, 0)} {q(3.1, .6)}ZM{q(4.2, .66)}Q{q(4.05, 0)} {q(4.2, -.62)}L{q(4.95, -.5)}L{q(4.35, -.42)}Q{q(4.2, 0)} {q(4.35, .5)}L{q(4.95, .6)}Z"),
                ("i", "M-22 -78L-15 -44 -18 -56ZM0 -82L2 -46 -2 -60ZM21 -78L16 -46 17 -60ZM-41 -80Q-34 -64 -36 -52L-42 -60Z"), ("h", "M28 14L28 -4 38 -24 47 -48 50 -76 40 -66 34 -40 22 -20 4 -8 -10 14Z")]

# ---- the person, doing something ---------------------------------------------------------------------
"""In the units of the portrait. Every act is one drawing with its light in it; the two colors come from --u and --l where it is used."""
def _move(d, fn):
    """absolute path data (M L Q C H V Z) with every point moved by fn"""
    o, c, x, y = [], "", 0, 0; t = re.findall(r"[A-Za-z]|-?\d*\.?\d+", d); i = 0
    while i < len(t):
        if t[i].isalpha(): c = t[i]; i += 1; o.append(c if c not in "HV" else "L")
        if c in "Zz": continue
        if c == "H": x = float(t[i]); i += 1
        elif c == "V": y = float(t[i]); i += 1
        else: x, y = float(t[i]), float(t[i+1]); i += 2
        q = fn(x, y); o.append(f"{_n(q[0])} {_n(q[1])}")
    return re.sub(r" ?([A-Z]) ?", r"\1", " ".join(o))
def _set(l, x, y, k=1, deg=0, flip=False):
    """a block of cuts put somewhere else, as path data, so that all its hatching keeps the drawing's grid"""
    a = math.radians(deg); c, s = math.cos(a) * k, math.sin(a) * k
    def fn(u, v): u = -u if flip else u; return x + u*c - v*s, y + u*s + v*c
    return [(q, _move(d, fn)) for q, d in l]
_TORSO = "M53 234L66 225 84 218 168 216 198 228 207 243 {} {}L30 254Z"
_L = ("H-105L-73 321Q-65 289 -39 278", "H-52L-46 392 -100 470H-190L-108 330Q-86 286 -39 278", "H-50L-56 376 -138 390Q-186 392 -194 346Q-196 312 -160 296Q-96 284 -39 278"); _R_ = ("285 272Q310 281 318 305L356 463", "283 278Q330 286 352 330L434 470H344L290 392 296 463")
def _coat(left=False, right=False):
    """the jacket; left, right: the upper arm on that side goes out to a raised hand"""
    c = list(_COAT); c[0] = ("i", _TORSO.format(_R_[right], _L[left]))
    if left or right: c[-1] = ("w", ("M-46 294Q-18 327 -24 397L-29 351ZM-43 302L-17 337 -30 313Z" if not left else "M-62 296Q-34 330 -38 384L-44 344ZM-50 300L-26 336 -40 316Z") + ("M282 289Q250 306 243 359L257 321ZM273 310L258 356 262 323Z" if not right else "M306 296Q278 330 282 384L288 344ZM294 300L270 336 284 316Z") + "M36 320L77 348 60 343ZM37 330L73 354 49 341ZM234 320L202 344 222 323Z")
    return c
"""The forearm in front of it: a sleeve with its cuff across the wrist at 0, 0, going down along +y"""
_SLEEVE = [("w", "M-39 1L39 1 44 60 60 150 66 236H-66L-58 150 -44 60Z"), ("i", "M-35 5L35 5 40 62 56 152 62 236H-62L-54 152 -40 62Z"), ("w", "M-34 21Q0 29 36 21L36 23.500Q0 32 -34 23.500ZM-30 44Q-42 100 -48 170Q-40 110 -24 70ZM-14 60Q-22 96 -22 128Q-14 98 -8 78ZM30 58Q12 74 -4 76Q18 80 31 66ZM36 96Q14 118 -8 122Q18 124 37 106Z"),
           ("r", "M-34 34L-6 36 -16 62 -26 110 -46 160 -40 90ZM10 130L42 112 46 168 30 200Z")]
_OVER = [("w", "M-24 201L-94 243 -166 283Q-202 306 -198 340Q-190 364 -160 354L-60 316 27 257Z"), ("i", "M-23 205L-92 247 -164 287Q-198 308 -194 340Q-188 360 -161 350L-62 312 22 255Z"),
         ("w", "M-37 214Q-14 236 6 267L4 269Q-18 240 -39 216ZM-88 252L-152 290Q-180 308 -178 332Q-168 306 -132 288ZM-62 248Q-54 276 -32 288Q-64 286 -70 252ZM-102 278Q-90 304 -66 312Q-102 316 -112 284ZM-168 316Q-150 312 -140 340Q-158 326 -168 316Z"),
         ("r", "M-44 222L-24 242 -60 256 -100 280 -140 298 -92 254ZM-20 264L2 264 -44 294 -72 310 -58 290Z")]
_ELBOW = [("w", "M-150 378Q-112 372 -84 344Q-98 378 -150 383ZM-58 334Q-38 352 -36 392Q-48 362 -64 342Z"), ("r", "M-140 362L-60 326 -14 296 6 314 -34 372 -62 354 -96 372Z")]
def _raise(hand, sleeve, clip):
    """a hand with its light, then the sleeve over its wrist"""
    lit = "".join(f'<path class="p-up" d="{d}"/>' for k, d in hand if k == "w")
    return cuts(hand[:-2]) + f'<g class="p-glow">{lit}</g>' + cuts(sleeve) + f'<g class="p-glow"><path class="p-up" d="{sleeve[1][1]}"/></g>'
def _arm(cut, hand, clip, flip=False):
    """a raised forearm with its hand, on the left of the picture (the person's right); cut: raised or back"""
    hand = hand + [("up", _HAND_LIGHT[cut][0]), ("low", _HAND_LIGHT[cut][1])]
    if cut == "back": return _raise(_set(hand, 0, 229, .9, 77), _OVER, clip)
    f = lambda l: [(k, _move(d, lambda x, y: (244 - x, y))) for k, d in l] if flip else l
    return _raise(f(_set(hand, -98, 252, .98, 3)), f(_set(_SLEEVE, -98, 246, 1, 20)), clip)
_CLOSED = [("w", "M71 124Q76 112 90 112Q104 113 109 126Q91 140 71 124ZM134 123Q142 109 156 109Q170 110 175 119Q157 137 134 123Z"),
           ("i", "M71 124Q90 141 109 126Q101 131 104 134L98 132 97 137 92 134.500 88 138 85 134 79 136 80 131 74 131ZM134 123Q155 138 175 119Q170 124 172 128L166 127 165 132 159 130 155 134 151 130.500 146 132 146 128 139 129ZM76 119Q90 108 105 120Q91 112 76 119ZM138 117Q152 105 170 114Q153 109 138 117ZM86 142L104 138Q98 143 86 142ZM143 138L167 133Q156 141 143 138Z"),
           ("f", "M88 113Q104 113 108 125L98 130 96 119ZM154 109Q170 110 174 119L163 126 162 116Z")]
def _head_open():
    """the jaw dropped: everything below the lip moves down, up to 15"""
    lips = ("M96 186L", "M110 185L", "M105 187L", "M111 194Q", "M113 196L"); w = lambda x, y: (x, y + 15 * min(1, max(0, (y - 178) / 44)))
    o = [(k, d if i < 5 else _move(d, w)) if k != "eyes" else (k, d) for i, (k, d) in enumerate(_HEAD) if not d.startswith(lips)]
    i = [k for k, _ in o].index("eyes") + 4
    return o[:i] + [("i", "M97 188Q108 181 118 180L124 182 131 179Q142 180 151 185Q151 203 141 214Q133 221 124 221Q113 221 106 214Q97 204 97 188Z"), ("w", "M105 188Q124 183 144 187L142 193Q124 197 107 194ZM111 212Q117 203 125 206Q133 203 138 211Q132 218 124 218Q116 218 111 212Z"),
                     ("f", "M124 206Q133 203 138 211Q132 218 124 218Z"), ("w", "M104 216Q124 230 143 215Q135 226 124 226.500Q112 226 104 216Z"), ("h", "M112 228L136 227 130 234 118 233Z")] + o[i:]
"""A screen or a lamp is broad: it gives every surface that faces it one even color, more of it where the form turns to the source, none in
its own shadows. Two plates of the same color do that: _ALL what faces it, _NEAR what is nearest. Both end along the form, in D's hatching."""
_ALL = ("M-20 -30H250V240H-20Z", "M-130 190H380V480H-130Z")
_NEAR = ("M60 104L72 72 104 70 132 58 158 56 170 80 176 98 160 97 138 101 130 110 118 114 106 104 90 100 70 106ZM62 134L74 134 90 139 104 136 110 146 106 156 110 165 98 180 97 190 106 204 98 212 80 190 68 170ZM116 116L127 120 125 148 117 164 111 158 112 144ZM140 140L166 135 172 146 158 168 146 160ZM106 203L136 201 134 218 122 226 110 218Z",
         "M86 282L118 292 172 280 160 340 144 398Z")
_HAND_LIGHT = dict(raised=("M-120 -240H130V40H-120Z", "M-70 -200H100V-118L56 -98 40 -90 22 -96 4 -94 -18 -96 -44 -84 -60 -96ZM84 -112L74 -84 56 -50 34 -8 12 0 2 -22 14 -50 36 -62 60 -90ZM-54 -74L-30 -62 -26 -30 -20 0 -34 -20 -50 -48Z"),
                   back=("M-120 -240H130V40H-120Z", "M-80 -120L-56 -80 -30 -44 -18 -50 -30 -84 -44 -106 -40 -190H60V-90L40 -88 20 -98 -4 -102 -24 -94 -8 -60 -10 -20 -44 -24 -80 -80Z"))
def _light(all_, near): return f'<g class="p-glow"><path class="p-up" d="{all_}"/></g><g class="p-near"><path class="p-up" d="{near}"/></g>'
ACTS = ("rest", "one", "two", "five", "both", "cover", "mouth", "eyes")
def _act(act):
    """id of the person doing it, lit by two colors"""
    i = f"k-a-{act}"; right = act.endswith("-r"); act = act[:-2] if right else act
    def make():
        patterns(); _sil(); up = dict(one=["index"], two=["index", "middle"], five=list(_ROOT), both=list(_ROOT)).get(act)
        head = _head_open() if act == "mouth" else _HEAD; w = (lambda d: _move(d, lambda x, y: (x, y + 15 * min(1, max(0, (y - 178) / 44))))) if act == "mouth" else (lambda d: d)
        flips = () if not up else (False, True) if act == "both" else (right,)
        own = act in ("mouth", "eyes"); o = _use(_thing("coat", _COAT)) if not up and act != "cover" else cuts([("i", _TORSO.format(_R_[0], _L[2]))] + _COAT[1:-1] + [("w", _COAT[-1][1][_COAT[-1][1].index("M282"):])] + _ELBOW) if act == "cover" else cuts(_coat(False in flips, True in flips))
        if up or act == "cover":                                                           # the raised upper arms, which the usual outline doesn't hold
            d = _TORSO.format(_R_[0], _L[2]) if act == "cover" else _coat(False in flips, True in flips)[0][1]
            o += f'<clipPath id="{i}-arm"><path d="{d}"/></clipPath><g clip-path="url(#{i}-arm)" class="p-glow"><path class="p-up" d="M-260 240H30V254L-39 278Q-65 289 -73 321L-105 480H-260ZM500 240H207L285 272Q310 281 318 305L360 480H500Z"/></g>'
        o += (cuts(_headcuts(_CLOSED if act == "eyes" else None, head)) if own else _use(_thing("head", _headcuts()))) + f'<g clip-path="url(#k-silc)" class="p-mul">{_light(w(_ALL[0]) + _ALL[1], w(_NEAR[0]) + _NEAR[1])}</g>'
        g = "M108 187.500L128 186 118 193 108 191.500Z" if act == "mouth" else ""
        if act != "eyes": g += "M79 124L84 121 86 126ZM98 122L104 126 98 127ZM140 124L145 120 146 125ZM159 118L165 119 159 123Z"
        o += cuts([("w", g)] if g else [])
        for flip in flips:
            o += _arm("raised", _raised(up), f"{i}-{int(flip)}", flip)
        if act == "cover": o += _arm("back", _back(), f"{i}-0")
        return f'<g id="{i}" class="p-plate">{o}</g>'
    return K._def(i, make)
def _hue(c): return f"var(--{'p' if c in ('sun', 'teal', 'lime') else 'a'}-{c})"         # yellow as light keeps as much blue as the ink has, so it never tints it
def _tint(light): return f' style="--u:{_hue(light) if light else "none"}"'
def person(x, y, k, act="rest", light="leaf"):
    """the person, eyes at x, y, 1 unit = k; light: the one color that the screen in front of the person adds up to (sky, sun, leaf, or teal and lime between them), or None.
    acts: ACTS; one-r, two-r, five-r raise the other hand, on the right of the picture"""
    return f'<use href="#{_act(act)}" transform="translate({_f(x - 122 * k)} {_f(y - 122 * k)}) scale({round(k, 4)})"{_tint(light)}/>'

# ---- pictures ----------------------------------------------------------------------------------------
def picture(x, y, w, h, body):
    """a plate of its own: light paper in both color schemes, clipped, 3 round; body from its top left. Words on it: text(..., "print")"""
    patterns(); return f'<g transform="translate({_f(x)} {_f(y)})" clip-path="url(#{K.clip(w, h)})"><g class="p-plate p-print"><rect class="p-w" width="{_f(w)}" height="{_f(h)}"/>{body}</g></g>'
def ink(*l):
    """a few cuts drawn on the spot: ink(("i", "M0 0..."), ...)"""
    patterns(); return cuts(l)
def wall(w, h, floor=None, left=.13, right=.2):
    """the room of the portraits behind a person: wall lines at the edges, a window on the right, a sill if there is a floor"""
    a, b = round(w * left), round(w * (1 - right)); f = floor or h; m = round(f * .3)
    o = [("v", f"M0 0H{a-9}V{f}H0ZM{w-22} 0H{w}V{f*.62:.0f}H{w-22}Z"), ("i", f"M{a-9} 0H{a-5}V{f}H{a-9}ZM{b} 0H{b+3}V{f}H{b}ZM{b+8} 0H{b+13}V{f*.62:.0f}H{b+8}ZM{b+8} {m}H{w}V{m+4}H{b+8}ZM{b+4} {f*.62:.0f}H{w}V{f*.62+7:.0f}H{b+4}Z"), ("h", f"M{b+13} {f*.62+7:.0f}H{w}V{f*.62+30:.0f}L{b+13} {f*.62+60:.0f}Z")]
    if floor: o += [("h", f"M0 {f+9}H{w}V{h}H0Z"), ("i", f"M0 {f}H{w}V{f+4}H0ZM0 {f+7.5}H{w}V{f+9}H0Z")]
    return ink(*o)
def _outline(act):
    """ids of the clip and of the shape of a person doing something, for light and shadow"""
    i = f"k-o-{act}"; right = act.endswith("-r"); a = act[:-2] if right else act
    def make():
        up = dict(one=["index"], two=["index", "middle"], five=list(_ROOT)).get(a); q = list(_SIL)
        if up:
            m = (lambda d: _move(d, lambda x, y: (244 - x, y))) if right else (lambda d: d)
            q += [_coat(not right, right)[0][1], m(_set(_SLEEVE[1:2], -98, 246, 1, 20)[0][1])] + [m(d) for k, d in _set(_raised(up), -98, 252, .98, 3) if k == "w"]
        b = "".join(f'<path d="{d}"/>' for d in q); return f'<clipPath id="{i}c">{b}</clipPath><g id="{i}">{b}</g>'
    return K._def(i, make)
def lit(x, y, k, act, code, cell, ox=0, oy=0):
    """the person lit by a pattern: cells of that size, counted from the picture's corner, which is at ox, oy"""
    o, u = _outline(act), lambda v: (v - 0) / k
    return (f'<g transform="translate({_f(x - 122*k)} {_f(y - 122*k)}) scale({round(k, 4)})" class="p-plate">{_use(_act(act), more=chr(32) + "style=" + chr(34) + "--u:none" + chr(34))}'
            f'<g clip-path="url(#{o}c)" class="p-wash">{_use(K.cells(code), (ox - x)/k + 122 - 8, (oy - y)/k + 122 + 6, cell / k)}</g></g>')
def room(w, h, code, px, py, k, act="rest", floor=None, body="", right=.2, lit_from="left"):
    """a picture's inside: the room and the person in it, both lit by the pattern of code. body: things of the room that get the light too; lit_from: as for scene()"""
    sx, sy = px - 122*k + (17 if lit_from == "left" else -17), py - 122*k + 9; m = _shadowless(f"k-m-{act}{lit_from[0]}-{px}-{py}-{w}-{h}".replace(".", "_"), _outline(act), sx, sy, k, w, h)
    c = w / K.GRID[0]; return ink(("w", f"M0 0H{w}V{h}H0Z")) + wall(w, h, floor, right=right) + _use(_outline(act), sx, sy, k, ' class="p-c"') + body + f'<g class="p-wall" mask="url(#{m})">{_use(K.cells(code), 0, 0, c)}</g>' + lit(px, py, k, act, code, c)
def pin(pts, soft=False):
    """a leader inside a picture or on a device: ink with a paper edge, so that it stands clear of what it crosses, and a ring at the spot"""
    d = K._route(pts); x, y = pts[-1]
    return f'<path class="p-halo" d="{d}"/><path class="p-pin{" p-soft" if soft else ""}" d="{d}"/><circle class="p-ring{" p-soft" if soft else ""}" cx="{_f(x)}" cy="{_f(y)}" r="4"/>'
def num(x, y, n):
    """a numbered plate, 22 across, centred on x, y, for the key to a picture"""
    return f'<rect class="p-num" x="{_f(x-11)}" y="{_f(y-11)}" width="22" height="22" rx="{K.R}"/>' + K.text(x, y + 5, str(n), "print", "middle")

# ---- from the side, and phones -----------------------------------------------------------------------
_PLIGHT = ("M112 -10H250V100L240 240 178 246Q152 230 156 212Q166 196 158 180Q150 164 160 148Q168 132 160 116Q150 98 146 84Q136 62 112 -10ZM124 240L190 262 200 340 176 380 158 330 160 296 134 264Z",
           "M184 78L240 70 236 234 192 232Q178 220 186 206Q194 196 186 184Q176 170 186 156Q196 142 192 124Q184 104 184 78Z")
_PFADE = ("M146 84Q150 98 160 116Q168 132 160 148Q150 164 158 180Q166 196 156 212Q152 230 178 246L166 242Q140 230 145 212Q154 196 147 180Q139 164 149 148Q157 132 149 116Q140 98 136 84ZM134 264L160 296 158 330 176 380 162 372 147 330 149 298 122 262Z",
          "M136 84Q140 98 149 116Q157 132 149 148Q139 164 147 180Q154 196 145 212Q140 230 166 242L150 236Q128 226 133 210Q141 196 134 180Q126 164 136 148Q143 132 136 116Q128 100 126 84Z")
_CAPPED = [("i", "M45 185Q24 160 20 120L16 84 128 74 126 94Q128 110 112 117L112 144 104 154 94 136 72 148 80 183 53 169Z"), ("w", "M26 104Q30 134 46 154Q36 134 34 106ZM42 102Q44 126 56 140Q50 122 52 102ZM88 96Q90 110 102 116Q98 106 100 94Z"),
           ("i", "M8 92Q0 26 58 4Q116 -18 172 8Q206 26 208 66L258 74Q270 77 266 88Q262 96 246 95L190 92Q100 74 12 97Q8 97 8 92Z"), ("w", "M14 88Q8 32 60 10Q116 -11 168 14Q200 30 202 70L258 80Q262 82 258 88L192 86Q100 68 14 88Z"),
           ("h", "M14 88Q8 32 60 10Q42 34 44 62Q46 74 52 80ZM150 6Q198 22 202 70L176 72Q176 34 150 6ZM202 74L258 80 256 89 200 86Z"), ("i", "M100 -5Q136 20 138 72L134 72Q130 24 100 -5ZM12 84Q102 62 204 80L204 85Q102 68 12 90Z")]
def _grey(h):
    """short grey hair: the masses and cuts of the main person's, paper with ink cuts, cropped and higher on the forehead"""
    fn = lambda x, y: (x if x < 120 else 120 + (x - 120) * .68, y if y > 100 else 100 + (y - 100) * .88)
    mass, light, dark = (_move(d, fn) for _, d in _PROFILE[h:h+3])
    return [("w", "M101 142L114 136 121 158 126 131 135 125 126 95 113 104Z"), ("h", "M103 143L114 138 121 157 125 131 133 125 124 97 115 104Z"), ("g", mass), ("i", light), ("h", "M44 182Q30 168 28 150Q16 136 18 118Q8 104 14 84Q30 150 66 176L78 182 54 168ZM30 60Q26 46 40 42Q40 30 60 32Q84 14 110 20Q70 34 30 60Z")] + _PROFILE[h+3:h+5]
def profile(x, y, k, light=None, who=""):
    """the person from the side, facing right, eye at x, y; light: the one color that reaches the side facing right. who: "cap" or "grey", somebody else"""
    i = "k-profile" + who + ("" if light == "leaf" else f"-{light or 0}")
    def make():
        h = next(n for n, (q, d) in enumerate(_PROFILE) if d.startswith("M45 185"))
        body = _PROFILE if not who else _PROFILE[:h] + ((_CAPPED + _PROFILE[h+3:h+5] if who == "cap" else _grey(h)) + _PROFILE[h+5:])
        return f'<g id="{i}" class="p-plate">{cuts(body)}<path class="p-w" d="M190.500 124.500h1.600v1.400h-1.600z"/><clipPath id="{i}c">{"".join(f'<path d="{body[n][1]}"/>' for n in (4, h, len(body) - 5))}</clipPath><g clip-path="url(#{i}c)" class="p-mul p-lit">{_light(*_PLIGHT) + fall(light, *_PFADE) if light else ""}</g><path class="p-w" d="M190.300 123.800h2v2h-2z"/></g>'
    patterns(); K._def(i, make); return _use(i, x - 188 * k, y - 125 * k, k, _tint(light))
def _case(x, y, w, h): return f"M{x+3} {y}H{x+w-3}Q{x+w} {y} {x+w} {y+3}V{y+h-3}Q{x+w} {y+h} {x+w-3} {y+h}H{x+3}Q{x} {y+h} {x} {y+h-3}V{y+3}Q{x} {y} {x+3} {y}Z"
def phone_side(x, y, k, light=("sky", "sun"), hand=None, back=False):
    """a phone on edge in a hand that comes from the lower left; its screen looks right. x, y: the front camera; hand: the color that comes back onto the hand.
    back: the other way round, its screen toward the person, its back camera and flash to the right; x, y is that camera"""
    i = "k-phoneside" + ("-b" if back else "")
    def make():
        if back: return f'<g id="{i}">{cuts(_SIDE[:5] + [("i", _case(186, 130, 16, 134)), ("i", _case(199, 136, 8, 24)), ("w", _box(187.5, 138, 2.5, 118) + "M203 141H207V146H203ZM203 150H207V153H203Z")] + _SIDE[5:])}</g>'
        b = cuts(_SIDE[:5] + [("i", _case(186, 130, 16, 134) + _case(181, 136, 8, 22)), ("w", "M189.500 140H190.500V250H189.500Z")]) + '<path class="p-up" d="M198 138h4v60h-4z"/><path class="p-low" d="M198 198h4v58h-4z"/>'
        return f'<g id="{i}">{b}{cuts(_SIDE[5:])}<clipPath id="{i}c"><path d="{_SIDE[1][1]}"/><path d="{_SIDE[6][1]}"/></clipPath><g class="p-glow"><path clip-path="url(#{i}c)" class="p-u2" d="M190 196H230V270H196L190 258 194 244 186 232 194 218Z"/></g></g>'
    patterns(); K._def(i, make); return _use(i, x - 202 * k, y - 145 * k, k, f' style="--u:var(--a-{light[0]});--l:var(--a-{light[1]});--h:{_hue(hand) if hand else "none"}"')
def phone_held(x, y, k, light, code, mirror=False, hand=None):
    """a phone from its screen side, in a hand; top left of the phone at x, y, 78 k wide, 148 k high. code: the upper and the lower one. mirror: the codes as a mirror shows them"""
    i = "k-phonefront"
    def make():
        m = lambda l: [(q, _move(d, lambda u, v: (378 - .84 * u, v))) for q, d in l]; f = lambda l: [(q, _move(d, lambda u, v: (402 - u, v))) for q, d in l]
        b = cuts(f(_HOLD[:4])) + cuts([("i", _case(162, 164, 78, 148))]) + '<path class="p-up" d="M170 169H232Q235 169 235 172V238H167V172Q167 169 170 169Z"/><path class="p-low" d="M167 238H235V304Q235 307 232 307H170Q167 307 167 304Z"/>'
        return f'<g id="{i}">{b}{cuts([("i", "M197.500 175a3.500 3.500 0 1 0 7 0a3.500 3.500 0 1 0 -7 0Z")] + m(_HOLD[4:8]))}<clipPath id="{i}c"><path d="{f(_HOLD[1:2])[0][1]}"/><path d="{m(_HOLD[5:6])[0][1]}"/></clipPath><g clip-path="url(#{i}c)" class="p-glow"><path class="p-u2" d="M122 180H162V320H122ZM226 190H262V300H226ZM130 313H250V380H130Z"/></g>{cuts(_set(_SLEEVE, 184, 336, 1.0, -24))}<g class="p-glow"><path class="p-u2" d="{_set(_SLEEVE[1:2], 184, 336, 1.0, -24)[0][1]}"/></g></g>'
    patterns(); K._def(i, make); q = "".join(f'<g transform="translate({f"{x} {y}) scale(-1 1" if mirror else f"{x - 64} {y}"})">{K.qr(0, 0, 64, c, False)}</g>' for x, y, c in ((233, 174, code[0]), (233, 239, code[1])))
    return f'<g transform="translate({_f(x)} {_f(y)}) scale({round(k, 4)}) translate(-162 -164)">{_use(i, more=f""" style="--u:var(--a-{light[0]});--l:var(--a-{light[1]});--h:{hand or "none"}" """)}{q}</g>'
def shade(x, y, k, act="rest"):
    """the shadow a person throws on the wall right behind; draw it first, at the person's place moved away from the light"""
    return _use(_outline(act), x - 122 * k, y - 122 * k, k, ' class="p-c"')

# ---- things in pictures --------------------------------------------------------------------------------
def _box(x, y, w, h): return f"M{_f(x)} {_f(y)}H{_f(x+w)}V{_f(y+h)}H{_f(x)}Z"
def _ring(x, y, w, h, t): return _box(x, y, w, h) + f"M{_f(x+t)} {_f(y+t)}V{_f(y+h-t)}H{_f(x+w-t)}V{_f(y+t)}Z"
def _leaf(w, h, p=lambda u, v: (u, v)):
    """the one door: its leaf w x h with two panels and a handle, every point through p"""
    q = lambda x, y, a, b: "M" + "L".join(f"{_f(c)} {_f(d)}" for c, d in (p(x, y), p(x + a, y), p(x + a, y + b), p(x, y + b))) + "Z"
    ring = lambda x, y, a, b, t: [("i", q(x, y, a, b)), ("w", q(x + t, y + t, a - 2*t, b - 2*t))]
    o = [("i", q(0, 0, w, h)), ("w", q(1.8, 1.8, w - 3.6, h - 1.8))]
    for y, b in ((.08, .42), (.6, .32)): o += ring(w * .17, h * y, w * .6, h * b, 2) + [("h", q(w * .17 + 2, h * y + 2, w * .18, h * b - 4))]
    return o + [("i", q(w * .84, h * .53, w * .1, h * .022)), ("i", q(w * .84, h * .53, w * .04, h * .06))]
def door(x, y, w, h):
    """the door, closed, in its frame"""
    return ink(("i", _box(x, y, w, h)), ("w", _box(x + 5, y + 5, w - 10, h - 5))) + K.at(x + 8, y + 8, ink(*_leaf(w - 16, h - 8)))
def door_open(x, y, w, h, out=34):
    """the same door, open: its frame, wall lines inside, and the leaf swung out to the left on two hinges, the handle at its free edge; out wide"""
    p = lambda u, v: (x + 2 - u * out / (w - 16), y + 8 + v + (v / (h - 8) - .32) * .36 * u); hinge = lambda t: _box(x - 2, y + h * t, 8, 10)
    return ink(("i", _box(x, y, w, h)), ("w", _box(x + 5, y + 5, w - 10, h - 5)), ("v", _box(x + 9, y + 9, w - 18, h - 9)), ("i", _ring(x + 8, y + 8, w - 16, h + 8, 1.8)), *_leaf(w - 16, h - 8, p), ("i", hinge(.14)), ("i", hinge(.72)), ("w", _box(x - 2, y + h * .14 + 4.4, 8, 1.2) + _box(x - 2, y + h * .72 + 4.4, 8, 1.2)))
def parcel(x, y, w):
    """a taped box standing on y, its left bottom corner at x"""
    h, d = w * .72, w * .3
    return ink(("i", f"M{_f(x-2)} {_f(y+2)}V{_f(y-h-1)}L{_f(x+d)} {_f(y-h-d*.62)}H{_f(x+w+d+2)}V{_f(y-d*.62)}L{_f(x+w+1)} {_f(y+2)}Z"), ("w", _box(x, y - h, w, h) + f"M{_f(x+3)} {_f(y-h-2)}L{_f(x+d)} {_f(y-h-d*.62+2)}H{_f(x+w+d-3)}L{_f(x+w-1)} {_f(y-h-2)}Z"),
               ("w", f"M{_f(x+w+2)} {_f(y-h)}L{_f(x+w+d)} {_f(y-h-d*.62+3)}V{_f(y-d*.62)}L{_f(x+w+2)} {_f(y-1)}Z"), ("h", f"M{_f(x+w+2)} {_f(y-h)}L{_f(x+w+d)} {_f(y-h-d*.62+3)}V{_f(y-d*.62)}L{_f(x+w+2)} {_f(y-1)}Z"),
               ("i", f"M{_f(x+w*.42)} {_f(y-h)}h{_f(w*.16)}v{_f(h*.32)}l{_f(-w*.04)} -2 {_f(-w*.04)} 2 {_f(-w*.04)} -2 {_f(-w*.04)} 2ZM{_f(x+w*.42)} {_f(y-h-2)}L{_f(x+w*.42+d*.9)} {_f(y-h-d*.62+2)}h{_f(w*.16)}L{_f(x+w*.58)} {_f(y-h-2)}Z", ))
def fall(color, near, far=None):
    """light on a wall from a broad source: even where it is near, then color in lines that get thinner. near, far: outlines of the two zones"""
    return "".join(f'<path class="p-glowhatch" d="{q}" fill="url(#k-{n}-{color})"/>' for q, n in ((far, "g2"), (near, "g1")) if q)
def glow(color, d, near=""):
    """even light of one color on surfaces; near: where it is strongest"""
    return f'<g class="p-glow"><path d="{d}" style="fill:{_hue(color)}"/></g>' + (f'<g class="p-near"><path d="{near}" style="fill:{_hue(color)}"/></g>' if near else "")
def dark(*zones):
    """what a flash doesn't reach: hatching over the finished drawing; first zone the edge of the light, fine, second the rest"""
    return ink(*zip("fh", zones))
def video(x, y, w):
    """the driver's video: the door and the parcel in the light of the flash; .75 w high"""
    h = w * .75; k = w / 130
    b = ink(("w", "M0 0H130V98H0Z"), ("i", "M0 84H130V86.5H0Z")) + door(42, 6, 48, 79) + parcel(70, 94, 26) + dark("M22 98L20 50 34 20 66 10 98 18 116 46 118 98H110L108 50 94 26 66 18 40 28 28 52 30 98Z", "M0 0H130V98H118L116 46 98 18 66 10 34 20 20 50 22 98H0Z")
    return f'<g transform="translate({_f(x)} {_f(y)})" clip-path="url(#{K.clip(w, h)})"><g transform="scale({round(k, 4)})" class="p-plate">{b}</g></g>'
def monitor(x, y, w, h, foot=30, body=""):
    """a screen on a stand; body from the screen's top left, w - 12 by h - 12"""
    c = x + w / 2
    return ink(("i", _case(x, y, w, h) + _box(c - 7, y + h, 14, foot - 4) + _case(c - 28, y + h + foot - 6, 56, 6)), ("w", _box(c - 4, y + h + 2, 2, foot - 9) + _box(x + 6, y + 6, w - 12, h - 12))) + K.at(x + 6, y + 6, body)
def satellite(x, y):
    """body and two panels, 84 across, antenna down"""
    p = lambda a: "".join(_box(a + i * 9.4, y - 9 + j * 9.4, 8.2, 8.2) for i in range(3) for j in range(2))
    return ink(("i", p(x - 41) + p(x + 13.6) + _box(x - 13, y - 1, 26, 2) + _case(x - 8, y - 14, 16, 24) + f"M{x-7} {y+16}Q{x} {y+7} {x+7} {y+16}Z"), ("w", _box(x - 5, y - 10, 10, 2) + _box(x - 5, y - 6, 10, 2)))
def antenna(x, y, h=14):
    """a rod with a round tip, standing on y; its tip at y - h"""
    return ink(("i", _box(x - 1, y - h, 2, h)), ("i", f"M{x-3} {y-h}a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z"))
def mast(x, y, h=49):
    """a receiver with that antenna on a mast, its foot on y; the antenna's tip at y - h"""
    return antenna(x, y - h + 14) + ink(("i", _box(x - 1.5, y - h + 28, 3, h - 30)), ("i", _case(x - 11, y - h + 14, 22, 16)), ("w", _box(x - 6, y - h + 19, 12, 1.8) + _box(x - 6, y - h + 23, 12, 1.8)), ("i", _case(x - 14, y - 4, 28, 4)))
def beacon(x, y, h=70):
    """a small transmitter on a stand, its foot on y"""
    t = y - h
    return ink(("i", _box(x - 1.5, t + 24, 3, h - 26) + _case(x - 14, y - 4, 28, 4)), ("i", _case(x - 11, t, 22, 27)), ("i", _box(x - 1, t - 13, 2, 14)), ("i", f"M{x-3} {t-14}a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z"), ("w", _box(x - 6, t + 6, 12, 2) + _box(x - 6, t + 10, 12, 2) + _box(x - 6, t + 14, 12, 2)))
def lamp(x, y, h, color):
    """a table lamp with a colored bulb; its shade is lit from inside"""
    t = y - h
    return ink(("i", _box(x - 1.5, t + 30, 3, h - 32)), ("i", _case(x - 16, y - 5, 32, 5)), ("i", f"M{x-14} {t}H{x+14}L{x+25} {t+34}H{x-25}Z")) + f'<path d="M{x-11.5} {t+3}H{x+11.5}L{x+20.8} {t+31}H{x-20.8}Z" fill="var(--a-{color})"/>' + ink(("h", f"M{x+2} {t+3}H{x+11.5}L{x+20.8} {t+31}H{x+9}Z"))
def phone_stand(x, y, w, color, code):
    """a phone standing by itself, its screen in one color; 1.9 w high"""
    h = w * 1.9; return ink(("i", _case(x, y, w, h))) + f'<rect x="{_f(x+3.5)}" y="{_f(y+3.5)}" width="{_f(w-7)}" height="{_f(h-7)}" rx="2" fill="var(--a-{color})"/>' + ink(("i", f"M{_f(x+w/2-2)} {_f(y+8)}a2 2 0 1 0 4 0a2 2 0 1 0 -4 0Z")) + K.qr(x + w * .17, y + h * .3, w * .66, code)
def lectern_shape(x, y, w=60, h=50):
    a = w / 2; return f"M{_f(x-a)} {_f(y)}H{_f(x+a)}V{_f(y+w*.11)}H{_f(x+a*.86)}L{_f(x+a*.7)} {_f(y+h)}H{_f(x-a*.7)}L{_f(x-a*.86)} {_f(y+w*.11)}H{_f(x-a)}Z"
def lectern(x, y, w=60, h=50):
    """a speaker's stand from the front, with two microphones; its top centred on x, y, w wide there and narrower below, standing h below"""
    a, b, q = w / 2, y + w * .11, w / 60; mic = lambda d: f"M{_f(x+d*8*q)} {_f(y)}Q{_f(x+d*9*q)} {_f(y-7*q)} {_f(x+d*13*q)} {_f(y-10*q)}"; top = lambda d: f'<ellipse cx="{_f(x+d*15*q)}" cy="{_f(y-11.5*q)}" rx="{_f(4.4*q)}" ry="{_f(3*q)}" transform="rotate({-d*32} {_f(x+d*15*q)} {_f(y-11.5*q)})" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="1.5"/>'
    o = "".join(f'<path d="{mic(d)}" fill="none" stroke="var(--a-{c})" stroke-width="{_f(t*q)}"/>' for c, t in (("print", 5), ("pale", 2.2)) for d in (-1, 1)) + top(-1) + top(1)
    return o + f'<path d="{lectern_shape(x, y, w, h)}" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="2.4" stroke-linejoin="round"/>' + ink(("i", _box(x - a, b - 1, w, 2)), ("h", f"M{_f(x+a*.3)} {_f(b+1)}H{_f(x+a*.84)}L{_f(x+a*.69)} {_f(y+h-1)}H{_f(x+a*.25)}Z"))
def reporter(x, y, screen=""):
    """somebody seen from behind who films over their head with a phone; eyes would be at x, y. screen: what the phone shows, in a picture 44 x 25"""
    body = f"M{x-34} {y+60}Q{x-33} {y+30} {x-12} {y+24}L{x-11} {y+14}Q{x-19} {y+4} {x-17} {y-7}Q{x-14} {y-22} {x} {y-22}Q{x+14} {y-22} {x+17} {y-7}Q{x+19} {y+4} {x+11} {y+14}L{x+12} {y+24}Q{x+33} {y+30} {x+34} {y+60}Z"
    arm = lambda d: f"M{x+d*31} {y+44}Q{x+d*40} {y+2} {x+d*28} {y-32}"
    o = "".join(f'<path d="{arm(d)}" fill="none" stroke="var(--a-{c})" stroke-width="{t}" stroke-linecap="round"/>' for c, t in (("pale", 14), ("print", 10)) for d in (-1, 1))
    o += f'<path d="{body}" fill="var(--a-print)" stroke="var(--a-pale)" stroke-width="2.2"/><path d="M{x-9} {y-15}Q{x} {y-20} {x+9} {y-15}M{x-12} {y-7}Q{x} {y-13} {x+12} {y-7}M{x-12} {y+2}Q{x} {y-4} {x+12} {y+2}" fill="none" stroke="var(--a-pale)" stroke-width="1.1"/>'
    return o + f'<rect x="{x-27}" y="{y-59}" width="54" height="31" rx="4" fill="var(--a-print)" stroke="var(--a-pale)" stroke-width="2"/><rect x="{x-23}" y="{y-56}" width="46" height="25" rx="1.5" fill="var(--a-clear)"/>' + screen + "".join(f'<ellipse cx="{x+d*27}" cy="{y-37}" rx="4" ry="7" fill="var(--a-pale)" stroke="var(--a-print)" stroke-width="1.5"/>' for d in (-1, 1))
MIX = {frozenset(k.split()): v for k, v in (("sky sun", "leaf"), ("sky leaf", "teal"), ("sun leaf", "lime"))}
def lit_sides(x, y, k, left, right, top):
    """the person between a light on the left, one on the right and one above on the right. Where the first two meet they add up, and that color runs out in lines on both sides"""
    o = _outline("rest"); hat = lambda c, n, d: f'<path class="p-glowhatch" d="{d}" fill="url(#k-{n}-{c})"/>'; mix = MIX[frozenset((left, right))]
    L = [(92, -30), (104, 40), (98, 60), (108, 100), (112, 140), (104, 162), (108, 186), (104, 210), (112, 240), (100, 290), (116, 480)]; Q = [(150, -30), (152, 40), (150, 60), (154, 100), (148, 140), (152, 162), (146, 186), (144, 212), (152, 240), (146, 290), (144, 480)]
    strip = lambda p, a, b: _poly([(x + a, y) for x, y in p] + [(x + b, y) for x, y in reversed(p)])
    b = (glow(left, _poly([(-130, -30)] + L + [(-130, 480)])) + glow(mix, _poly(L + Q[::-1])) + glow(right, _poly(Q + [(400, 480), (400, -30)]))
         + hat(mix, "g1", strip(L, -9, 0)) + hat(mix, "g2", strip(L, -20, -9)) + hat(mix, "g1", strip(Q, 0, 9)) + hat(mix, "g2", strip(Q, 9, 20))
         + glow(top, "M120 -30H260V130H206L196 90 180 66 160 52 126 60Z"))
    return f'<g transform="translate({_f(x - 122*k)} {_f(y - 122*k)}) scale({round(k, 4)})" class="p-plate">{_use(_act("rest"), more=chr(32) + "style=" + chr(34) + "--u:none" + chr(34))}<g clip-path="url(#{o}c)" class="p-mul">{b}</g></g>'
def beam(*pts, color="sun"):
    """the projector's light in the air: a pale wedge between two thin edges"""
    d = "M" + "L".join(f"{_f(a)} {_f(b)}" for a, b in pts); return f'<path d="{d}Z" fill="var(--a-{color})" opacity=".32"/><path class="p-edge" d="M{_f(pts[1][0])} {_f(pts[1][1])}L{_f(pts[0][0])} {_f(pts[0][1])}L{_f(pts[-1][0])} {_f(pts[-1][1])}"/>'
def reflection(x, y, w, h, light, code, mix="leaf"):
    """what the mirror shows: the front camera's picture in phone.py (the person mirrored, the phone in the right hand, on the right), small and at a slant; x, y, w, h as for mirror()"""
    c, d = _thing("coat", _COAT, True), _thing("head", _headcuts(), True); _sil(); q = .27 / .61
    who = f'<g transform="translate({136 + 122 * .61:.2f} {84 - 122 * .61:.2f}) scale(-.61 .61)" class="p-plate"><path class="p-i" d="M-105 460H356V760H-105Z"/>{_use(c)}{_use(d)}<g clip-path="url(#k-silc)" class="p-mul" style="--u:{_hue(mix)}">{_light(_ALL[0] + _ALL[1], "M0 0Z")}</g></g>'
    K._def("k-glass", lambda: f'<clipPath id="k-glass"><path d="M{x+5} {y+13}L{x+w-5} {y-3}V{y+h+3}L{x+5} {y+h-13}Z"/></clipPath>'); return f'<g clip-path="url(#k-glass)"><g transform="translate({x+4} {y+58}) skewY(-17) scale(.6 1) translate(-33 0) scale({q:.4f})">{who}{phone_held(180, 114, .64, light, code, True, _hue(mix))}</g></g>'
def mirror(x, y, w, h, body=""):
    """a wall mirror seen at a slant: its near edge on the right is taller; body: what it shows"""
    q = lambda i, dy: f"M{x+i} {y+dy+i}L{x+w-i} {y-dy+i}V{y+h+dy-i}L{x+i} {y+h-dy-i}Z"
    return ink(("i", q(0, 9)), ("w", q(5, 8))) + body + ink(("i", f"M{x+9} {y+34}L{x+w-9} {y+8}V{y+13}ZM{x+9} {y+42}L{x+w-22} {y+25}V{y+27}ZM{x+12} {y+h-18}L{x+w-9} {y+h-34}V{y+h-29}ZM{x+18} {y+h-11}L{x+w-9} {y+h-22}V{y+h-20}Z"))
