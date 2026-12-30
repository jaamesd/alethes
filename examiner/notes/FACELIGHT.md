# What the light on a face proves

`checks/light/check.py` reads the screen's colours off the face without being told them, then compares them with the issued ones.

**The number.** Every change of colour is a fresh draw from eight. The score is
`log2 P(film | issued colours) / P(film | colours at random)`, over whole colour sequences, averaged over nine delays,
six brightnesses and "no light at all". Its mean over random colours is one, so a film made without knowing the colours
reaches S bits with a chance of at most 2^-S. A change gives at most 3 bits. A dark face gives 0, not a failure.

**Where it looks.** At each unbroken view of the face with the screen towards it. Nothing is compared across a pause in the film, a picture belongs to the
colour drawn last before it, and pictures from before the first draw teach nothing. A view with too little to go by is listed in `unread`; the others keep
their odds. `reads[].so_far_bits` is the score after each change and ends at the total. Without the screen's colour among the emitters it does not run.

**The light.** Skin answers this phone's screen in one way: its red, green and blue come back in the same camera channel
at about 0.63, 0.59 and 0.46, in every recording made so far. That response is fixed (`SKIN`); a recording only sets its
brightness. Before/after differences at each change take out room light, slow exposure and white balance.

| Clip (front camera, screen towards the face) | Changes | Right | Bits |
|---|---|---|---|
| R1, 0 to 5.9 s, 200 ms colours, two halves | 38 | 36 | 88 |
| R5, 0 to 9.6 s | 18 | 18 | 57 |
| R6, two stretches | 17 | 16 | 39 |
| R2, 0 to 10 s, two halves | 22 | 19 | 29 |
| R4, 0 to 4.8 s | 9 | 8 | 20 |
| R8, two stretches | 13 | 8 | 12 |

"Right" takes the colours around a change as issued. Read with no such help, R1 gets 20 of 38 and R5 18 of 18.
A face lit only by way of the mirror gives 0 bits: too weak.

**A colour that is strong but wrong.** Changing issued colours after the fact, 24 or more tries each:

| Wrong | R1 bits | R5 bits | a colour below -4: R1 | R5 |
|---|---|---|---|---|
| none | 88 | 56 | no | no |
| 1 | 79 | 35 | 62 % | 96 % |
| 2 | 66 | 19 | 96 % | 96 % |
| 4 | 45 | 6 | 100 % | 29 % |
| half | 1 | -8 | | |

A right colour scores about +3 and a wrong one -6 to -16 on a bright clip. Of 209 right colours in five recordings of 26 and 27 December one reached -4.5, the next -2.1.
A recording has up to 70 of them, so one limit for all would accuse a real one in five. It is -4 for ten changes and a bit lower each time their number doubles (server.py):
about -6 for forty. There one changed colour is noticed in 37 to 60 % of tries, two in 53 to 77 %; and each costs 7 to 14 bits of the whole.

**What it does not prove.** The odds are against a film made *before* the colours were known. A forger who sees each
colour and paints it onto a fake face in time gets them all right; only the time limits that. The limits here were set on
these same clips, all of one person with glasses and one phone; `SKIN` comes from R5 and R6, so other skin,
phones and make-up are untested.

**Tried and dropped.** Weighting nine zones of the face by the 3D shape's angle and distance to the screen: worse on
every clip but one than the plain mean of the skin, because it has more to learn from few changes. The room behind as a
reference for exposure: no gain once differences are used. Learning the response from each recording: false alarms on
clips with few changes.

## Why it never contradicts

Made-up honest people under a lamp or television at least as strong as the screen: 2 of 1,000 came out at -4 bits or below, one at -22.6, 62 cm from the phone with a television 2.6 times as strong. Without the television the same two reach 244 and 302. Among 900 under weaker lamps, none.
In return the rule "-4 bits or below contradicts" caught 2 of 277 faces lit by another recording's colours: with wrong colours, "no light from the screen" explains the film best. None of those faces is supported either way. So `server.light_signal` lets this light support or say nothing, and takes back a contradiction of the simpler test where this one could read the face.

## The LED on the face

`checks/led/check.py` reads the LED's four levels off the face the back camera films and scores them in the same way. The LED faces the user while the screen faces the mirror,
so it still speaks where the screen's light is too weak. From 10 bits on `server.judge` lets it tie the face to the phone, as the screen's light does.

Eleven phone recordings of 26 to 29 December, one person, one phone:

| Levels compared with the film | Tries | Bits |
|---|---|---|
| The recording's own | 11 | ten between 18.5 and 100.7, one at 3.1 |
| Those of the other recordings | 110 | 0.8 at most |
| Its own, 0.3 to 2.1 s off | 65 | 4.8 at most |
| Random | 1,650 | 7.0 at most |

A printed photo held behind the phone brightens as well, so the LED does not exclude one. The verdict says so wherever no other check has.

## The simpler test, where no face could be read

`checks.colour_evidence` says that the light changes on cue to other colours. It counted changes of brightness as well, so an honest film in flickering daylight was contradicted when it was too short, was interrupted or showed no face. Now at least a third of the changes, and three, must also be swaps (`TINT_SWAPS`): one colour rises while another falls. Sun and lamps take all colours up or down together, whatever they fall on; a screen that goes from one colour to the next does not.

Made-up films of 3 to 10 seconds, 150 of each kind, through different tone curves, half of the lights in step with the patterns:

| | Contradicted |
|---|---|
| One flickering light, still, five lights | 0 of 750 |
| The same while panning over other surfaces, or shaken over them | 0 of 600 |
| The same, bright enough to clip | 0 of 150 |
| Patterns of other colours, three strengths | 118 of 450 (127 before the rule) |

At a limit of a fifth, two of the shaken ones were still contradicted. Tried before it: that the jumps leave one line in colour; a pan to another surface does that too.
Not covered: a second screen or television that changes colour in step with the patterns.
