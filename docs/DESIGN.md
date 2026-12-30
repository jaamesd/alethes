# Design

What a viewer of a recording wants to know, in this order, and nothing else at the same size:

1. **When was this?** The proven time, and how tightly it is proven.
2. **What does it show?** Both cameras.
3. **How sure are we?** One number, and what is behind it.
4. **Why?** The evidence, for those who look further.

Findings, timeline and app use the same three groups, named for what they hold, not for what we
hope they show:

| Group | Findings | On the timeline |
| --- | --- | --- |
| **Time** | hashes, signatures and receipts | the chain behind this frame, uncertainty |
| **Agreement** | codes, codes in the glasses, colour, light, LED, motion, own reflection | every signal that has an expected and a measured side, drawn against each other |
| **Face** | the camera's own noise on the face; 3D shape; skin that moves as no rigid head does, listed only when seen | where the camera's noise pattern is found and where it is due but missing, over time and on the face; nothing where it cannot be told; skin motion when it counts; deepfake models |

Beside the two videos stands the scene rebuilt from them in 3D, room and person, seen from the video's own camera;
dragging looks from the side, letting go returns to the video. It shows that the footage holds together as one real
place with someone moving in it. No finding rests on it, and what was not filmed of the room is left empty; of the
person it is a model's guess, and marked as one.

A signal with nothing to compare it to does not get a row: eye openness, mouth and head turn went. One that does not beat
its control does not either: blinks and pulse went ([TRIED-SIGNALS.md](../examiner/notes/TRIED-SIGNALS.md)).

## Score

`confirmed / applicable`, as a whole percentage: every check that applied to the recording, the
hash chain included, and how many of them confirmed it. It counts checks; it is not a probability.
The chain does not count as confirmed where notaries were silent for too long. Whatever is not live stops at 99 %, and the line below says what is open.
"Proven to within" is said only of frames that show their own pattern (17 to 51 % of a mirror recording). The others are dated by the schedule: "within about".
A check that contradicts the recording replaces the number with **Looks fake** and the reason.
There is no "Live" and no "Not enough evidence".

## Web viewer: what was there, and what happens to it

| Was | Problem | Now |
| --- | --- | --- |
| "Live" at 44 px | says nothing about when; the same word on everything | the clock time of the frame on screen, running with the video, and "proven to within N ms" |
| Seven equal green sentences | no structure; checks that could not be made were hidden | three groups, unconfirmed findings in grey |
| Videos 90 px wide on a laptop | the timeline took the room | videos get the height first; the timeline is short enough to fit |
| One timeline with a zoom slider | the loop turns over in 33 ms, a recording lasts 20 s: one of them was always unreadable | the timeline always shows the whole recording |
| The loop, drawn turn by turn | every version was a fence of arrows that did not say what the uncertainty is made of | one chain for the frame on screen: randomness, pattern, frame, hash, signature, with the milliseconds of each hop |
| Horizontal scrolling, follow mode, "zoom in for more" | only there because of the zoom | gone |
| Three uncertainty bands | three rows of nearly the same shape, flat at full speed | one row, stacked from the same four hops in the same colours; each notary alone is in the hover text; the most variable hop, to show, lies on top so the others stay level |
| "Correct for drift" | 20 to 40 ms cannot be seen across a whole recording | gone; the drift is in the hover text |
| Lines drawn over two-tone colour bands | muddy, needs explaining | strips of colour: sent, on the face, in the mirror |
| "Codes shown" as a solid blue bar | 500 codes in one bar say nothing | a mark for each code read, red if wrong |
| Three detector rows with their own dashed limits | mostly empty, and 0.74 looks alarming when real clips score 0.85 | one row; each score relative to the highest any real clip got |
| Two-line row names with colour keys, repeated | noise | one key, beside Agreement: blue expected, orange measured; rows without an expected side are neutral |
| Coloured frame around the front video | unexplained | gone; the outline of the phone's screen stays, it shows what the examiner sees |
| Light/Dark button | the system has one | follows the system |
| "Phone recording, iPhone 16. Filmed on a phone." | says it three times | "iPhone 16" |

Colour: green, amber and red only for findings. Blue is expected and orange measured. The four hops have
a colour each, the same in the chain and in the uncertainty under it.

## App

| Was | Problem | Now |
| --- | --- | --- |
| Verdict as the headline of a recording | as above | time first, then the score |
| Fourteen green ticks with our internal names | nobody can act on them | one line when all hold; only failures are listed |
| Seven facts in a grid | trivia at reading size | one grey line |
| Gallery tiles: date, then a status word | "Live" on everything | time, then the score; a bar only while sending |
| Notary keys and tick counters in the server list | debugging output | address, reachable or not, round trip |
| Countdown, pull-up drawer | | gone; the gallery slides in from the left |
