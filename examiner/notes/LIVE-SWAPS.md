# Live face swaps

Can somebody film themselves, swap in another face while filming, and hash the result in time? Tested on 28 December 2026 with
public models, on five of our recordings (R1 to R5) of one person by one iPhone 16.

## Time does not stop it

One face a frame on a MacBook Pro (M5 Max), ONNX Runtime with Core ML on the GPU, median and 95th percentile of 90 frames, in ms:

| Model | Works at | 1080 × 1920 | 720 × 1280 | 480 × 853 | of it the model |
|---|---|---|---|---|---|
| inswapper | 128 × 128 | 13 (14) | 13 (13) | 13 (13) | 8 |
| SimSwap | 256 × 256 | 16 (16) | 15 (16) | 16 (16) | 10 |
| HyperSwap 1a | 256 × 256 | 25 (30) | 27 (32) | 24 (28) | 19 |

The rest is finding the face (4 ms) and putting it back (1 ms). A lower resolution gains nothing, because the models always
work at 128 or 256 pixels. This is processing only: getting pictures from a camera into the program and out again comes on top and
was not measured. The five recordings are dated to 83 to 112 ms (median), and vary by more than a swap takes.

Whole frames made anew are another matter: public systems that do that work on several frames at a time and say 250 ms and more.
We have not run any.

## What gave it away, and what did not

A swap follows the real face, so it keeps what we ask of a face: it moves with the phone, has the shape of a head, and takes the
screen's colours, because the network carries the light over. Before this test the examiner called all six swaps it was
given "live", at 78 to 89 %. All six were made from one recording.

What it cannot carry over is what the camera leaves in every picture: a faint pattern of its own (`CAMNOISE.md`). The network
makes the face's pixels anew. Each recording was swapped with each model and encoded twice, at the film's own rate and at eight
times that; a control was only encoded:

| Ten films each | Noise on the face, share of what is due: front | back | Face without it: front | back | The noise says |
|---|---|---|---|---|---|
| Only encoded again | 0.69 to 2.03 | 0.62 to 0.97 | 0 % | 0 to 2 % | confirmed: 10 |
| inswapper | 0.03 to 0.41 | 0.00 to 0.10 | 0 to 83 % | 77 to 100 % | suspect: 10 |
| SimSwap | −0.01 to 0.22 | 0.08 to 0.19 | 46 to 89 % | 45 to 100 % | suspect: 10 |
| HyperSwap | 0.30 to 1.39 | 0.28 to 0.53 | 0 to 7 % | 0 to 27 % | suspect: 1, not live: 9 |

So the noise may now speak against a recording:

- missing from a quarter of the face or more, or less than 0.15 of what is due on the whole of it: **suspect**;
- missing from 5 %, or at the back less than 0.55 of what is due: **not live**, with the reason;
- not to be told: a note says that a face put in while filming is not excluded.

The 0.55 was set in earlier work, before any of these swaps existed. The quarter was chosen after seeing the first eight films, six swaps
and two controls of one recording, so the 40 are not an independent test of it.

The table is the noise check alone. The whole examination was run again on the five recordings and on those eight films: the
recordings and the controls came out as before, four of the six swaps are suspect and two, both HyperSwap, are not live.

## Limits

- The check had seen this phone before. A film is never compared with its own recording, only with others by the same phone, the
  other four among them. How much noise is due at the back, where most is decided, was fitted on exactly these five,
  so new recordings may fit it less well.
- One person, one phone model, one room's worth of light. Nobody else's recordings have been tried.
- HyperSwap lets some of the noise through, up to 0.53 of what is due where 0.55 is the limit. A better model may pass.
- A phone's first recording has nothing to compare with, so the check is silent there.
- The back camera decides most of it. A recording in which only the front camera sees the face is judged with less certainty:
  in front, HyperSwap and real faces overlap.
- Somebody who has enough of a camera's pictures can learn its pattern and add it to a fake. We have not tried that.
- The swaps were made from finished films, not live from the sensor, so they were encoded once more than a real one would be.

The swapped face was a computer-generated one of nobody. The program that makes the fakes is not in the repository.
