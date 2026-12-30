# The head in 3D

`checks/head/check.py` asks one question: over all the views a camera had of the face, is it the shape of a head or of
a sheet? The picture of it in the viewer is `scene3d.py`'s and has no say here: see SCENE3D.md.

**The shape that counts is triangulated.** 400-odd face points, a known lens, and a *flat* starting guess;
camera pose and points are solved in turn. A shape and the same shape inside out look nearly alike from
afar, so it is solved again from the first answer turned inside out, and the answer that fits the views better
counts. Better is measured over all points, view by view: the middle error alone had picked an inside-out face
by a thousandth of a pixel and called a genuine head flat. Nothing in it is told
to look like a head. What is measured is
the depth left after the best second-order surface, which no flat or evenly bent sheet has, as a share of a
real head's.

**The learned model does not vote.** Depth Anything 3 (`depth_job.py`, DA3-LARGE-1.1, Apache-2.0) smooths
faces: on five of seven genuine recordings its depth showed no nose. Left to align the frames itself it locks
onto the room, so a head that turns while the phone moves comes out smeared, and with the room hidden its
camera poses are wrong.

## Limits and what they rest on

| Result | Needs |
| --- | --- |
| head | relief 0.60 or more, match 0.85, 10 views, a turn of 30 degrees; inside out it fits worse by 2 standard errors |
| flat | relief between -0.25 and 0.25, 10 views, a turn of 40 degrees; an answer with more depth fits worse by 3 standard errors; and the test of a small turn below |
| unclear | anything else |

**The turn** is the widest angle between two directions the camera looked from, seen from the head. Rolling the
phone or the head in the picture's plane shows no other side of the face and counts for nothing.

**Depth the wrong way round** (relief below -0.25) is a failed fit, not a sheet, and never flat.

**A small turn and a shallow face look alike.** With a millimetre of error in the face points, a head that hardly
turned can come out as a flat face that turned 40 to 90 degrees. So for a flat answer the same shape is given a
head's depth and fitted again, which also says how far it would have turned as a head. Flat then needs one of:

- the head's depth fits worse by 3 standard errors, and by 15% in the middle error;
- it fits worse by 3 standard errors, and even as a head the face turned 35 degrees;
- the face turned 65 degrees as measured, and 35 even as a head.

**Standard errors count views that err alike as fewer.** What a landmark model gets wrong lasts for a good part of a
second, so sixty views are not sixty independent ones.

The report keeps the numbers per camera: `other` is the second answer, `deepened` the flat one with a head's depth,
`apart` by how many standard errors each fits worse, and `worse` by what factor.

### Made-up people

Face points only, no pictures. An honest person moves as people do, in random mixtures: slow and fast sweeps of the
phone, steps of it, walking, leaning, turning the head up to 45 degrees each way, talking, a head that goes with or against
the phone; 0.2 to 0.75 m away, three in ten also filmed in a mirror up to 2.5 m away; faces of different shape; 0.3 to 1.5 px
of noise and up to 1.2 mm of error that lasts. Photos are moved the same way, flat or bent, with up to a quarter of a head
leaking in. The limits were set on 1,200 other people; these are fresh.

| Own turn of head or photo | Films of heads | called flat | called head | Films of photos | called flat |
| --- | --- | --- | --- | --- | --- |
| under 20 degrees | 1,539 | 2 | 342 | 392 | 24 |
| 20 to 40 | 424 | 0 | 403 | 90 | 37 |
| 40 and more | 1,150 | 0 | 1,142 | 291 | 263 |
| **all** | **3,113** | **2** | **1,887** | **773** | **324** |

So 2 of 2,386 people are called flat, both by way of a mirror and with heads that turned 6 degrees at most. With the rule
before this one it was 25. No photo was called a head. **A photo that is hardly turned is mostly left unclear.**

### Simulated clips and real recordings

The face points here come from the landmark model on pictures.

| | Turn | Relief | Result |
| --- | --- | --- | --- |
| 10 genuine camera views, 5 recordings, one person | 34 to 121 | 0.47 to 0.76 | 7 head, 3 unclear |
| 21 live clips and 14 masks, not by way of a mirror | 6 to 29 | 0.61 to 0.93 | all unclear: too little turn |
| 14 swapped faces, not by way of a mirror | 67 to 96 | 0.01 to 0.21 | 14 flat; 2 with the rule at every turn |
| 6 swapped faces, recorded by way of a mirror | 28 to 67 | -0.06 to 0.07 | 1 flat, 5 unclear; `checks/solid/solid.py` calls all 6 flat |

The swapped faces lie only 2 degrees and more above the limit of 65, and 4 above that of 35.

Before the turn was measured this way, 26 rendered photo fakes (6 stills, flat and bent four ways) had relief -0.05 to
0.47: 0 head, 6 flat, 20 unclear. They were not found again, so they are not measured with the present rules. Photos do not reach
zero because the landmark model draws a little of a head's shape onto any face; that leak is what sets the
upper limit of 0.25.

## What it cannot tell

- **A mask is a head**, and so is a **video of a turning head**: this rules out a photo, nothing more. Tested
  with a genuine clip played back on a swaying screen: relief 0.80, "head". So the examiner marks the finding
  `photo_only` unless `checks/solid/solid.py` also excludes a screen, and it cannot make a recording live by itself.
- The fakes are rendered, from footage of one person. No print has been filmed with the app yet.
- The limits on relief and match were set on real recordings of this one person, so their results are not an independent test.
- **A head that hardly turns, with poor face points, can still be called flat**: about 1 in 1,200 of the made-up people.

`test_head3d.py` checks heads, flat and bent sheets, few views, small turns, roll, far heads that fit inside out, and
the rules above, on projected shapes.
