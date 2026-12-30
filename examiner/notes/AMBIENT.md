# Sound, mains, place: what each adds to a recording

27 December 2026. The checks are in the examiner (`checks/surroundings/check.py`), shown and not counted. The app records them since 27 December 2026; no recording from a real microphone has been examined yet. That the issued sound was heard is checked too; its echo is not yet.

| Signal | What was measured | Verdict |
| --- | --- | --- |
| Mains hum in sound | 44 real phone recordings (ENF-WHU, 50 Hz, MIT), 528 clips a length. At 17 s a median 0.2 % of wrong moments fit as well as the right one, and the right one is in the best 1 % in 77 % of clips; at 5 s 14 %, at 30 s 91 %. Each recorder's clock error was taken from its whole recording first. With the grid logged once a second: 1.2 % and 50 % (24 clips) | Build |
| One log for a region | Karlsruhe with Oldenburg, Lisbon, Istanbul: over 17 s apart by 0.05, 0.35, 0.52 mHz (median); a wrong moment by 17 mHz. Utah, Texas and Florida swing as much (16 to 18 mHz) | One log a grid will do |
| Mains flicker in the picture | Exposure is locked to 1/120 or 1/60 s, whole flicker periods, so it cancels. Letting it in would put bands over the colour patterns | Leave out, sound hears the same grid |
| Echo of issued sound | Simulated only, on the phone's real path of R3: right down to 10 dB under the noise no wrong distance track fits as well; at 20 dB under, 0.3 % | Build, then test on the phone |
| Air pressure | 2,184 US stations, each foretold by its neighbours: 99 % within 1.94 hPa. Another US place passes by luck 4 % of the time, 12 % if the height is only known to 30 m | Build |
| Satellite place | Easily faked alone. `checks/surroundings/place.py` holds it against notary round trips, notary time, pressure, hum and movement | Build |
| Aircraft | AircraftWitness (arXiv 2611.08791): of 1,600 random public recordings at most 2 placed | Leave out |
| Infrasound | iPhone microphones and the barometer's slow updates are not made for it; nothing public to test against | Leave out |

## First real recordings (27 December 2026: R10, R7)

- **Issued sound:** heard 60 of 60 and 56 of 63 times. **Air pressure:** 0.8 and 0.6 hPa from what the stations foretell.
- **Echo off the mirror: perhaps in one of the two.** `echo.off_mirror` takes out, sound by sound, whatever stays put, and adds the rest up in phase along the way to the mirror and
  back, as the 3D scene has it. In R10 (61 sounds) that way scores 107 and the best of the same way at 25 other times 45; of 185 finer ones, none came level. The score falls when the
  way is 25 to 50 ms late or its movement 5 to 10 % larger or smaller. But the echo's way is 4 to 9 cm longer than the mirror's, so it is of something that moves with
  the mirror about 3 cm behind its glass, not shown to be the glass. In R7 nothing: 4.9 against 8.8.
- **What the check can find**, on made-up ten-second films: 40 dB under the direct sound always, with the mirror told 2 mm wrong and noise 20 dB under the sound; with noise as loud as
  the sound, 30 dB under. Mirrors that moved otherwise never fitted, 0 of 144. Dividing by the known sound and looking at each stretch alone finds 40 dB in half the films.
- **Why so faint:** the app played through the loudspeaker in the bottom edge, and 17 kHz goes out in a beam, along the mirror and not at it; it may also have been set quiet. Since
  28 December 2026 the app uses the earpiece and the front microphone, which face the mirror. No mirror recording with them yet.
- **Also:** in these two the high band was stored without gain (64 times louder since), at half a step to one step of the 16 bits; three quarters of the samples are 0.
- **Hum:** in that room only 120 Hz stands out, by 14 dB, and in one of the two. No grid log yet to hold it against.

`.venv-vitals/bin/python -m checks.surroundings.echo BUNDLE` runs the echo check on an examined recording. It is not part of the examination yet.

**What it is worth.** Hum, pressure and GPS are public or easily made: someone who knows the scheme can mix in live hum and send a false place. They catch replays, careless fakes
and wrong places. The echo is different: its sound comes from the notaries' randomness, as the screen's patterns do, and has to come back off the same mirror the cameras measured.

**Network delay says little so far.** What the notaries can prove of a round trip is the whole chain, about 80 ms, and light goes 12,000 km in that. It needs a ping the notary times itself.

**What the app has to record.** Each stream hashed into the same commitments as the pictures, on the same clock. Block layout: `docs/PROTOCOL.md`, "Sound and place".
- Sound: 48 kHz mono, `measurement` mode, no voice processing. Upload only two parts of it: +-5 Hz round each multiple of 60 Hz to 1 kHz, and 15 to 19.5 kHz. Speech does not
  survive in either: Whisper large-v3-turbo gets 0 to 1 % of the words of 24 VCTK clips, as many as by chance.
- Issued sound, a new one every 200 ms from the newest slot's seed (`docs/PROTOCOL.md`). The examiner checks that the microphone heard it on time; whether its echo
  fits the mirror's way is written (`echo.off_mirror`) and waits for a recording with the earpiece.
- Barometer (`CMAltimeter`, pressure) and place (`CLLocation`: place, error, height and its error, time, `sourceInformation`).
- The place goes into the hash salted, and is told only if the person shares it.

**What a notary needs.** One a grid, logging the mains' frequency once a second and signing it. A small plug-in AC transformer into an audio input does it.

`checks/surroundings/hum.py`, `checks/surroundings/echo.py`, `checks/surroundings/place.py` are the checks, `checks/surroundings/check.py` the examiner's job; `test_ambient.py`, `test_place.py`, `test_echo.py` their tests. References go to
`work/refs/grid/NAME.json` (`grid`, `nominal`, `start_ms`, `hz` once a second) and `work/refs/weather` (fetched whole, by itself). The measurements were made outside this folder.
