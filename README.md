# media-worker

The FÉMI media engines on GitHub Actions (end card swap, static fixes, playable loc, pictures of playables, media jobs: `.github/workflows/`),
one job per run, started by the caller's automation through the API. The same jobs are ready to run on Modal: `farm/README.md`. Renamed from creo-forge on 2026-12-05 (text-erase-worker
before 2026-12-03).

The text-erase engine below has no Action any more: `erase.yml` was removed on 2026-12-05, after the caller (FÉMI auto-loc)
dropped its erase route. The engine code stays (other jobs share its helpers, and `worker/run_job.py --spec` runs it locally).

Erases burned-in text from a video **without generated pixels** and lays a new text layer on top.

## Sender icons
`icons/*.png` (512 × 512, square, no rounded corners) are the pictures of the bot's cards in Slack. Slack reads them without a
login from `https://raw.githubusercontent.com/ai-agent-engineer/media-worker/main/icons/<name>.png`. Never rename or delete one a
card uses. Two older icons stood on shared Drive files; the files were gone by 2026-12-28 and nobody noticed.

## The math (one frame)
1. **Mask per letter, only inside known text zones** (times + rects): light letters = morphological top-hat
   `I − open(I, k)` > thr and `I` > lmin; dark letters = black-hat > thr; kernel k wider than the stroke; dilate by
   `grow` px for outline / shadow / glow. Mode `full` erases the whole rect (an old opaque box or a translucent plate).
2. **Fill = normalized convolution, push-pull** (Gortler et al., «The Lumigraph», pull-push): weights `w = 1 − M`; a
   pyramid down `num = G * (I·w)`, `den = G * w`; at each level `F = num / den`, back up blending by
   `a = clip(den / 0.35)`. A letter becomes the blur of the background right next to it; no letter colour leaks in.
3. **Edge**: `out = I·(1 − Mf) + F·Mf`, `Mf = clip(G(M, 1.5 px)·1.6)`.
4. **Video**: the per-frame mask is unioned over ±2 frames of the same shot (never across a cut); a zone marked static
   erases, in every frame of its window, each pixel that is a letter in ≥ `static` share of the window's frames.

### Text that is erased another way
- **Outlined captions** (zone mode `cap`, `engine/captions.py`): a top-hat mask needs letters that stand out of their
  surround, so white letters over a white coat or a white app page were missed. An outlined letter does not depend on
  the background: its fill is an island of the fill colour whose rim is the dark outline all the way round. Islands
  as tall as a capital, two or more in a row, are a text line; punctuation joins glyph by glyph (a «?» hook or a «!»
  bar shorter than the capitals too). A white coat, a pearl, a radio button are islands too, but nothing dark rings
  them or they do not line up; the white counters of an app page's own dark words under a caption are ringed, so
  between the capitals only the capitals, their own counters and punctuation are the caption's. The spoken word in another colour is a caption letter too: its fill colour is measured (`cap.colors`).
  The letters' soft shadow is not blurred away: it is measured on the frames whose surround is flat and
  bright (the shadow = the text shape, blurred, moved down, at a strength) and **divided out**, so the picture keeps
  its detail right up to the letters and only fill + outline are filled. Dark pixels just past the outline (the tip
  of an A or V) join the fill only when their dark run ends within 9 px of the outline: an app page's own words and a
  cup's rim reach further and stay. On textured ground (knit, foliage) the filled letters still show as a soft patch:
  the fill uses only the pixels around them, and mirrored detail, a matched copy of the ground nearby and a fill from
  neighbour frames along the optical flow all looked worse on a known patch (2026-11-15). So the patch's edge is
  feathered (`captions.FEATHER`, 18 px): the ground next to the hole fades into a blurred copy, so the patch is a
  little wider but diffuse instead of letter-shaped; past 18 px nothing changes, and dark page words next to the
  letters stay sharp. Outlined caption lines only: a still headline keeps the plain edge next to kept page elements.
  The patch also changes over time without a jump: when a line's text leaves (a shorter next line, a pause) its
  patch stays and fades out over 20 frames (0.67 s), and the patch of a coming line fades in over 20 frames before its
  text shows (`captions.FADE`; `plate.py` reads the letters and hole of every caption frame first, then fills each
  frame with the holes of the frames around it, never across a cut). Filled frame by frame, the patch jumped in size
  whenever the old caption changed length.
- **A text that stays through many shots** (the legal line, `still` in ZONES.json): its letters are found once, on the
  shots where they stand out, and that one mask erases the line in every frame of its time. On a white page such a
  line is only its grey shadow, and a zone measured on that shot alone found dark specks or nothing.
  A **light-lettered block that stays in one place** (a headline, a call to action outside the end card, a second or
  longer, its reads agreeing, no move over 6 px) is erased the same way: a zone per shot took only the letters that
  stood out on that shot, grown a few px, so over a white wall half of the letters stayed and on every ground the
  letters' dark shadow stayed as a row of specks or as a readable grey word. Its mask also takes near-white fill
  on bright ground (a second, low threshold, and the lowest gate of its shots), and what the build keeps inside its
  rect is put back as it was after the fill. The fill reaches 12 px (outline and shadow), so the pass for dark pixels
  past it is off (it took picture lines: a frame bar, a pill's edge); the crop has 60 px of context on every side; the
  R frames next to the block's times are erased too when half of its mask stands out there.
  The block keeps zones per shot instead when: a read names a plate behind it, its reads disagree on any side, a kept
  element shows on some of its shots only, its letters are dark on a shot, or its letters come or go inside its time
  (on some frame the letters beyond the mask's reach are over 15 % of the mask: a line that comes in late, a word
  that changes; `still_mask_ok()`). `cfg.auto.still_refused` says why. The check counts a block as left when 40 % of
  its mask still stands out, when letters beyond the mask's reach (over a quarter of it) stand out of both the source
  and the plate, or when its mask came out empty (every frame of its time).
- **A translucent caption plate** (zone mode `exact`): the whole plate with its letters, on its page's own frames
  only (a `full` zone is also erased on the 2 frames before and after it).

## Checks that stop a job (`worker/run_job.py`)
A job that would leave old words on screen stops with an error instead of delivering a file:
- **caption coverage**, right after «measure zones»: `cfg.auto.captions` holds, per caption block, the share of the
  frames that show caption letters and are under an erase. A block under one half = «captions not covered» (by block
  time, when no ringed letters can be counted: under one fifth, since a caption that comes and goes leaves its block
  half empty). A caption the caller's own stills show with no erase within 0.3 s of it makes its block uncovered
  (`reads_not_erased`: captions that sit in other rows on one shot, a page the measure missed). A source whose spoken
  word sits on a coloured box of any strong colour is named and counts as uncovered (this engine does not erase that
  box). A frame counts as «shows caption letters» only when its bright pieces look like letters: a white garment in
  the caption rows is bright too, but one large piece.
- **a block nobody could place**, right after «measure zones»: a translated block with no read, no covered band and
  no box of its own (`cfg.auto.unplaced`) would keep its old text under the new one.
- **letters left on the plate**, after «check plate»: an outlined caption line found on any plate frame, a single
  outlined glyph left whole inside a source caption line on 2 or more sampled frames (`captions.left_glyphs`: what a
  line search on the plate cannot see), or the letters of a `still` text still standing out on 3 or more sampled
  frames.
- **letters left outside the captions**, after «check plate»: a top-hat zone (a headline, a hook card, a call to
  action) whose old letters stand out of the plate in 15 or more frames (`residue_stop`; spec `zoneResidueFrames`).
  Fewer frames stay a note in the job record, since this check also fires on textured ground: when the stop was added,
  clean plates had at most 8 frames in a zone and plates that kept a half-erased headline had 17 to 370.
A spec may set `allowUncovered` / `allowResidue` for a hand check.
Not caught yet: a caption page of one letter, or one that no still of the caller shows and that is much larger than
the others; a text that slides in (its zone does not follow it, so the old words show for a frame or two); a
box-style caption whose rect starts late after a cut (rect zones are not checked on the plate).

## Composite without an alpha video (difference matting)
The overlay-only render body is rendered twice, over solid black (B) and solid white (W). Per channel
`α = 1 − (W − B)/255` and colour·α = B, so `final = plate·(1 − α) + B`; where nothing is drawn the plate pixel is kept
exactly. Caption pages can be drawn locally with the real font (`composite.py` CAPTIONS.json) so box and words always
come from the same page.

## Files
| | |
|---|---|
| `engine/auto_zones.py` | the caller's text analysis of this build → the cfg, measured on the source (step «measure zones») |
| `engine/build_math.py` | render body + cfg → erase zones (`ov.zones.json`), overlay bodies over black / white, caption pages |
| `engine/plate.py` | the plate (erased video); `--check N` = letters still standing out + blur where no text was |
| `engine/captions.py` | outlined caption letters: find, erase, the shadow fit |
| `engine/layers.py` | what the render body's layers show (kept source layers) |
| `engine/composite.py` | plate + B / W overlay renders (+ local caption pages) → final mp4, audio from B |
| `engine/measure.py`, `segs.py`, `track.py`, `splice.py` | zone measuring, a tracked moving element, re-made frame ranges |
| `worker/run_job.py` | one job end to end (spec contract in its docstring) |
| `engine/endcard.py`, `worker/endcard_job.py` | a second job: a dark end card at the end of a video → a new card (below) |
| `engine/staticfix.py`, `worker/static_job.py` | a third job: a still image read, fixed in regions, checked (below) |
| `engine/audiomix.py`, `engine/stills.py`, `worker/media_job.py` | media jobs off Creatomate's queue: a Creatomate audio body mixed, or a batch of audio / still bodies, with ffmpeg (below) |
| `engine/heal.py` | a batch item too: a fixed line of fine print taken off a stretch of a video, letter by letter (below) |
| `engine/gaps.py` | a batch item too: single black frames of a finished video replaced by the next frame (below) |
| `engine/sweep.py` | a batch item too: words of the source that still show in the finished video, every frame read (below) |
| `engine/lines.py` | a batch item too: the text lines in some rows of a video, six looks a second, with the edges of the plate behind them (below) |
| `engine/lift.py` | a batch item too: captions on a see-through plate taken off a video, the plate by its own sum, the letters from the frames beside (below) |
| `engine/bare.py` | part of the lift: captions with no plate at all, white letters with a black line round them or only a shadow, found by that on every frame (below) |
| `engine/fineprint.py`, `engine/heal.py` | part of the lift: the fine print (the legal line) goes off the whole video in the same pass, letter by letter (below) |
| `engine/scroll.py` | part of the lift: how far the screen of an app has been scrolled on each frame, so that what a caption hides is taken from where the page has moved on (below) |
| `engine/title.py` | part of the lift too: titles on a calm ground go off in the same pass, stroke by stroke, so that nothing beside them changes (below) |
| `engine/level.py` | a batch item and a function for the other engines: a finished video at one loudness, its picture copied (below) |
| `engine/tiles.py` | a batch item too: chosen frames of a video, very small and side by side, in one picture (below) |
| `engine/grid.py` | a batch item too: sheets of small grey cells from many moments of one or two videos, all sheets from one pass (below) |
| `engine/cut.py` | a batch item too: a finished video cut into a shorter one, exact to the frame, its sound joined (below) |
| `engine/join.py` | a batch item too: parts of several finished videos as one video, exact to the frame, their sound at one loudness (below) |
| `engine/lips.py` | a batch item too: the shots of a video where somebody speaks, cut out for a lip-sync service with one voice each, and what it gives back put in again (below) |
| `engine/film.py` | a batch item too, on the farm only: a whole finished video drawn from its render body, in Creatomate's place (below) |
| `farm/` | the five jobs on machines of their own instead of GitHub's: `farm/README.md` |
| `tests/` | unit tests on drawn frames, no media: `python -m unittest discover -s tests` (workflow `test.yml`, no secrets) |

## Layers in the cfg: name them, don't number them
Two builds of the same video number their layers differently (one more band shifts every track after it), so a cfg
measured on one build breaks on the next if it names layers by track number. Every layer reference in the cfg
(`drop_text_tracks`, `drop_band_tracks`, `dark_text[].tracks`, `caption_text_track`, `caption_pages.track`, keys of
`text_set` / `text_y_keys`) takes a number (that body only), `"transcript"` (the caption layer), `{"name": "…"}` or
`{"text": "starts with …", "time": t, "named": true|false}`; `build_math.py` resolves them against the body it is given
and stops with the reference that matched nothing (or more than one layer where one is needed).
The same build drift can move what the new version keeps of the source (an «orig …» layer of source pixels) onto a
zone the plate erases, which would bring the old letters back: `build_math.py` stops then too («the cfg does not fit
this build»), and the reason reaches the job's private error field. That stop is only for a cfg written for another
build: `run_job.py` passes `_measured` (the cfg keys `auto_zones.py` measured on this build), and a kept layer under
one of those zones (the legal line's one letter mask and outlined-caption bands included) is left out for the zone's
time instead (± 3 frames), since the old letters must go and outside the
zones the plate is the source itself (2026-11-28: an old two-line caption plate ran into a kept promo tape's
rows). Kept layers lie under our caption boxes, as in the Build.

## Automatic zones (`engine/auto_zones.py`)
A spec with `auto` (the caller's per-block text analysis: blocks with role / time / rough box, exact boxes read on
stills, shot changes, what the build covers) gets its cfg measured on the source instead of written by hand:
- **Caption boxes**, frame by frame at 10 fps: a box = a rectangle of pure black (max channel ≤ 3) whose columns stay
  black in most rows of the band and whose rows are at least a quarter black (letters cover less); a column without
  gap bridging, so the box's antialiased edge parts it from a dark coat right next to it, and margin rows ≥ 0.85
  black fix its top and bottom. No box: bare light letters (a top-hat > 60 over their surround, so a flat cream wall
  is not text) that fill ≥ 12 % of their bbox, ≤ 2 lines tall, not cut by the frame edge.
- **Translucent caption plates** (the reads name a dark plate that is not pure black): such a plate darkens the picture
  behind it, so its pixels move with the background (one test video: 49 over a white app screen, 30–40 over a floor,
  under 12 over dark trousers) and no fixed colour finds it. Measured on every frame of the source, letters first:
  bright islands that pixels as dark as the plate enclose (how dark = the ratio plate / background at the plate's
  edges on the read stills, taken over white, + 12), kept while their bounding rectangle holds nothing but plate and
  letters. Each edge is the first line past the letters that is not dark. A page = the frames whose letters stay; its
  edge is the innermost one any of its frames saw. An edge hidden by something as dark as the plate (trousers, a
  coat, a plant beside it) takes the padding of the opposite side, the same on a plate, else the video's median
  padding. One rect per page, kind `P`, from the page's first frame to its last; `build_math.py` erases the whole
  old plate for that time (the build's new plate is translucent too and would show the old letters through) and
  takes the build's own dark plates (`rgba(r,g,b,a)`, any darkness, not only black) as the new boxes. No
  `caption_pages` for such a source. When the pages do not agree on a plate's padding (bare letters over a dark
  part of the picture have next to none), the reads were wrong and the measures above run as without them. Not
  measured: a plate lighter than mid-grey; a one-letter page whose plate is hidden on two sides; a last word in a
  colour much darker than the other letters (the rect ends before it).
- **The new caption box**: height = the measured one-line boxes (p10 / p90, +0.25 %), radius ≤ the old box's corner
  (measured) and ≤ the build's own plate, `old_boxes` «all» only when no bare-letter page was seen.
- **Every other block, per shot**: mode, kernel, threshold and brightness gate from the pixels inside its read box
  (polarity: the extreme further from the background). White letters partly over a light background get a second
  zone for the near-white fill (threshold 12, gate ≈ fill − 17): there they stand out by only ~25. The legal line is
  light when its brightest pixels rise ≥ 14 above the background (white letters with a dark outline), else dark
  (grey letters on a light page); colour reads are not used there, they name the outline colour. A light legal line
  takes gate 150 and grow 4: its outline / drop shadow sits up to 4 px past the fill, and a gate set from the
  background (cream: 241) kept only the core of each letter, so the shadow's bottom row stayed as a dotted line.
- **Caption styles, in this order**: a dark translucent plate (when the reads name one) → black boxes and bare light
  letters → outlined captions (when under a fifth of the caption frames hold a black box and a line is found in at
  least half of them). Outlined captions get one `cap` zone per run of caption blocks, `cfg.cap` (capital height,
  outline reach, shadow model) and the look of the new caption layer through `text_set` (size and row from the
  measured lines, the house caption font, the house outline and shadow when the measured shadow is the house one,
  else the measured ones). One stray caption read far from the others no longer stretches the caption rows.
- **Zone ends**: a block's times come from stills, so its zone runs to the shot change within 0.2 s and to the last
  frame of the video within 0.5 s. While an end-card line comes in (0.15 s before to 0.45 s after its start) over
  smooth ground, its whole rect is filled.
- **Moving text** (a bouncing pill, a sliding end-card line): the read box is followed by template matching at 4 fps
  (± 48 px) and the zone covers the union of its places.
- **An end-card line next to a kept block** (a tagline that comes up under the logo): the logo's own letters slide in
  through the same space, so one zone over the whole path from the scene's first frame cut them. The line's settled
  picture is followed back through the frames at 15 fps (`follow()`, ± 24 px across, ± 140 px up and down); a filled
  rect travels with it from 0.3 s before it first shows until it has settled (over smooth ground; letter zones
  otherwise), and the letter zone over its settled place starts only then. `cfg.auto.paths` records each path. A
  line that cannot be followed gets its settled place from 0.3 s before the block's own start.
- **Kept blocks** (logo, UI, sticker; prices unless the build lifted the tag) are never under a zone. One that lies
  across the block (at least half of its width) cuts the zone back on the side that costs it least. One that only
  meets a side or a corner (a price tag at the end of a headline's last line), and every source layer the build
  itself keeps («orig …»), is cut out of the zone exactly (+ 6 px around a read): the rest of the line is erased.
- **Light letters on bright ground**, in a block that is erased by zones (it moves, or is on the end card): they do not stand out; only their dark
  shadow does, and it stayed as a grey word. The part of a light block that stands on bright ground (the strip right
  beside it is bright, and the part's own 75th-percentile luma is at least 215) gets a second zone, inside the
  block's rect, that takes dark thin shapes. The word is gone; a faint trace of the shadow's edge can stay.
- **A block without a read** takes its own (rough) box from the analysis; with no box either it is counted in
  `cfg.auto.unplaced` and the job stops.
A `cfg` next to `auto` is laid over the measured cfg key by key (a hand override).

## End-card swap (`engine/endcard.py`, workflow `endcard.yml`)
A separate job on the same runner: the old end card of a finished video is replaced with a new card, the rest of the
file kept. ffmpeg + numpy only, no generated pixels, no renders.
- **Find:** the end card is the run of dark frames (mean grey < 0.20 and 90th percentile < 0.30 at 54×96) that reaches
  the end of the file, 1–9.5 s long; the cut is walked back over the cross-fade into the card. No dark tail → `none`;
  a dark tail longer than a card or a whole dark file → `refused` (nothing is written).
- **Already new:** three frames of the tail (from 1.6 s on, where cards differ most) are compared with the new card,
  ±0.6 s around the same offset; a mean abs diff ≤ 5 of 255 everywhere → `current`. Two cards that share a ground and a
  logo differ by 12–24 there, a re-encoded copy of the same card by 0.5–3.
- **Swap:** the source up to the cut + the new card scaled into the source frame for exactly the old card's length
  (its last frame held when the slot is longer); audio copied bit for bit; crf 17 (20, 23 when the file would pass
  95 MiB, the hosting's one-PUT limit).
- **Checks** (any fails → `failed`, nothing hosted): duration within 1.5 frames; the frame before the cut equals the
  source (≤ 6); three frames of the slot equal the new card (≤ 5). A contact sheet goes with the result for a look.
- **Contract:** inputs = record, base, table and the id of one long-text field holding the job JSON
  (`{v: 1, src, card, …}`); the answer is merged into the same JSON (`worker/endcard_job.py` docstring).
  An answer goes only into the job it was made from: when the caller has written a newer one meanwhile (another file,
  card or wish), or the job has its answer already, the run writes nothing (`tests/test_jobs.py`).

## Static image fixes (`engine/staticfix.py`, workflow `static.yml`)
A third job: a still ad image is read by a vision model and, when it breaks the caller's wants, only the regions that
must change are redrawn by an image-edit model and pasted back. Model ids and prompts come with the job (none here).
- **Read:** the caller's prompt answers one JSON object: the call to action (words, box in thousandths, shape, arrow,
  underline, letter colour), price labels (boxes), language. `plan()` turns it into fixes: words ≠ the wanted ones, any
  shape behind them, an arrow or an underline → `cta`; labels when the job says `prices: remove` → `tags`. None → `current`.
- **Edit:** per fix kind one crop round its boxes (+140 px, widened to the nearest ratio the model draws) goes to the
  edit model with the caller's prompt.
- **Paste:** the model's crop is resized, aligned to the original by ECC (affine, on everything outside the padded
  boxes) and taken only inside each padded box (call to action 20 px, label 80 px: its pointer dot sits 60–70 px out),
  feathered inside the box. Every pixel outside the boxes is the original's. The whole box is taken, not a diff mask:
  a white label on a white wall and a thin pointer line stay under any difference threshold. ECC < 0.80 or a mean
  difference > 20 outside the boxes = the model moved the picture → that try fails.
- **Check:** the result is hosted and read again with the same prompt; every fix must hold (`qa()`: the wanted words,
  no shape, no arrow, no underline, no label left, the call to action still there). Two tries per job, the second with
  the caller's `louder` sentence; then `failed`. Output in the source's format (png keeps its alpha, jpeg at q95).
- **Contract:** the same as the end-card job (ids only; the answer merged into the job JSON, `worker/static_job.py`).

## Playable localization (`engine/vidloc.py`, `worker/loc_job.py`, workflow `loc.yml`)
A fourth job, in stages the caller drives (it writes `Options.locPlay` and starts the run; the answer comes back in the
same block, `worker/loc_job.py` docstring):
- **test:** a playable the caller localized (words in its settings JSON) is played in Chromium on 5 screens by the smoke
  test of its mechanic (`playable/smoke/<mechanic>.js`, copied from the caller's repository by its sync script), the
  source first, then the localized file. It passes when every check the source passes also passes on the localized
  file; a check the source already fails is listed, not held against it. Passed → the localized file is delivered.
- **frame:** a looping end-card video (an inline `data:video/mp4` source, an AI interactive's `videoSrc` or a link): the
  median of 24 frames spread over it is hosted for the caller's read (the words stand still, what moves blurs out).
- **build:** `vidloc.py` with the caller's plan (blocks: rect, old lines, new lines, font class, letter side):
  - *letters* per block: black-hat / top-hat over the rect widened by a third of a line (an ascender on a tight box's
    edge), kept where static in half the frames; components on the wider box's edge, centred outside the read's box,
    taller than 1.6 lines or long thin rules are dropped. The measure mask also drops components far from the words'
    own brightness (a rug fleck at luma 140 beside letters at 235) and specks more than a fifth of a line from any
    letter-sized component; the erase mask keeps them (they are filled from their own surroundings);
  - *erase*: push-pull fill of every frame (real pixels only); *residue check*: the old letters' shape must not stand
    out of the filled frame more than the pixels around them do (a photo's texture answers inside and outside alike);
  - *new words*: lines from the row profile (split at its lowest rows near each expected break when the leading is
    tight); a slanted block (a hand-written note) is measured and drawn level, then turned back; family, weight and
    size from each line's coverage (height of the >= 0.5 box → size, drawn width and ink share → family and weight),
    one family + weight per role (three icon labels), the class's lead family where it scores close; a longer
    translation eases down to 92 % of the size to keep the old block's width, then to 72 % within the room (a button
    or a plain panel; over a photo the room is the frame); fine print re-wraps into up to two more lines when it fits
    nowhere else and stays off other blocks; colour = the old letters' median;
  - *page*: the mp4 inline, muted / playsinline / loop, MRAID ready + viewable, a tap → `mraid.open(clickUrl)`; then
    the video smoke test on 5 screens. Stops (`failed`, nothing hosted): no letters in a rect, old letters left in 6+
    frames, words that do not fit, a failed smoke check.

## Pictures of playables (`playable/shot.js`, `worker/shot_job.py`, workflow `shot.yml`)
A Drive html file has no thumbnail, so a playable showed as an empty box wherever creatives are shown by their picture (2026-12-28). A run takes up to 40
record ids, opens each record's html in Chrome (405 × 720 at 2×, an MRAID stub) and writes the first screen, 3 s after the load, into the record's Preview.
- **Three steps, three processes:** `read` (records, files), `draw` (the browser: no key in its environment, no network), `write` (hosting, records). A
  playable is somebody's code; it runs where there is nothing to take.
- **Only a missing picture is written:** the record is finished, its Preview is empty or named after an earlier file (`<number>_drv_<file id>.jpg`), and it
  is read once more before the write. A picture without that mark stays.
- **Not a picture:** a page of one flat colour is looked at four times, 3 s apart, then given up (`FLAT`: 12 kB against 75 kB of the plainest of 84 real ones).
- **Time:** 84 playables in 49 s on 4 cores, six at a time.

## Audio mix off Creatomate's queue (`engine/audiomix.py`, `worker/media_job.py`, workflow `media.yml`)
Creatomate renders one file at a time for the whole account, so the caller's audio-only renders (the fitted dub's mix of
its localization recipe: stems + one TTS clip per line) waited behind every other flow's videos: 17 of a run's 53 min
on 2026-11-27. This job makes the same mix from the same body in about a minute on this runner, ffmpeg + numpy only.
- **Body:** the JSON the caller would send to Creatomate's `/v2/renders` (audio elements only), so Creatomate stays the
  way back for any body. Keys and what they do: `engine/audiomix.py` docstring; anything else is `refused`.
- **Same as Creatomate, measured** on a real body (a 77 s dub, 3 stereo stems at 55 % + 36 mono lines with trims and
  fades) against Creatomate's own render of it: same length, lag 0 samples, RMS -21.00 vs -21.01 dB, 100 ms envelope
  correlation 1.0000; per line, 31 of 34 within -55 dB of Creatomate's (the codec's noise), 2 one sample apart. The one
  rule the match needed: a **mono source plays at -3 dB in each channel** (Creatomate's lines came out at 0.706 of
  unity while its stereo bed matched to 1.000).
- **Output:** WAV, 48 kHz, stereo, 16 bit; the sum is made in float and scaled down to -0.2 dBFS only when it would clip
  (`gainDb` says how much); the caller normalizes loudness afterwards.
- **Safety:** sources are fetched over https from the caller's providers only (`media_job.HOSTS`), ≤ 200 MiB each; each
  file's container is read from its first bytes and opened with that demuxer named (a playlist dressed as an mp3 is
  refused before ffmpeg sees it); ffmpeg and curl run without the job's tokens.
- **Contract:** inputs = record, base, table, field id and key of the job inside that field's JSON (`{v: 1, kind: "mix",
  body, state: "sent", nonce}`); the answer goes into the same object: `running` → `done` (`out` = hosted WAV) /
  `refused` (`why`) / `failed` (`step`, `error`), with `ran` = the nonce it answers. A job not in state `sent` is left
  alone. Details in the `worker/media_job.py` docstring.

### Stills and batches (`engine/stills.py`, job kind `batch`, 2026-11-27)
The same recipe asks Creatomate for ~25 still images per run (16 source frames for its text read, contact sheets of up to
32 tiles for its colour and pixel checks, 9 frames of the finished video for QA) and one voice sample per speaker: each
one a slot in the same one-file queue. A `batch` job takes up to 60 bodies at once (40 until 2026-12-23; 40 take 33–57 s) (`items: [{k, body}]`, audio bodies →
WAV, still bodies → their jpg / png), downloads every source once and answers `outs: [{k, out, …}]` in the items' order;
one body the engines refuse makes the whole batch `refused` before anything is downloaded.
A long body may come packed, `{packed: base64 of the raw deflate of its JSON}` (2026-12-25; in Node `zlib.deflateRawSync(JSON.stringify(body)).toString('base64')`), and a key
beside `packed` is added to it: a finished video's 75,000 characters are 9,000 then, the record's field holds 100,000, and everybody who looks at the job reads it whole.
- **Same as Creatomate, measured** on the 15 stills of one real run (8 full-frame jpg, 7 png sheets of 1-27 tiles from 3
  videos): mean difference 0.35-1.18 levels per image, 1.72 on the worst 270 x 480 tile. The rules the match needed: the
  frame shown is the **first one at or after** the moment (20.17 s at 30 fps = frame 606), tiles are scaled with the
  **area** filter in **BT.601** colours, empty sheet cells are **opaque black**, png is RGBA. Keys: `engine/stills.py`
  docstring; anything else (images, text, other fits, sizes in %) is `refused`.
- **Speed:** the 15 stills render in ~35 s on 2 cores (each source decoded from its nearest keyframe, 4 frames at a
  time); the answer drops the job's bodies from the field (they are its bulk; the field holds 100k).

### A fine-print line off an app screen (`engine/heal.py`, batch item `{heal: 1, …}`, 2026-12-23)
A generative remover redraws the words and buttons next to the line it takes off; a blur or a plate over the line hides
them. A constant overlay does not need either: every pixel it touches is `keep * ground + add`, the same `keep` and `add`
in every frame, so both are fitted over ~110 frames of the line's time and the ground is computed back. Only the letters'
solid strokes (2-3 px) are filled from the pixels next to them. Three things made it hold on 47 real videos (2026-12-23):
a wide soft shadow is measured first, from the brightness steps that stay the same in all frames, and divided out; the fit
passes over frames it cannot explain (a bar of the app right under the letters) and keeps what it still misses on a dark, a
middle and a light ground; letters one can see through (78 % white) are computed back like the rest.
- **In:** `source`, `times` (when the line shows; the longer and the more the picture changes, the better the fit), `out`
  (the stretches wanted), `rows` (where to look, in thousandths of the height). **Out:** an H.264 strip with only the
  line's rows and columns, plus `heal: {ok, t0, t1, size, rows, cols, left, trace}` that says where and when to lay it (`left`, `trace`: what is still there); pixels the line
  does not touch are the source's own, and a frame without the line passes through untouched.
- A print of two paragraphs (an empty line between them) goes as one, when the lines are of one height and the gap is up to 2.6 of it (2026-12-25).
- **Left alone** (`heal: {ok: false, why}`, `out` = that JSON): no constant light letters there, a ground as light as the
  letters in every frame, a block over 200 px tall, over 30 % of the line's pattern still there after healing, any error. The
  other items of the batch are never affected; the caller keeps its own cover for that case.
- **Trap:** ffmpeg moves a crop of a 4:2:0 video to even rows and cuts an odd height by one, without a word. The model and
  the healed frames then sit a pixel apart and the letters come out embossed. Every crop here is even on all sides.
- **Speed:** ~10 s to learn the line + ~0.1 s a frame on one core; the frames share the runner's cores.

### Single black frames (`engine/gaps.py`, batch item `{gaps: 1, source}`, 2026-12-23)
Some edits carry one or two black frames between two shots, and every copy made from them carries them on. The finished
file is read (not its sources), so it does not matter what put the frame there.
- **Out:** `gaps: {ok, n, fps, found: [[first frame, how many, seconds]]}`. Nothing found: `out` is that JSON. Something found:
  `out` is the whole video again with each run showing the first frame after it: same size, rate, frame count, sound copied.
  `{ok: false, why}`: not read or not mended, the caller keeps its own file.
- **What counts:** at least 75 % of the picture under 20 of 255 (captions laid over the frame stay bright, so «all black» finds
  nothing), one or two frames long, both neighbours 25 brighter on average. A cut to black, a fade and a dark start or end stay.
  On 192 finished files: 5 found, all real, and no other frame came near the limits.
- **Checked before it is handed over:** as many frames as before, no gap left, every other frame as bright as it was.
- **Speed:** ~8 s to read a 60 s vertical HD file, ~1 min more only when it is written again.
- **Size:** crf 14 under a ceiling of 1.15 × the bit rate the file had (2026-12-23: without it a 56 MB file came back as 95 MB).

### One loudness (`engine/level.py`, batch item `{level: 1, source}`, 2026-12-24)
The finished videos of one week lay between -13.6 and -21.4 LUFS. This brings one to -14 LUFS with true peaks at most -1 dBTP.
- **In:** a finished MP4 / MOV (`target`, `peak` optional). **Out:** `level: {ok, changed, from, fromPeak, to, peak, gain, limited}`. Changed:
  `out` is the same video, picture copied bit for bit, sound as AAC 256k. Within 1 LU of the target and no peak over the limit: nothing is
  written, `out` is that JSON and the caller keeps its file. `{ok: false, why}` (no sound, silence, an error): keep the file too.
- **For another engine:** `level_file(src, dst, target, peak)` → the same numbers (dst `.wav` or `.mp4`). By hand: `python3 engine/level.py IN OUT`.
- **How:** one gain for the whole file, so voice against music stays as mixed; a limiter takes only the peaks the gain would push over, 7 dB
  at most (a file that needs more stays a little under the target). Not ffmpeg's two-pass `loudnorm`: when its peak limit does not
  allow the target it becomes a compressor without a word.
- **Seen on 17 finished files:** 14 cuts and 3 localizations came out at -14.0 … -14.5 LUFS, same length, no shift (0 samples). On the
  quietest (-21.4, gain 7.7 dB) the limiter took more than 3 dB in 0.6 % of the time.
- **Speed:** ~5 s for a 60 s video on a free core.

### A shorter cut of a finished video (`engine/tiles.py`, `engine/cut.py`, batch items `{tiles: 1, …}` and `{cut: 1, …}`, 2026-12-24)
The caller takes sentences out of a finished video. Two items do its frame work.
- `{"tiles": 1, "source": URL, "fps": 30, "w": 45, "h": 80, "rows": [[first, last], …]}`: one grey picture, a row per place where the video
  is to be cut, each frame of the row as a tile. The caller reads there on which frame a shot or a caption changes. The answer's `tiles`:
  `{ok, n, rows}`, n = how many frames the video has. With `"sound": 1` (2026-12-25) it adds `sound`: how loud the source is during each of
  these frames, whole dB in the band of a voice (250-3500 Hz), a list per row. A transcript puts the first word after a pause up to a second
  too early (measured: 0-0.9 s on 14 videos), so the caller asks the sound where a sentence begins and ends. `"hiss": 1` adds `hiss`, the same
  above 4 kHz: a last s, f or t is there and hardly in the band of a voice (measured: 13 of 184 words looked over 0.04-0.2 s too early).
- `{"cut": 1, "source": URL, "fps": 30, "width": 1080, "height": 1920, "video": [[first, count], [first, count, span], …], "audio": [[at, from,
  secs], …], "level": 1}`: the cut. The picture is runs of source frames back to back; a run with `span` shows only that many source frames in
  its time (1 = a still, half of count = every frame twice), so a caller can cover the frames of a shot that was cut away. The sound is laid
  on its own: picture and sound need not change at the same moment, and two pieces that overlap (0.05 s is enough) are cross-faded at equal
  loudness, so the music under them has no hole. With `level` the sound comes out at -14 LUFS (above).
- Frame n is always the source's first frame at or after n / fps, in both items: what the picture showed is what the cut shows. The finished
  file is read back, every frame compared with the one it should be, before it is hosted: `cut`: `{ok, frames, joins, worst, of, level}` (`of` = how many frames the source has). An HDR
  source, a cut past the end of the video or a file that is not what was asked is `{ok: false, why}`, and the caller renders elsewhere.
- Measured (2026-12-24): a 57 s cut of a 1080 × 1920 ad against the same cut from Creatomate: all 1,704 frames the same picture. The music dips
  by 4 dB at a join (median of 29) where the fades to silence of the old render left a hole of 23 dB.

### A lip-sync, before and after the service (`engine/lips.py`, batch items `{lips: "ask", …}` and `{lips: "back", …}`, 2026-12-28)
A lip-sync service moves the mouth of whoever is in the picture and bills every second, so it gets only the shots where a person speaks on camera, **one clip for each
person** with only that person's voice (`parts`; with two voices in one clip it left a close-up alone that it did well by itself, at the same price). **Whose voice that is, the original sound says**, not the new one: the picture was cut to the original, a longer translated
sentence runs on over the next face (94 shots of 7 ads marked by eye: right in 92, the other 2 were lines given to the wrong speaker before). With two people in the picture and both
heard in the shot, both voices go. The caller's scenes are half a second rough: their edges go to the real cuts, cuts inside a scene are found too.
The clip keeps the original's speech as its own sound: the service finds the mouth by it, and a clip without sound fails.
On the way back the frames go in **by number, never by time** (one frame less of 1,331 is normal), and the answer says in how many of the frames with a voice the picture
changed (`moved` of `speech`): close and medium shots 92-98 %, wide shots of two people nothing. A shot that came back as another picture stays as it was.
**A mouth that came back askew** (`engine/mouth.py`, 2026-12-31): at a quick turn of the head the service can draw the mouth 6-9° off the line of the eyes for half a second, and does so
again when asked again. Every second frame is read (face, 478 points, both nets through OpenCV, on the CPU); where the mouth is askew and the source's is not, the source's own frames go
in, faded over four frames at the moment the two mouths are most alike. `askew: [[first frame, last, degrees], …]` says where, `unread` why nobody looked. The look is a program of its own,
without the job's secrets; a machine that has no OpenCV installs it into the job's folder first. About 30 s more for a video of 54 s.

### Parts of several videos as one (`engine/join.py`, batch item `{join: 1, …}`, 2026-12-25)
The caller puts the opening of one finished ad in front of another one. Both keep their own frames and their own sound: nothing is drawn or
spoken again.
- **In:** `{"join": 1, "fps": 30, "width": 1080, "height": 1920, "level": 1, "parts": [{"source": URL, "video": [[first, count], …], "audio":
  [[at, from, secs], …]}, …]}`, 2-8 parts in the order they show. `video` and `audio` of a part are those of a cut (above), counted from the
  part's own first frame; its sound ends with its picture.
- **Out:** `join: {ok, frames, parts, worst, level}`. As for a cut the finished file is read back and every frame compared with the one it
  should be; `{ok: false, why}` and the caller renders elsewhere.
- **Sound:** two ads are mixed by two people, 7 LU apart is common (measured: -14.5 and -21.7), so with `level` each part is brought to
  -14 LUFS by itself before the whole is. The first part goes down over 0.06 s, the next comes up over 0.02 s: no click, no lost first word.
- **Colours:** a source tagged BT.601 is converted, the file is written and tagged BT.709.
- **A stretch put back (2026-12-25):** a job that is paid by the second works on a short cut of the video; `join` lays the result between the
  frames before and after it: parts `[source 0..a] [piece] [source b..of]`, `of` from the cut's answer. The whole keeps its length and its frames.
- **For the caller:** the frame where a picture changes, never the second: a cut one frame late leaves the old scene in the picture for a blink, and
  that is what people notice first. `tiles` shows on which frame a shot or a caption changes.
- Measured (2026-12-25): six pairs of 1080 × 1920 ads, 38-59 s: every frame the source's own, -14.0 or -14.1 LUFS, ~65 s each on 4 cores.

### A finished video in Creatomate's place (`engine/film.py`, batch item `{film: 1, …}`, 2026-12-25)
Creatomate draws one video at a time for a whole account, so a finished one waits behind all others. Here the same body is drawn on a machine of its own.
- **In:** the caller's Creatomate video body with `"film": 1`: clips (heard or not, at any speed), pictures, compositions, masks, shapes, words with a shadow or an
  outline, transcripts, fades, blurs, sound. What the engine does not know (any other key, an animation, a font, a letter) is refused before anything is downloaded,
  and the caller renders in Creatomate.
- **Out:** the mp4 and `film: {ok, frames, worst, parts, secs}`. The frames are drawn in parts, one per core, each by a program of its own; the file is read back and
  every frame compared with the one that was drawn. `{ok: false, why}` and the caller renders in Creatomate.
- **The same picture:** the rules (docstring) were read off 152 finished videos of two kinds of body: 114 of words, masks and plates over one clip, and 38 put together
  from several clips that are heard, an app recording at another speed, a blurred plate, a logo and an end screen. 27 and 38 of them were compared on all 43,633 and
  58,569 frames: mean SSIM 0.980-0.992 a video, what two encoders leave of one picture (0.978 in one: Creatomate showed a blurred screen for 4 s, ours does not). 86 on
  every fifth frame, 9 x 16 tiles each. Of 4,879 texts 95 % stand within 0.05 px of Creatomate's.
  `"against": URL` compares any new one with a finished file of the same body: `like: {ok, frames, mean, low, worst}`.
- **How a pair was compared:** both files frame by frame, SSIM of the grey picture. A frame under 0.97 is looked at again at a quarter of the size: what two encoders
  leave of a pavement or of hair is gone there, another picture is not. Then the frame as drawn against Creatomate's, in a crop around what differs. The sound: every
  clip that is heard against its own source, delay and loudness by correlation.
- **Not copied** from Creatomate: what it does by chance (a change that falls exactly on a frame comes one frame late there in one case of six) and three faults: a mask
  without a shape shows the whole picture, the last 4 rows turn see-through under a blurred plate, and a clip shown from the start of an HE-AAC file, as Meta's are, is
  heard 105-115 ms before its picture.
- **Speed:** a minute of 1080 x 1920 takes about 45 s on 4 cores.
- **Only on the farm** (`farm/Dockerfile`): it draws with Skia, HarfBuzz and whole font files in one fixed version. A machine without them refuses the job.

### Words of the source still showing (`engine/sweep.py`, batch item `{sweep: 1, source, clean, result, erased?}`, 2026-12-23)
The finished file is judged from some 25 stills; a caption that shows through for 3-20 frames sits between them. This reads every frame.
- **In:** the video as it was, its copy without the texts, the finished file: the same cut, frame for frame.
- **Out:** `sweep: {ok, n, moments, read, words: [{from, to, box, text, seen, px}]}` (seconds; thousandths of the frame; `seen` = how much
  of the word's own letter edges shows). Words found: `out` is a picture of them (source | clean copy | result), else that JSON.
- **How:** edges the source has and the clean copy has lost are looked for in the result, in the same direction and about as strong. Nine of ten
  places found this way are picture the eraser redrew, so each is then read (rapidocr) in the source and in the clean copy: a word that only the
  source has, with 30 % of its edges in the result, is a leftover. Half a word under a new plate is enough.
- **`erased`** (optional: the eraser's own output, the whole frame without the texts): a word also carries `block`, thousandths `[x0, x1, y0, y1]`:
  how far source and eraser differ around it, its old plate and shadow included, at most 0.8 of its height up and down. The caller can lay the
  eraser's frames over just that. No `block` when the eraser left the word in, or its file is gone (that never stops the batch). ~5 s more.
- **The meaning is the caller's:** app screens that stay in their language and names set again in the same place are reported too.
- **The reader** (rapidocr + onnxruntime, models inside the wheel) is installed on first use, ~10 s, pinned, and runs in a program of its own
  without the job's secrets. The other jobs never pay for it.
- **Speed:** ~20-40 s for a 60 s vertical HD file, beside the batch's other items; at most 150 s, then `{ok: false}`.

### The text lines in a band (`engine/lines.py`, batch item `{lines: 1, source, bands}`, 2026-12-24)
A caller that lays one plate over a video's own captions must know the widest and the tallest of them. Some 25 stills miss a caption that stands
for a second between two of them; this looks six times a second.
- **In:** `bands: [[from, to, y0, y1], …]`: seconds and rows (thousandths of the height), in order of time. Only they are read: narrow rows are faster.
- **Out:** `lines: {ok, n, rate, read, lines: [[from, to, x0, x1, y0, y1, left, right, up, down, text], …]}`: the letters' box in thousandths of the
  frame, then how far outside it the nearest straight edge runs along the line: the end of a plate behind it, `null` when none is near.
  One line's edge may be a door frame; the middle value over a video's captions is the plate's own margin.
- **How:** the band is read again only when the last letters moved or hard edges came up elsewhere in it. A tight band gets 40 pixels of its own edge
  rows above and below, or the reader misses short words. Its boxes run 2-6 thousandths past the ink. Lines are found at every such look, but the
  words of one are read only when its own pixels changed: reading costs more than finding.
- **The meaning is the caller's:** price tags and an app's words are told too; which are captions follows from what is spoken. Fine print (a line
  under 20 thousandths tall) is not told: over a moving picture it was half of the work.
- **The reader** is the sweep's: same packages, same program of its own without secrets.
- **Speed:** 0.4-0.6 s per second of video on four free cores (19 s for 46 s, 25 s for 40 s of a busy picture), beside the batch's other items; at
  most 170 s, then `{ok: false}`.

### Captions on a see-through plate (`engine/lift.py`, batch item `{lift: 1, source, bands, keep, print}`, 2026-12-24)
An eraser that redraws the picture where it finds letters did not find them on a dark plate that lets a fifth of the picture through, or took the
words and left the plate, or painted other hands. Such a plate hides nothing: inside it stands `through` x the picture + a constant.
- **In:** `bands` as for `lines`; an upright 8 bit 4:2:0 video with a steady frame rate, at most 150 s. `keep: [[from, to], …]` (optional): seconds
  that stay as they are, for shots the caller does not show from this file.
- **Out:** the video without those captions (H.264, no sound, same size, rate and number of frames) and `lift: {ok, pages, frames, plates, done, opaque,
  unclear, dense, …}`, with `lines` beside it: this item reads the bands first. Nothing to take off, or it could not be done: `lift: {ok: false, why}`, the
  file is that JSON, `lines` are there all the same.
- **How:** the head of the file. The plate's kind, the middle, the padding and the rows are the same for all captions of a video, so a side that nothing
  shows (a dark coat) is placed by the others. Every side is proven again on the caption's own frames; what does not hold stays in the video. A dark
  outline of the letters is measured and goes with them; a legal line that a plate reaches stays whole. Letters that hide more than half of their
  plates (thick ones with a thick outline: `dense`) stay for the eraser: too much would have to be painted. Common ones hide 28-43 %.
- **Measured on 21 of the caller's sources:** black plates let exactly 20 or 40 % through, one is dark grey, one blue; the middle of a video's plates
  agrees to 1-3 pixels, the constant to a part of a level.
- **The screen of an app that is scrolled** (`engine/scroll.py`, 2026-12-25) hides whole words and things under three lines of a caption, and no frame beside shows them at
  the same place. But a page moves as one piece: its edges, without those that stand still over it (fine print, a header), agree on one number of rows from frame to
  frame. A letter's pixels then come from a frame up to 5 s away on which the page stands higher or lower, exact to a part of a row. A quick flick is no cut. It is a page
  when it moves by 150 rows or more in one piece: a scrolled app makes 170 to 3000, a camera seldom that much (130 at most in 20 videos), and a long slow pan over a room
  that stands still gains from it just as well. Everything else goes as before.
- **Captions without a plate** (`engine/bare.py`, 2026-12-25): when no see-through plate is found, white letters with a black line round them are looked for on the rows that
  were read. Such a ring is on nothing else in a picture, so each frame tells by itself, to the pixel, which letters stand on it. The width of the line is measured, and a soft
  shadow beyond it is taken off by its sum. `lift.bare: {line, shade, pairs, rest, pages, stay, odd}` tells what was found; `plates` is then empty. A coloured box behind the
  spoken word: `{ok: false}` with `bare.why`. Where nobody has seen the picture under such a caption (a quick move, a short
  shot) it stays whole on its frames and is no row of `done`; `lift.unknown` says how many did.
- **White letters with only a shadow** (the same file, 2026-12-25; one original in nine): looked for where the first search explains less than 0.7 of the lines that were read in the captions' size (`bare.of`; the look that explains 1.3 times more wins, one that explains under 0.3 is refused: round buttons of an app on the captions' rows were the "captions" of a whole video once). There a white
  piece counts as a letter when the ring round it is darker than white, on the rows and in the height of what was read; fine print in the same white is left out by its height.
  The shadow, soft all round or hard on one side, is fitted on frames with and without a caption (`cast_of`); a second hard one close to the letters is measured by direction
  and goes with them, as a line does (`hard_of`). `bare.soft: true` says so, `line` = how far that reaches. When neither search helps, `bare.soft` holds what the second found.
  Two things it refuses with a `why`: a shadow that reaches past `HARDEST` (it is a plate) and pages of which most have letters of another look.
- **Words in another colour beside the white ones** (the same file, 2026-12-25; one original in eleven): asked for when white letters alone leave lines unexplained. A flat colour whose pieces on the
  captions' rows are as tall as letters and have a caption's ring round them, and that comes again on other lines, is one of the captions' inks (`inks_of`, two at most, `bare.inks`); the search then runs
  once more with it. Such a look has to explain nine lines in ten and leave next to nothing on the picture beside (`WHOLE`, `PURE`); else the video is told «something else stands round the letters in a
  colour» and its white words stay too, for they have the same look (thin gold letters that come out of a blur).
- **Lines whose words come one by one** stand where the whole line will, beside the middle: they count when their letters are the next frame's and its other words are not there yet.
- **When hardly any frame comes clean, nothing is touched** (`WORTH` in `engine/lift.py`): captions of which less than a quarter of the frames can go stay altogether, `why`: «nobody has seen what is under
  most of the letters». Letters that jump up on every word came off on 25 of 183 frames, with a thin dark edge left there; the other originals it was measured on have a third at least.
- **Where the pixels come from:** the frames beside the caption, followed as the picture moves, and once more as if it stood still (a card of an app that pops up over a grid
  carries the way along with it). A frame that shows the very same picture is taken as it is, small words of an app included; of the others the one that fits everywhere round
  the letters goes before one that fits only here. When those show too little, frames up to 8 s away. How well a frame must agree goes by the contrast there. At last each filled pixel takes
  the middle value of the 7 frames round its own, so that nothing flickers.
- **What stays visible:** scraps where a hand moves fast under big letters, smooth patches where a page under them is seen on no other frame.
  Lay a new caption on the same spot, as the caller does, and little of it is seen.
- **Speed:** 1-2 minutes for 30-45 s of video on four free cores, the reading apart; at most 420 s in all, then `{ok: false}`.

### The fine print in the same pass (`engine/fineprint.py`, field `print` of the lift item, 2026-12-25)
A legal line is a constant overlay: the same white letters with the same shadow on the same pixels for the whole video. An eraser redraws shoes, floors
and buttons there, a blurred band hides them. Here they are computed back, and only under the letters' solid strokes something is filled in.
- **In:** `print: [{rows: [y0, y1], times: [[from, to], …], text}, …]`, at most 60: where (thousandths of the height), when (s) and as what a reader saw it.
  A guess is enough: the rows may be off by 110 ‰, the line may stand longer than was said. `bands: []` is allowed with it: a video without captions.
- **Out:** the same file as for the captions, one encode for both (a line alone is reason enough for a file, `lift.ok` speaks of captions only), and
  `lift.print: {lines, asked}`. `lines` = what was taken off: `rows`, `cols`, the `text` as read, `shown` = the seconds it is gone from, to the frame,
  `left` = how much of it is still there (0-1), `trace`. `asked` = one answer per ask, in order: `ok`, which `lines`, `cover` = how much of the asked text they
  have, `rest` = seconds of its time in which a line may still stand, or `why` nothing was touched.
- **How:** the head of the file and of `engine/heal.py`. What stays light on nearly every frame is one picture with the line in white on dark; it is read,
  and only lines whose words were asked for are taken. 110 frames of its time give every pixel's share of the picture that gets through and what the letter adds;
  every frame then says how strongly the line stands there, so a fade or a cut is followed to the frame. What comes back is kept where it says more
  than the print's own packing noise, elsewhere the ground beside the letter is laid there.
- **Dark letters** go the same way on the negative. A **still picture** says nothing of what is under the letters: there only the strokes and
  their shadow are painted. A creative with **two lines** one after the other (other words, another height) has both taken off.
- **Measured on 25 of the caller's sources (2026-12-25):** every one found, all of the asked words covered, at most 0.007 of a line left over moving
  pictures and 0.03 over a still photo. Black words on a drawing that stands still are the one that cannot go: more than a tenth of the line would
  still show, so nothing is touched and `why` says how much.
- **What stays visible:** a faint trace on a white app screen that scrolls, specks on a fine pattern. The caller lays its own line on the same spot.
- **Time:** 20-50 s to learn a line, 15-60 s to follow it, beside the captions' own time on four free cores. The captions come first: with less
  than 45 s + 0.03 s a frame of the lift's 420 s left, or when the line fails, the captions still go and `lift.print.why` says so.

### Titles in the same pass (`engine/title.py`, field `title` of the lift item, 2026-12-25)
On the opening picture of a product ad, a few things laid out over a blurred photo with big words above them, an eraser takes things for words: it left the
title and erased a lipstick, or took half of a pair of sunglasses with it. Behind such a title nothing has to be found again: what stands between
the letters says what is under them.
- **In:** `title: [{rows: [y0, y1], times: [[from, to], …], shot: [from, to], text}, …]`, at most 40: where (thousandths of the height), when, inside which shot
  (seconds) and as what a reader saw it. The rows may be off by 130 ‰. A title is taken off inside its shot, and for up to 0.25 s past its cuts where a whip carries it on. `bands: []` is allowed.
- **Out:** the same file as for the captions and the fine print, one encode for all (a title alone is reason enough for a file), and `lift.title: {asked}`, one answer per
  ask in order: `ok`, or `why` the title stays (`nobody read it`, `no calm ground`, `it can still be read`); `rows`, `cols` = where its words stand, `shown` = the seconds it is
  gone from, `calm` = how far the ground is off its own slow course round the words and close to the letters, in grey levels. A title goes whole or not at all.
- **Words on a shot the caller shows as it is** (an end card), `card: 1` in the ask: they go off in a second file only, the first one but for them, hosted beside it; its link is
  `lift.cards`. It is made when there is a first file and such a title went. `lift.of`, `lift.rate` = how many frames the files have and how many a second.
- **How:** the head of the file. In every frame the ground is laid from what stands round the words, from coarse to fine; what is off it is a letter, its outline, its
  shadow or its plate and is painted with the ground. What stands mostly outside the words, or only reaches in, is another thing and keeps its bytes. A
  fade is followed only while what stands there is shaped like the title.
- **Tall letters** (155 px): the part of the frame that is looked at grows with them, so that ground is left round their place. Without it a grey box stood there.
- **A title that stands still** (five looks at it agree) goes from the same pixels on every frame, so a letter that a coat or a flower comes to touch goes too, and the coat stays
  whole. In a flash of light it is known by its edges, not by its light. A cut told a frame late does not count: the next shot keeps its picture. A price tag that says
  the title's own price is not the title.
- **Measured on 101 titles of 73 of the caller's sources (2026-12-25), looked at by eye:** 55 stand on a calm ground and went clean, 46 are not calm: people,
  streets, leaves, patterns.
- **A ground that is not calm** (`engine/redraw.py`, 2026-12-29): the words' place, their plate with it, is drawn by a small model (LaMa, Apache 2.0, OpenCV's copy, 92 MB, brought once a job
  and checked by its sha256) on one frame, seen as wide as the picture is, and that drawing is laid into the title's other frames, moved as the picture round it moved and in its light, so nothing
  flickers. When what is round the words has changed too much the next frame is drawn, four times at most: then something moves behind them and the title stays (`the picture behind it moves`).
  `drawn` = how many frames were drawn, `fit` = the worst fit in grey levels. By eye on ten titles of seven ads: nine went clean (houses, a plaid, a window, blurred flower pots, a coat under a
  white plate, a cardigan), one stays. 4-10 s a title. No model, no time or too long (420 frames of all such titles) = it stays, as before.
- **What stays visible:** a soft spot for a few frames where a sharp thing whips past behind the words.
- **Time:** the reading, then 0.03 s a frame. Captions and fine print come first: with less than 60 s + 0.03 s a frame of the lift's 420 s left the titles
  stay and `lift.title.why` says so.

### Sheets of cells (`engine/grid.py`, batch item `{grid: 1, src, t, w, h, top, ch, cols}`, 2026-12-24)
- **What for:** the caller's text-free copy measures letters by comparing the source with its cleaned copy, strip beside strip, 7-15 times a
  second, and finds the cuts on rows of 45 x 80 px frames: 9-55 sheets of 8-124 cells a video. As Creatomate renders that was 18-20 s a
  sheet in one queue for the whole account.
- **Out:** one grey PNG per item. Cell `j * len(src) + i` = the frame of `src[i]` at `t[j]`, scaled to cover `w` x `h`, `ch` rows of it from row
  `top` down; `t[j]: null` = black cells. All grids of a batch come from one pass over each video.
- **Same as Creatomate, measured** on five real jobs (155 sheets, 2026-12-24): 99 % of the pixels within 2-3 of 255 levels, every frame the
  same one. The caller's own measuring gave the same cuts and moves to the frame, and text masks that agree on 99 % of their area (the
  rest are borderline boxes, both ways).
- **Rules the match needed:** a cell pixel is the mean of a square of 2^floor(log2(1 / scale)) frame pixels around its centre (2 at half size, 16
  at a 24th, not 24); a square between two rows counts their parts; a file tagged BT.709 is read with BT.709 colours, one without a tag
  with BT.601.
- **Time:** 55 sheets of a 70 s video 30-37 s on 4 cores (half of it is packing the PNGs), against 16 minutes in the queue.

## Privacy (this repository is public)
Only code lives here: no media, no job data, no URLs, no texts. Jobs reach the runner as a record id; the worker reads
the job with repository secrets and prints step names, counts and timings only. No artifacts are uploaded.

## Run locally
```bash
pip install -r requirements.txt   # + ffmpeg
python3 worker/run_job.py --spec spec.json --work /tmp/erase --plate-only     # plate + check, no renders
CREATOMATE_API_KEY=… python3 worker/run_job.py --spec spec.json --work /tmp/erase   # full, output in /tmp/erase/out.mp4
python3 engine/endcard.py swap SRC.mp4 CARD.mp4 OUT.mp4 SHEET.jpg              # end-card swap, local files
python3 engine/vidloc.py PLAN.json SRC.mp4 /tmp/loc                              # end-card video localized (+ ffmpeg)
python3 worker/loc_job.py --spec job.json --work /tmp/loc                         # a loc stage, local files (+ node, playwright)
node playable/shot.js in.html out.jpg                                               # the picture of a playable (+ playwright)
python3 worker/media_job.py --body BODY.json --work /tmp/media --out /tmp/mix.wav  # an audio mix (downloads its sources)
python3 worker/media_job.py --body JOB.json --files MAP.json --work /tmp/media      # a batch {kind: batch, items}, local files
python3 worker/media_job.py --body JOB.json --answer ANSWER.json --work /tmp/media  # a job without a record, as the farm's second door runs it: hosts its files (FAL_KEY)
```
