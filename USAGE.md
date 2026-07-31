# Usage Guide

Sorts a folder of photos into one folder per person, using face detection and
clustering. You do not tell it how many people to expect — it works that out.

New here? Start with [SETUP.md](SETUP.md).

## Quick start

```bash
.venv/bin/python sorter.py --input ~/Photos --output ~/SortedPhotos
```

Then open `~/SortedPhotos` and look at the `_face.jpg` cover image in each
folder to see who each cluster is.

## What you get

```
SortedPhotos/
├── person_01/          # largest cluster first
│   ├── _face.jpg       # cover: the highest-confidence face in this cluster
│   ├── TS_H8210.JPG
│   └── ...
├── person_02/
└── unknown/            # faces that matched nobody, in no other folder
```

Folders are numbered by size, so `person_01` is whoever appears most often.
The numbering is **not stable across runs** — changing `--eps`, or adding
photos, can renumber everyone.

**A photo appears in every folder whose person is in it.** This is intended: a
group shot of five people lands in five folders. It also means output can be
much larger than input — in a 73-photo test, 62 photos with faces produced 258
placements across 18 folders, roughly 4× the input size in `copy` mode. See
[Disk usage](#disk-usage).

`unknown/` only holds photos that appear *nowhere else*. A photo with one
clustered face and one unmatched face goes to that person's folder, not here.

## Options

| Flag | Default | What it does |
|---|---|---|
| `--input` | required | Folder to scan, searched recursively |
| `--output` | required | Where to write person folders |
| `--eps` | `0.5` | Clustering tightness. **The main dial** — see [Tuning](#tuning---eps) |
| `--min-samples` | `2` | Faces needed to form a person. Raise to suppress one-off strangers |
| `--min-face` | `40` | Ignore faces smaller than this, in pixels |
| `--det-size` | `640` | Detector input size. `1024` finds smaller/more distant faces, slower |
| `--mode` | `copy` | `copy`, `symlink`, or `move`. **See the warning on `move`** |
| `--cache` | `face_cache.pkl` | Where to store embeddings between runs |

### Tuning `--eps`

The single knob worth touching. It is the maximum cosine distance between two
faces for them to count as the same person. Lower is stricter.

Measured on a real 266-face set, to show the shape of the curve:

| `--eps` | People found | Unmatched faces | Behaviour |
|---|---|---|---|
| 0.3 | 22 | 22 | Too strict — splits one person across folders |
| 0.4 | 18 | 11 | |
| **0.45** | **18** | **8** | **Sweet spot for this set** |
| 0.5 | 17 | 8 | Merged two people into one 57-photo folder |
| 0.6 | 17 | 4 | |
| 0.7 | 13 | 3 | Clearly over-merging |
| 0.8 | 4 | 0 | 247 of 266 faces in one folder |
| 0.9+ | 1 | 0 | Everyone is one person |

Your numbers will differ, but the failure modes are the same at both ends. Note
how the collapse past 0.7 is sudden — if you see one enormous folder, `--eps` is
too high.

**How to tune efficiently:** run once to build the cache, then re-run with
different `--eps` values. Re-runs reuse the cached embeddings and take seconds,
because only the clustering step repeats.

```bash
.venv/bin/python sorter.py --input ~/Photos --output ~/Sorted-45 --eps 0.45
.venv/bin/python sorter.py --input ~/Photos --output ~/Sorted-50 --eps 0.50
```

Symptoms and fixes:

- **One person split across several folders** → lower `--eps`
- **Two people sharing a folder** → raise `--eps`... but check the covers first,
  since a single bad merge is often better fixed by lowering it and merging the
  folders by hand
- **Too much in `unknown/`** → raise `--eps`, or lower `--min-samples` to 1
- **Distant faces missed entirely** → raise `--det-size` to `1024` and lower
  `--min-face`; this changes detection, so delete the cache

## The embedding cache

Extraction is the slow part (~5.4 images/sec on an RTX 4070 for 27 MP photos);
clustering is near-instant. So embeddings are cached to `face_cache.pkl` and
reused.

**The cache is keyed only by filename — it does not track which photos or
settings produced it.** Delete it whenever you change anything upstream of
clustering:

- added, removed, or edited photos
- changed `--det-size`, `--min-face`, or the input folder
- upgraded `insightface` or the model

Changing `--eps` or `--min-samples` does **not** require deleting it — that's
the whole point.

```bash
rm face_cache.pkl
```

Forgetting this is the most likely way to get confusing results: you'll be
clustering a stale set of faces while believing you changed something.

## Placement modes

| Mode | Disk cost | Notes |
|---|---|---|
| `copy` | High — originals duplicated per person | Default. Safest |
| `symlink` | Near zero | Links break if you move or delete originals |
| `move` | None | **Broken for multi-face photos — see below** |

### Disk usage

In `copy` mode, a photo containing five people is copied five times. For
group-photo-heavy libraries the output can be several times the input. If that
matters, use `--mode symlink`, which gives the same folder structure at
negligible cost.

### ⚠️ `--mode move` is unsafe

`move` crashes on any photo containing more than one clustered face. The first
folder relocates the file; the second folder tries to move a file that is no
longer there:

```
FileNotFoundError: [Errno 2] No such file or directory: '.../TS_H8244.JPG'
```

This happens **partway through**, leaving photos scattered between the input
folder and a partial output tree. It is not a rare edge case — in the test set,
55 of 62 photos with faces had multiple faces, so it fails almost immediately.

Use `copy` or `symlink`. If you need to reclaim space, verify the output first
and delete the originals yourself.

## Supported formats

`.jpg` `.jpeg` `.png` `.bmp` `.webp` `.tiff` `.tif`

**HEIC/HEIF is not supported.** iPhone photos in `.heic` are skipped silently —
they aren't in the extension list, and the bundled OpenCV has no HEIF decoder
(it has libavif, which handles `.avif` only). Convert them first, or ask for
`pillow-heif` support to be added.

Video files (`.mp4` etc.) are ignored.

## Reading the output

Startup prints which execution provider is active — confirm it says
`CUDAExecutionProvider` if you expect GPU. Then:

```
Found 73 images              # matched the extension filter
Extracted 266 faces          # faces passing size + confidence checks
Found 18 distinct people     # clusters, excluding unmatched
person_01: 37 photos
...
unknown: 1 photos
```

`Found 73 images` counts files, not faces — photos with no detectable face are
included there but contribute nothing downstream.

## Known limitations

- **Posters, screens, and photos-of-photos are detected as faces.** In the test
  set a Jack Sparrow poster in the background became its own person folder. The
  detector isn't wrong; it just has no idea what's real.
- **Filename collisions drop photos.** Two files with the same name in different
  input subfolders map to one destination; the second is silently skipped.
- **Unreadable images are skipped silently**, with no message.
- Faces are judged at a maximum of 2500 px on the long edge; images are
  downscaled before detection for speed and VRAM.
