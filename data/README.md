# data/ (git-ignored)

Nothing in this folder except this README is committed. Never commit IQ recordings or other
large data.

| Path | What | How to get it |
|---|---|---|
| `data/tle/<group>.tle` + `.json` | Cached CelesTrak TLEs with fetch time, URL and SHA-256 | `leo-pnt tle update --constellation orbcomm` (re-downloads at most every 2 h) |
| `data/rec/*.sigmf-meta/-data` | SigMF IQ recordings (Week 3+) | `leo-pnt capture ...` |
| `data/gnss/` | RINEX / UBX logs for ground truth and GNSS fusion (Week 2+) | from a u-blox or phone logger |
| `data/vna/` | NanoVNA Touchstone files for antenna measurements (Week 3+) | measured by hand; metadata goes in git |

Small, checked-in test inputs live in `tests/fixtures/` instead (e.g. the Orbcomm TLE snapshot
used for offline tests).
