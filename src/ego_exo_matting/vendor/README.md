`davis_metrics.py` is the official DAVIS metric implementation from:

https://github.com/davisvideochallenge/davis2017-evaluation

Revision: `ac7c43fca936f9722837b7fbd337d284ba37004b`.
Original path: `davis2017/metrics.py`. The command-line profiling example under
`if __name__ == '__main__'` was removed; metric functions are unchanged.
The upstream BSD 3-Clause license is retained in `LICENSE.davis`.

The project wrapper handles an empty union before calling IoU, returning the same
upstream-defined value of 1 without upstream's intermediate divide-by-zero warning.
Boundary tolerance is passed explicitly; the example experiment uses the official
DAVIS value `0.008` (a fraction of the image diagonal).
