- `pp.doctor` reads how pinneapple is installed from its distribution metadata instead of guessing from the path: a
  source tree on `PYTHONPATH` is reported as not installed, and a directory that shadows the package is named. (#3645)
