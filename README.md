# data-visualization-toolkit

Interactive OpenCV-based C++ widgets for exploring image data, pixel-intensity
histograms, and 2D data/model plots — plus a small numerically-stable
statistics helper. Built as a lightweight substitute for a full GUI framework
when all you need is a window, a mouse, and a fast redraw loop.

## Features

- **`ViewBase`** — shared window/event plumbing on top of OpenCV's HighGUI:
  title management, a base-view/overlay redraw cache, and mouse-event
  dispatch (move, click, double-click, drag) that descendants override as
  virtual hooks.
- **`ImageView`** — pan/zoom image viewer with:
  - left-drag zoom with full undo/redo history, right-drag persistent ROI
    selection
  - grayscale false-coloring with any built-in OpenCV colormap (or a custom
    one), optional on-screen spectrum legend
  - raw-data association so statistics can be reported in the source data's
    native units rather than the rendered 8-bit image
  - both modal (`goModal`) and modeless (`startModeless` / `updateModeless`)
    event loops
- **`HistoView`** — a live histogram of an `ImageView`'s current viewport,
  with several interactive selection modes (intensity threshold/hysteresis,
  population threshold/hysteresis, box hysteresis) and raw-statistics
  reporting over the selected bins.
- **`PlotView`** — a simple XY plotter for one or more observation/model
  pairs: auto-fit axis ranges (or pinned ranges), residual-band shading,
  optional data labels, and live cursor readout of x/y and per-series
  residuals.
- **`Welford.h`** — a numerically stable (Neumaier-compensated) running
  mean/variance accumulator with an O(1) `merge()` for combining partial
  results, useful for streaming or parallel statistics.
- **`helpers.h`** — small `cv::Rect`/`cv::Point`/`cv::Size` utilities
  (`normrect`, `toString`, stream `operator<<`, colormap name lookup).

`DataVisualization.cpp` is a small demo/test driver: it loads a rectangular
CSV of numbers, displays it as a false-colorable image via `ImageView`, and
wires up `HistoView` and `PlotView` side by side, all driven from a single
keyboard-command loop (press `?` in the running app for the full key list).
It also includes an unrelated exponential-curve-fitting example
(golden-section search over a 2-parameter exponential model) exercised with
`-v`.

## Requirements

- C++17
- [OpenCV](https://opencv.org/) — developed against 4.12 (`opencv_world4120`);
  the code has no other external dependencies
- Windows + Visual Studio (the included `DataVisualization.vcxproj` targets
  the `v145` toolset). The source itself is portable OpenCV/STL and should
  build fine elsewhere with an equivalent project/CMake setup — none of it is
  Windows-specific.

## Building (Visual Studio)

1. Place (or symlink) an OpenCV distribution at `third_party/opencv` next to
   the solution, so that `third_party/opencv/include` and
   `third_party/opencv/lib` resolve — or edit the `IncludePath`/`LibraryPath`
   entries in the `.vcxproj` to point at your own OpenCV install.
2. Open the project in Visual Studio and build Debug/Release, x86/x64 as
   needed.
3. Make sure the matching OpenCV DLL (e.g. `opencv_world4120.dll` /
   `opencv_world4120d.dll`) is on `PATH` or next to the executable at runtime.

## Usage

```
DataVisualization.exe <path-to-csv> [-v]
```

- With just a CSV path: loads the file as a rectangular matrix of numbers
  (rows not starting with a digit are skipped), normalizes it to 8-bit, and
  opens the interactive image/histogram/plot demo. Press `?` in the image
  window for the full command list (zoom undo/redo, false-color toggles,
  histogram selection modes, plot overlay, etc.).
- With `-v` as the second argument: runs the exponential-fit example against
  the CSV instead, plotting each fit with `PlotView`.

## Status

This is an evolving personal toolkit — the API is reasonably settled for
`ImageView`/`HistoView`/`PlotView`, but expect rough edges (e.g. `Welford.h`
isn't wired into the demo app yet). Issues and PRs that build on this are
welcome.

## License

See [LICENSE](LICENSE). This project depends on OpenCV (Apache License 2.0)
but does not redistribute it.
