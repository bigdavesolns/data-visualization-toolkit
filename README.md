# data-visualization-toolkit

Interactive OpenCV-based C++ views for exploring 2D numeric data: an image
viewer, a live histogram and a regression plot. They all run at the same
time, stay in sync, and share one event loop. On top of the views sit two
analysis modules: least-squares curve fitting with model selection, and
pixel classification. All the drawing is done with OpenCV's HighGUI. A
window, a mouse and a fast redraw loop are all the toolkit needs, so it
doesn't use a full GUI framework.

## Architecture at a glance

```
            ViewManager  ── owns/borrows views, pumps the message loop,
                 │          dispatches keys, toggles floating windows (`)
                 ▼
             ViewBase    ── one HighGUI window + mouse hooks + redraw cache
                 │          + a stack of FloatingWindows (caption, status, legends)
     ┌───────────┼──────────────┐
 ImageView   HistoView      PlotView
     ▲      (follows an         │
     │       ImageView)    RegressionView ── uses Regression.h
     │
ClassificationSession ── uses Classification.h (+ DIT, Welford)
```

### Window framework

- **`ViewBase`**: everything a view shares. That covers one HighGUI window
  with open/close/reopen (state survives closing), the title and a title
  add-on, and mouse-event dispatch to virtual hooks (move, click,
  double-click, drag-done). It also keeps a cached base view with a
  fast-redraw overlay for drags and cursor guides, plus a list of floating
  windows drawn over the content. Every view has a **caption** (top right)
  and a **status window** (bottom right), where hints, progress and key
  acknowledgements appear in place of console output.
- **`ViewManager`**: runs every view of the program. It creates views
  (`emplace<View>()`) or borrows them (`attach()`), updates them in the order
  they were added (so followers see changes in the same tick), and offers
  each key press to the views before handing unclaimed keys back to the
  program. It also provides `runModal()` and the global backtick key, which
  restores every floating window the user hid or hides them all for a clean
  picture.
- **`FloatingWindow` / `TextWindow` / `Legend`** (`FloatingWindow.h`): small
  boxes laid out over a view's content. A box can be docked to one of nine
  positions, where boxes sharing a dock stack without overlapping, or placed
  at a pixel offset. `TextWindow` handles rich text: coloured spans,
  per-line horizontal/vertical alignment, swatches, word wrapping, per-glyph
  colour decorators and click-to-toggle lines. `Legend` is a thin entry-based
  layer on top of it. A right click hides a box; the program and the user
  each have their own show/hide switch.

### Views

- **`ImageView`**: pan/zoom image viewer.
  - Left-drag zooms, with full undo/redo (Ctrl-Z / Ctrl-Y). Right-drag keeps
    a persistent selection and shows its raw-data statistics. Right-click
    reads out the raw value under the mouse.
  - False-colours grey images with any built-in OpenCV colormap (reversible)
    or a custom one, with an optional value-spectrum strip.
  - Raw-data association, so readouts and statistics come in the source
    data's own units rather than the 8-bit display values.
  - **Class map overlay**: a per-pixel label image blended over the picture at
    adjustable opacity, one colour per class. A clickable legend switches
    classes on and off.
  - Version counters (`getViewportVersion`, `getViewOptionVersion`) so any
    number of follower views can track it without consuming changes.
- **`HistoView`**: the 8-bit histogram of a followed `ImageView`'s viewport
  (or of a fixed image). It has six selection behaviours: auto, intensity
  threshold/hysteresis, population threshold/hysteresis, and box hysteresis.
  The selected range is coloured both here and in the followed image, and
  raw statistics are reported for the selected pixels. It can also show
  **class bands** (each bin tinted by its class) and overlay curves, such as
  mixture components in pixel counts.
- **`PlotView`**: auto-scaling XY axes holding any number of independent
  plots, each either a data set (line and/or markers, optional labels) or a
  function `y = f(x)`. Either axis can be pinned to a fixed range, and
  optional cursor guides show a live x/y readout. Protected hooks
  (`bounds()`, `buildBaseView()`, `cursorReadout()`, drawing blocks) make it
  a base for specialised plots.
- **`RegressionView`**: a `PlotView` that runs an interactive fitting session
  on one data series:
  - step through every model, or compare them all side by side and show the
    best one by AICc or BIC;
  - run the automatic iterative (stagewise) fit and step through its stages,
    or build a sum-of-components model by hand by keeping, undoing and
    clearing stages;
  - three display modes: data + model with shaded residual area, residual
    stems with a sign-runs count, and per-stage component curves with a
    clickable legend (hidden components drop out of the model shown).

### Analysis modules (no window code)

- **`Regression.h`**: least-squares fitting of 13 models: constant, linear,
  quadratic, cubic, exponential, logarithmic, power law, logistic,
  sinusoidal, damped sine, Gaussian, Gaussian + line and Lorentzian. Linear
  models are solved directly. Nonlinear ones use 1-D or 2-D searches over
  their nonlinear parameters, followed by Levenberg–Marquardt refinement.
  - Each fit reports R², adjusted R², AICc, BIC, Durbin–Watson, a
    Wald–Wolfowitz runs test on the residuals, a callable
    `std::function<double(double)>` and a readable equation.
  - `compare()` ranks fits by ΔAICc/ΔBIC with Akaike weights and lists the
    plausible alternatives.
  - `fitIteratively()` builds an additive model stage by stage on the
    residuals, with backfitting (model re-selection per component) and
    multi-start. It stops when the residuals look random, the runs stall,
    the criterion stops improving, or a stage limit is reached.
- **`Classification.h`**: assigns every pixel to one of 2–8 classes. Classes
  are always numbered from darkest to brightest.
  - *Intensity classes* from the histogram: exact multi-level **Otsu**
    (dynamic programming), a **Gaussian mixture on the histogram** (EM,
    class count chosen by BIC), or **one class per fitted peak** taken from
    a regression fit of the histogram.
  - *Feature clustering*: **k-means** (k-means++) or a diagonal **Gaussian
    mixture** (EM, BIC scan) on per-pixel features. The features are
    intensity, local mean, local standard deviation, gradient magnitude, DIT
    edge density and x/y position. A model is trained on a region (the
    viewport or a selection) and then applied to the whole image.
  - Per-class raw-data statistics (count, mean, standard deviation, min, max)
    via Welford accumulators.
- **`ClassificationSession`**: the keyboard-driven glue. It runs those
  methods on what an `ImageView` shows, publishes the class map, legend and
  caption on the image, draws class bands in the `HistoView`, and re-runs
  Otsu or the histogram mixture automatically as you zoom.
- **`DifferentialImageTransform.h`**: the DIT edge/texture map (blur,
  neighbour-difference, threshold), used for the edge-density feature, plus
  a standalone interactive explorer (`manualDIT`).
- **`Welford.h`**: a numerically stable (Neumaier-compensated) running
  mean/variance accumulator with an O(1) `merge()` for combining partial
  results.
- **`helpers.h`**: header-only utilities. It holds the verbosity switch and
  `status()` stream, `cv::Rect`/`Point`/`Size` helpers and stream operators,
  number formatting, a 16-colour categorical palette shared by regression
  stages and classes, and colormap names and lookup tables.

## The demo app

`DataVisualization.cpp` loads a CSV file as a matrix and explores it in three
synchronised views:

1. **Image** (always open): the data normalised to 8 bits and false-coloured,
   with raw values reported from the original matrix.
2. **Histogram** (`H`): follows the image's current zoom.
3. **Regression plot** (`M`): fits the first CSV row as `y(x)`, where x is the
   1-based column number. While the histogram is open, the plot shows **the
   histogram** instead and re-plots it as you zoom. Peak fits of the
   histogram can then become intensity classes (`P`).

A classification session runs over the image the whole time.

### Usage

```
DataVisualization [-v] <data.csv>
```

- Rows that don't start with a number (headers, comments, blank lines) are
  skipped. Short rows are padded with zeros, and cells that don't parse read
  as 0.
- `-v` / `--verbose`: also copy status text (progress, automatic reports,
  acknowledgements and extra detail) to the console. Without it, the console
  shows only what a key was pressed to print, and status text appears in
  each window's status box.

Press `?` for the full command list. A summary:

| Where | Keys |
|---|---|
| Program | `H` histogram view · `M` regression plot · `` ` `` show/hide every caption, legend and status box · `?` help · `Esc` quit |
| Image | `Ctrl-Z`/`Ctrl-Y` undo/redo zoom · `A` keep aspect · `C` false colour · `c` next colormap · `R` reverse it · `S` spectrum strip · `v` raw statistics · `p` zoom history · `space` colormap and viewport · `O` show/hide class map · `o` class-map opacity |
| Histogram | `1`–`5` selection behaviour · `s` selection statistics · `i` invert colouring · `x` clear selections · `b`/`f` background/foreground colour · `t` line thickness · `d` dots/lines |
| Regression | `m`/`n` next/previous model (or stage) · `r` cycle display mode · `F` compare all models · `I` iterative fit / stage mode · `B` AICc ↔ BIC · `k` keep stage · `u`/`U` undo one/all stages · `G`/`g` cursor guides |
| Classification | `T` Otsu · `Y` histogram mixture · `P` one class per fitted peak · `K` k-means · `E` Gaussian mixture · `J` next feature set · `W` next window size · `+`/`-` class count · `L` choose count by BIC · `X` per-class statistics · `Q` clear |

Mouse: left-drag zooms (image) or selects bins (histogram). Right-drag marks
a selection and right-click reads a value (image). Left-click a legend entry
to toggle it, and right-click any floating box to hide it.

## Requirements

- C++20 (the project is set to `stdcpp20`)
- [OpenCV](https://opencv.org/), developed against 4.12 (`opencv_world4120`).
  There are no other external dependencies.
- Windows + Visual Studio (the included `DataVisualization.vcxproj` targets
  the `v145` toolset). The source uses only OpenCV and the standard library,
  so it should also build elsewhere with an equivalent CMake or other build
  setup.

## Building (Visual Studio)

1. Place (or symlink) an OpenCV distribution at `third_party/opencv` next to
   the solution, so that `third_party/opencv/include` and
   `third_party/opencv/lib` resolve. Alternatively, edit the
   `IncludePath`/`LibraryPath` entries in the `.vcxproj` to point at your
   own OpenCV install.
2. Open the project in Visual Studio and build **x64** Debug or Release. Only
   the x64 configurations have the OpenCV include/library paths and
   `opencv_world4120[d].lib` set up. For Win32 builds, add them yourself.
3. At runtime, make sure the matching OpenCV DLL (`opencv_world4120.dll` /
   `opencv_world4120d.dll`) is on `PATH` or next to the executable.

## Using the views in your own program

```cpp
ViewManager views;
auto& image = views.emplace<ImageView>("image");
auto& histo = views.emplace<HistoView>("histo"); // added after the view it follows
image.setImage(display8u);
image.associateRawData(&rawData);
histo.setSource(&image);

image.open();
while (image.isOpen()) {
    const int key = views.processEvents();   // -1: no key, or a view took it
    if (key == 27) break;
    if (key == 'H') histo.toggleOpen();
}
views.closeAll();
```

`Regression.h` and `Classification.h` have no window code and can be used on
their own. For example, `regression::fit(samples, regression::Model::Gaussian)`
returns a `Result` whose `function` member can be passed straight to
`PlotView::addFunction`.

## Status

This is an evolving personal toolkit. The view framework (`ViewBase`,
`ViewManager`, floating windows) and the three core views are reasonably
settled. The regression and classification sessions are newer and may still
change. Issues and PRs that build on this are welcome.

## License

See [LICENSE](LICENSE). This project depends on OpenCV (Apache License 2.0)
but does not redistribute it.
