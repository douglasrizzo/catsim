# ADR-0022: Plotting Is an Optional Module With One Calling Convention

## Status

Accepted 2026-11-26

## Context

`catsim.plot` was catsim's only use of matplotlib, yet matplotlib was a required dependency. Its
functions had no common calling convention: some took an item's parameters as scalars, others put
`ax` first or took a `figsize` that applied only to a new figure, and they set a grid and a title
size over the caller's style.

catsim also drew plots of items, item sets and one examinee's likelihood, which need no adaptive
test. irtlib (ADR-0024) draws them in `irtlib.plot`, under its
{external+irtlib:doc}`ADR-0011 <adr/0011-plotting>`.

## Decision

- matplotlib is an optional dependency, installed with the `catsim[plot]` extra (ADR-0021), which
  also installs `irtlib[plot]`.
- `catsim.plot` draws what only an adaptive test has: sessions, exposure rates and simulation
  results. The plots of items and of one examinee's responses are irtlib's.
- `catsim.plot` is the only module that imports matplotlib. Importing `catsim`, or any other public
  module, never loads it, and import-linter contracts in `pyproject.toml` check both rules.
- Importing `catsim.plot` without matplotlib raises an `ImportError` that gives the install command.
- A plot function takes its data first, as plain catsim objects (a session, a simulation result or
  its exposure rates), then the item bank if it needs one, and its options as keyword-only
  arguments:

  ```python
  session_progress(session, item_bank, *, ax=None, title=None) -> Axes
  ```

- Every plot function draws on the axes the caller passes as `ax`, or on the axes of a new figure,
  and returns the axes it drew on. None takes a figure size.
- A plot draws one y scale; two quantities are two calls on axes the caller lays out.
- A plot that runs can share takes a `label`, so that runs drawn on one axes compare.
- A plot follows the caller's matplotlib style: the style sets the fonts, colours, title size and
  grid, and the functions set none of their own. A colour a function takes from the style's cycle
  is fixed when it is called.
- catsim ships no style. The documentation's figures use its own, `sphinx/_static/figures.mplstyle`,
  with fonts that ship with matplotlib.
- Plots label items by name (ADR-0004).

## Consequences

- A figure of a test or a run belongs in `catsim.plot`, and one of items in `irtlib.plot`: no other
  module can grow a plotting helper.
- A session plots the same way whether it comes from a simulation result or from an application.
- A caller sets how plots look with matplotlib's styles alone; without one, plots have no grid.

## Alternatives Considered

- matplotlib required: every installation pays for figures it never draws.
- Importing matplotlib inside each function: the error would surface at the first call, far from the
  missing installation.
- A separate plotting package: a second distribution to version and release for a few functions.
- Keeping the plots of items in catsim: two packages would draw the same curves, and drift apart.
- A second y scale on the right, for an item's two curves: it needs spine and grid rules of its own.
- Functions that take a result and a session index: they could not plot a session from elsewhere.
- A `figsize` argument: it does nothing when the caller passes `ax`, and `plt.subplots` provides it.
- Functions that set their own grid and title size: they override the caller's style.
- A style in the package or SciencePlots as a dependency, for a look only the documentation needs;
  SciencePlots calls matplotlib functions that 3.13 removes.
