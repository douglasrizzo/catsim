# API Reference

```{eval-rst}
.. automodule:: catsim
```

Each object is documented at its public import path. The core types come from {mod}`catsim`; the
strategies, their base classes and the helpers for custom strategies from
{mod}`catsim.selection`, {mod}`catsim.estimation`, {mod}`catsim.initialization`,
{mod}`catsim.stopping` and {mod}`catsim.exposure`; functions, with the types they take or return,
from {mod}`catsim.metrics` and {mod}`catsim.plot`. The technique pages document each strategy with
its method.

The item bank ({py:class}`irtlib.ItemBank`, with {py:class}`irtlib.IrtModel`), the item
response functions ({py:mod}`irtlib.irt`), the array types ({py:mod}`irtlib.typing`) and the
plots of items ({py:mod}`irtlib.plot`) come from irtlib, the item response theory package catsim builds on, whose
{external+irtlib:doc}`API reference <api/index>` documents them.

```{toctree}
:maxdepth: 2

engine
session
context
simulation
exposure
metrics
plot
exceptions
```
