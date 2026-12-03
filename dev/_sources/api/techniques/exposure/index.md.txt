# Exposure Control Techniques

An exposure control keeps items from being given so often that they become known to future
examinees, by deciding whether to administer each item the selector proposes. The engine asks its
control, {py:class}`~catsim.exposure.BaseExposureControl`, about every proposal. A declined item is
excluded from the session for the rest of its test, and the selector proposes again; a session with
no item left that the control accepts ends with `StopReason.NO_ITEMS`
({doc}`/adr/0011-exclusions-and-exposure-control`). A simulation counts every proposal,
administered or declined, so its result reports each item's proposal rate beside its exposure rate.

Selectors can also control exposure themselves, with an exposure cap ({ref}`selection-exposure-cap`)
or by choosing at random, as the {doc}`selection techniques </api/techniques/selection/index>`
describe. The {doc}`/extending` guide writes an exposure control of one's own.

```{toctree}
:maxdepth: 1

sympson-hetter
```
