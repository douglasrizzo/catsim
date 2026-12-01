---
title: Reject Boolean and string true abilities in SimulationResult, as simulate does
kind: fix
status: ready
priority: 3
effort: XS
blocked_by: []
raised_by: [simulation checks refactor (result-constructor-checks card)]
---

# Reject Boolean and string true abilities in SimulationResult, as simulate does

## Problem

`SimulationResult` converts its `true_thetas` with `numpy.array(..., dtype=float)`, so it accepts
Booleans and numeric strings and stores them as numbers. `simulate` rejects the same values with a
`TypeError`. A result built by hand, from the sessions an application ran, is an explicit input that
ADR-0009 asks catsim to check where it enters, and a column of Booleans passed as true abilities is
almost surely a mistake, such as the responses passed in the wrong argument.

## Evidence

On dev on 2026-11-30, with the sessions of a two-examinee run:

| `true_thetas` | `simulate` | `SimulationResult` |
|---|---|---|
| `[True, False]` | `TypeError: true_thetas holds bool values; true abilities must be real numbers` | accepted as `[1., 0.]` |
| `['0.5', '1']` | `TypeError: true_thetas holds <U3 values; true abilities must be real numbers` | accepted as `[0.5, 1.]` |

## What catsim has now

- `simulate` checks the true abilities in `_true_thetas` (`src/catsim/simulation.py`): a single
  number, the dtype (real numbers only), one dimension, not empty, then the checks it shares with the
  result.
- `SimulationResult.__post_init__` calls the shared check, `_finite_true_thetas`, which converts to
  float, checks the shape against the sessions and that every value is finite. It has no dtype check.

## Proposal

Give the result the same dtype check as `simulate`: reject Boolean, string and object arrays with a
`TypeError` whose message matches `simulate`'s. Move the dtype check into `_finite_true_thetas` if
both callers can share it without changing `simulate`'s messages.

## Tests

- `SimulationResult(..., true_thetas=[True, False])` and `true_thetas=["0.5", "1"]` raise
  `TypeError`; both pass on dev, so the test fails before the fix.
