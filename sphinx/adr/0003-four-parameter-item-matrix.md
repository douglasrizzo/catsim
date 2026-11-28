# ADR-0003: Items Are an n×4 Matrix of 4PL Parameters

## Status

Accepted 2026-11-25

## Context

The logistic models differ in which item parameters they vary: the 1PL only the difficulty $b$
(with one discrimination for every item), the 2PL also the discrimination $a$, the 3PL also the
guessing parameter $c$ and the 4PL also the upper asymptote $d$. Each is the 4PL with the parameters
it leaves out fixed at $a = 1$, $c = 0$ and $d = 1$. Calibration software writes the parameters its
model estimates, so item banks arrive with one to four columns.

A bank built without validation carries a NaN or out-of-range parameter into every value derived
from it: the probabilities, the information and each selector's scores come out NaN or wrong, with
no error.

## Decision

The item bank is irtlib's `ItemBank` (ADR-0024). Its rules are irtlib's ADR-0009: an n×4 matrix of
4PL parameters, one row per item with the columns $a$, $b$, $c$ and $d$, read from one to four
columns with the missing parameters at $a = 1$, $c = 0$ and $d = 1$, always validated, immutable,
and with its model reported as an `IrtModel`.

catsim's strategies read that matrix as the one shape of every model: none branches on the model,
checks the parameters again or slices the matrix's columns.

## Consequences

- One shape serves every model, so no function or strategy branches on the model. With $c = 0$ and
  $d = 1$ the 4PL's characteristic curve is exactly the 2PL's.
- A 1PL bank stores four columns and runs the 4PL formulas, a cost small next to selection and
  estimation.
- Every bank's parameters are valid, so the values derived and cached from them (ADR-0008) are
  finite and in range, and no strategy checks them.
- One bank serves any number of sessions, runs and processes, since nothing in it changes.

## Alternatives Considered

- A matrix as wide as its model, with each function dispatching on the width: every function and
  strategy would branch on the shape.
- Further columns for exposure or metadata: exposure belongs to a run or an application
  (ADR-0012), and the per-item inputs of techniques are arrays aligned with the rows (ADR-0004).
