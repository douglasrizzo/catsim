---
title: One home for the candidate items of a step
kind: maintenance
status: needs-decision
priority: 3
effort: S
blocked_by: []
raised_by: [stochastic-curtailment stopper review]
---

# One home for the candidate items of a step

## Problem

Two functions compute the items of the bank that are neither administered nor excluded, with the
same mask:

- `catsim.selection.base.remaining`, which the selectors call, and which raises
  `NoItemsAvailableError` when no item is left;
- `catsim.stopping.base._remaining`, which returns an empty array instead, because a stopper that
  looks at the bank must not claim exhaustion (ADR-0010).

The stopping layer cannot import the selection layer: the import-linter `layers` contract in
`pyproject.toml` makes the strategy families siblings that never import each other. A change to
what makes an item a candidate, such as a new kind of exclusion, has to be made in both.

## What catsim has now

`catsim.stopping.base._remaining` is used by `MinInfoInBankStopper.stop`
(`src/catsim/stopping/bank.py`) and `StochasticCurtailmentStopper._to_come`
(`src/catsim/stopping/classification.py`); the planned predicted-SEM stopper
(`stopping/predicted-sem-stopper.md`) uses it too. The glossary calls these items the *candidate
items* $C$ (`sphinx/terms-and-notation.md`), and the selection helpers name them `candidates`.

## Proposal

1. **A `StepContext` member,** such as a `candidate_items` property returning the indices in
   ascending order, empty when none is left. `selection.base.remaining` calls it and raises on an
   empty result; the stoppers call it directly. The context layer sits below every strategy family,
   so both can import it. It is a public name on `StepContext`, which callers and custom strategies
   see.
2. **A private function in a lower layer,** such as `catsim.context._candidates`. No public name
   changes, but the strategy families import a private name across modules.
3. **Keep both copies.** Each is a few lines, and the tests of each family cover its own.

Recommendation: option 1, since a custom strategy needs the same set and would otherwise write its
own copy.

## Tests

- A context with administered and excluded items gives the indices of the others, in ascending
  order, and an empty array when every item is administered or excluded.
- The selectors and the stoppers that look at the bank keep their results.
