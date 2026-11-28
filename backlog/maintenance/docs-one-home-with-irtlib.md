---
title: Review catsim's documentation against irtlib's, so that each topic has one home
kind: docs
status: ready
priority: 3
effort: M
blocked_by: []
raised_by: [maintainer on 2026-11-27]
---

# Review catsim's documentation against irtlib's, so that each topic has one home

## Problem

catsim's documentation was written while irtlib had no site, so some pages explain what irtlib's
site now documents. A topic explained in both places drifts, against the charter's one home per
topic (`sphinx/AGENTS.md`).

## Evidence

irtlib's site went live on 2026-11-28 (irtlib #42 to #44), with a page per method:
https://douglasrizzo.com.br/irtlib/dev/. catsim's pages link irtlib's objects and pages to it.

## What catsim has now

Candidates found while linking the two sites, not yet compared line by line:

- the Computation sections of the ML, MAP, EAP and WLE technique pages, which describe irtlib's
  search, grid and refinement, against irtlib's Ability Estimation pages
  (`methods/ability/{ml,map,eap,wle}`);
- the ML page's measurement of the search (about 38,000 responses), quoted from irtlib's Maximum
  Likelihood page;
- the standard errors on the estimator pages and the estimation index, against irtlib's pages;
- `sphinx/terms-and-notation.md` against irtlib's Terms and Notation page, for the IRT terms both
  define;
- the introduction's $P(\theta)$ and $I(\theta)$, which the charter keeps as teaching, against
  irtlib's Item Response Functions page.

## Proposal

The maintainer reads catsim's pages beside irtlib's and decides, topic by topic, what catsim keeps:
what a researcher choosing a CAT estimator needs on catsim's page (its behaviour in a test, its
parameters, catsim's departures), and what becomes a sentence and a link to irtlib's page (how
irtlib computes it). Then one PR applies the decisions and updates the charter's map.

## Tests

- `uv run --group docs sphinx-build -b html -W --keep-going sphinx sphinx/_build/html` builds with no
  warnings.
- No catsim page re-derives a formula or a numerical method whose home is irtlib's site.
