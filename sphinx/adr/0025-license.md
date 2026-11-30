# ADR-0025: catsim Is BSD-3-Clause, and Its Logo Is All Rights Reserved

## Status

Accepted 2026-11-30

## Context

catsim has been under the BSD 3-Clause License since 2025, and under LGPL-3.0 before that. The
license covered every file in the repository, its notice named the maintainer alone, and no ADR
recorded it. catsim's history holds commits by four outside contributors, from 2016 to 2021.

The logo, added to `sphinx/logo/` on 2026-11-22, fell under that license with the rest: anyone could
modify it and put it on their own project, as long as the notice came along. A logo is there to
identify catsim, and a modified copy, or the same mark on another project, passes for catsim.
Copies taken from `dev` while the logo was under the BSD 3-Clause License keep the permissions it
gave them.

irtlib, the package catsim builds on (ADR-0024), is under the same license, and its logo, drawn in
the same style, is outside it: all rights reserved, with permission to show it unmodified (irtlib's
ADR-0013).

## Decision

- catsim's code, tests and documentation are under the BSD 3-Clause License, with the notice
  `Copyright (c) 2015-2026, Douglas De Rizzo Meneghetti and the catsim contributors`, which the
  documentation site shows too. The root `LICENSE` holds the standard text, and `pyproject.toml`
  declares `license = "BSD-3-Clause"`, with `LICENSE` as its only license file. Files carry no
  license headers.
- Contributions come in under catsim's license, as GitHub's Terms of Service set for a repository
  that shows one (section D.6,
  https://docs.github.com/en/site-policy/github-terms/github-terms-of-service), with no contributor
  agreement or sign-off.
- The logo, the files in `sphinx/logo/`, is outside that license: all rights reserved, with
  permission to show it unmodified to refer to catsim. `sphinx/logo/LICENSE` states the terms.
  Neither the wheel nor the sdist holds a file of it.

## Consequences

- Anyone may use, change and redistribute catsim's code, in closed products too, as long as the
  notice stays, and nobody may use the names of its authors to promote what they derive from it.
- A contributor keeps the copyright of their contribution, and the notice covers it in every copy
  without naming them; git's history records who wrote what.
- Anyone may show the logo unmodified to refer to catsim, in a talk, a paper, a course or a badge
  saying that a project uses catsim. Any other use needs the copyright holder's written permission.
- A fork, and a forked documentation site, replaces the logo with one of its own.

## Alternatives Considered

- Keeping the logo under the BSD 3-Clause License: anyone could modify the logo and brand another
  project with it, and catsim's logo would carry fewer rights than irtlib's.
- A Creative Commons license for the logo, such as CC BY-ND 4.0: it forbids modified copies but
  lets anyone copy the unmodified files for any purpose, another project's branding included.
- Naming each contributor in the notice: an edit to `LICENSE` with every first contribution.
- A contributor agreement or a sign-off on every commit: work for contributors, for rights the
  BSD 3-Clause License already gives.
- Linking irtlib's ADR-0013 and writing none: irtlib's ADR records irtlib's decision, and catsim's
  license had no record of its own.
