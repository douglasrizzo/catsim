---
title: Reserve the rights to catsim's logo, as irtlib reserves its own
kind: maintenance
status: ready
priority: 4
effort: XS
blocked_by: []
raised_by: [irtlib's license decision on 2026-11-29]
---

# Reserve the rights to catsim's logo, as irtlib reserves its own

## Problem

catsim's logo falls under catsim's BSD 3-Clause License, like every other file in the repository,
so anyone may modify it and use it in their own branding as long as the notice comes along. irtlib,
whose logo is drawn in the same style, keeps its logo outside its BSD 3-Clause License: all rights
reserved, with permission to show it unmodified to refer to irtlib (irtlib's ADR-0013 and its
`sphinx/logo/LICENSE`).

## What catsim has now

- `LICENSE`: BSD-3-Clause, `Copyright (c) 2015-2026, Douglas De Rizzo Meneghetti`, for the whole
  repository, and `license = "BSD-3-Clause"` in `pyproject.toml`.
- `sphinx/logo/`: the favicon, the horizontal, icon and stacked marks in light and dark, and the
  social preview, added on 2026-11-22.
- `README.md` shows the stacked logo and has no license section; no ADR covers the license.

## Proposal

- Add `sphinx/logo/LICENSE` with irtlib's terms, naming catsim: the files are
  `Copyright (c) 2026, Douglas De Rizzo Meneghetti`, all rights reserved, and not covered by
  catsim's BSD 3-Clause License; anyone may show them unmodified to refer to catsim; nobody may
  modify them, use them in another project's branding, or use them to suggest an endorsement.
- Add a license section to `README.md` that names the BSD 3-Clause License and the logo's exception,
  with absolute links.
- Record the decision in an ADR, as irtlib's ADR-0013 does, or link irtlib's.
- Check that neither the wheel nor the sdist ships `sphinx/logo/`, so that `license = "BSD-3-Clause"`
  stays accurate for the package.

## Tests

- `uv build`, then list the wheel and the sdist: neither holds a file of `sphinx/logo/`.

## Open Questions

1. Copies of the logo taken while it was under BSD-3-Clause, from 2026-11-22: the card assumes they
   keep that license's permissions, so the new terms govern the files from the change on.
