# web/ — Docusaurus documentation site

**Purpose.** The project's public site. This is the live one; a second
scaffold (`website/`) was moved to `attic/` in the December 2026 cleanup.

**Status: active, still partly stock.** It carries real content —
`docs/showcase/` (memory, mining, superposition), `docs/downloads.md`,
`src/components/FractalChart.js`, `static/fractal_vis.html` — alongside
unremoved Docusaurus boilerplate.

## How to run

```bash
cd web
npm ci || npm install
npm start        # dev server
npm run build    # production build into web/build
```

CI builds this in the `web` job of `.github/workflows/ci.yml`.

## Gotchas

- **Stock scaffolding is still present**: the 2019–2021 sample blog posts
  (`blog/2019-05-28-first-blog-post.md` and siblings), the
  `docs/tutorial-basics/` and `docs/tutorial-extras/` trees, and the default
  `undraw_docusaurus_*.svg` images. Any of it may appear on the published site.
  Removing it is a clean, low-risk task.
- **The CI build step ends in `|| true`**, so a broken site does not fail the
  pipeline. Removing those suffixes repo-wide is deferred work.
- Site copy inherits claims from the older documentation — the mining
  reduction figures in particular are unsupported by the current code (see
  `docs/INDEX.md`). Check `python/CLAUDE.md` before repeating a number here.
- `deploy.ps1` is a Windows deploy script; `.github/workflows` does not call it.

## Related

`docs/` (the source documentation corpus; `docs/INDEX.md` is the map),
`attic/website/` (the retired duplicate scaffold).
