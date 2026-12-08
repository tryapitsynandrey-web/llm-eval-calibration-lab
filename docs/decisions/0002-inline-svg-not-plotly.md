# 0002 — Inline SVG and HTML charts instead of a chart library

**Context.** The report has two charts: a 3×3 matrix and one dot plot. A chart library adds megabytes of JavaScript, needs a CDN or a bundle, and makes accessibility harder to control.

**Decision.**
- The matrix is inline SVG.
- The dot plot is HTML rows positioned in percent, so labels stay readable on a 375 px screen.
- Every mark has a native tooltip, and every chart has a table view.

**Consequences.**
- The page is about 16 KB and works offline.
- Interactions are limited to hover and the table toggle. More complex charts would justify revisiting this.
