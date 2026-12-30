# The website

`article.html` holds the text. `build.py` puts in the figures, the links and the references, and writes the
finished page to `public/`:

```bash
python3 page/build.py
python3 -m http.server 8810 --directory page/public
```

It needs `rsvg-convert` (`brew install librsvg`) for the tab icon.

Each file in `figures/` draws one figure with the shapes in `kit.py`, which [KIT.md](figures/KIT.md) describes.
`data/` holds numbers measured on test recordings. `public/style.css` and `public/demo.js` are edited by hand;
`index.html`, `art.css` and `icon.png` are written by `build.py`.

`figures/readme.py` draws the pictures in the READMEs with the same shapes and writes them to `docs/img/`, each once
for light and once for dark mode.
