# ECRS 2026 S7 Submission Assets

This folder contains the ECRS 2026 S7 version of the Mira220 work:

- `abstract.md`: 200-300 word structured abstract for Sciforum submission.
- `poster.tex`: A0 portrait LaTeX poster source.
- `poster.pdf`: Compiled, visually checked A0 portrait poster.
- `references.md`: Full metadata for the selected multispectral archaeology references.
- `figures/`: Poster assets from the project presentation, Mira220 outputs, and matching calibrated MAPIR TIFFs.

## Positioning

The submission targets **S7. Remote Sensing for Cultural Heritage Protection**. It reframes the same Mira220 validation data as enabling evidence for low-cost, non-invasive archaeological prospection. The poster must not claim that archaeological features have already been detected experimentally; the current measured result is NDVI agreement with a calibrated MAPIR reference camera.

## Build

MiKTeX was installed with `winget` and provides `pdflatex` at:

```text
C:\Users\jayal\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe
```

If a new shell has not picked up MiKTeX on `PATH`, build from this directory with:

```powershell
& 'C:\Users\jayal\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe' -interaction=nonstopmode -halt-on-error poster.tex
```

Once MiKTeX is on `PATH`, this also works:

```powershell
pdflatex poster.tex
pdflatex poster.tex
```

or:

```powershell
latexmk -pdf poster.tex
```

Expected output: `poster.pdf`, A0 portrait. The current compiled PDF is one page.

## Source Checks

- ECRS poster specs: A0 portrait, 84.1 x 118.9 cm, 300 dpi, minimum font size 24.
- Metrics source: `C:\Users\jayal\droid-data\sessions\abstract_comparison_summary.md`.
- Background source: research materials supplied by the authors, supported by the validation outputs in this repository.
- Longitudinal Mira visible/NDVI images: slides 123-124 of the supporting presentation.
- Matching MAPIR NDVI images: calibrated RGN TIFFs from the 2026-06-04, 2026-06-05, and 2026-06-06 validation sessions, rendered with a fixed NDVI range of -0.2 to 0.7.
- Layout references: the organizer's A0 portrait template and the 2025 SPIE poster.
