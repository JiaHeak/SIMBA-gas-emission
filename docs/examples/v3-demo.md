# Interactive v3 demo

Explore the v3 Python API through the code, saved outputs, and figures in this notebook.
It covers snapshot fields, CGM selection, emission maps, spectra, radial profiles,
line ratios, velocities, and surface brightness.

{download}`Download the notebook <../../v3_interactive_demo.ipynb>` to run it in
Jupyter with your v3 checkout and the simulation files listed in its first code cell.
The documentation displays the saved run. The v3 API used here is under development.

```{note}
Some notebook descriptions differ from its saved code settings. The CGM selection
uses halo index 0. The first emission plots select `cat.line_labels[-3]` with a
reference wavelength of 6562.81 Å. The luminosity map spans ±1000 kpc with Gaussian
width 1 pixel. The spectra use a 600 kpc aperture and independently specified
wavelength bins. The first radial profile uses 128 bins.
Later comparisons explicitly select O VI and Hα. Use the code settings when
interpreting the saved plots.
```

```{include} ../_generated/v3-demo.md
:heading-offset: 1
:relative-images:
```
