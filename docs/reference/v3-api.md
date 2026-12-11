# v3 API dictionary

A compact reference to the public objects in `Reader_Object`, organised by
class. Signatures show the main arguments; `...` means additional options.
Properties are accessed without parentheses.

```{note}
This reference describes the current v3 development API. Some objects and
methods are newer than the code currently published on GitHub's `develop`
branch. Check that your checkout provides the named API before using it.
```

## Choose an object

| Task | Object |
| --- | --- |
| Discover snapshots in a simulation | [Simulation](#simulation) |
| Read original particle fields | [Snapshot / RawSnapshot](#snapshot-rawsnapshot) |
| Keep a particle selection aligned across readers | [ParticleSet](#particleset) |
| Analyse saved per-particle emission | [ParticleEmissionCatalogue](#particleemissioncatalogue) |
| Describe an instrument | [Telescope](#telescope) |
| Render a mock observation | [Observation](#observation) |
| Analyse or save an observed spectral cube | [SpectralCube](#spectralcube) |
| Register snapshots for gas-ID tracking | [TrackSnapshots](#tracksnapshots) |
| Inspect particle matches and histories | [ParticleTracks](#particletracks) |
| Access fields at a tracked epoch | [TrackedFields](#trackedfields) |
| Read existing PPP/PPV HDF5 cubes | [DataCube](#datacube) |

## Simulation

Discover snapshots and associated catalogue paths without loading particle
fields during discovery.

### Create

```python
Simulation(path, simulation_type="SIMBA", catalogue_dir=None, unit_inputs=None)
```

### Methods

| Method | Result |
| --- | --- |
| `snapshot(number)` | Lazy, cached `Snapshot` reader |
| `catalogue_path(number)` | Matching Octavius file path |
| `track_snapshots(numbers=None)` | `TrackSnapshots` collection |

### Properties

| Property | Meaning / units |
| --- | --- |
| `available_snapshots` | Discovered snapshot numbers |
| `snapshot_times` | Epoch metadata, including cosmic age in Gyr |
| `cosmology` | Simulation cosmology |
| `box_size` | Box side length in **comoving kpc** |

(snapshot-rawsnapshot)=

## Snapshot / RawSnapshot

`Snapshot` and `RawSnapshot` name the same class. Use it to read original
SIMBA particle fields.

### Create / open

```python
Snapshot(filename, unit_inputs=None)
read_RawSnapshot(filename, ...)
```

### Methods

| Method | Result |
| --- | --- |
| `read_gas_fields(rows, fields=..., ...)` | Physical gas arrays by field name |
| `conversion_factors(to_physical=True, to_units=True)` | Conversion factors |

### Attributes and properties

| Group | Names / units |
| --- | --- |
| Source files | `filename`, `files`, `header`, `snapshot_number` |
| Epoch | `redshift`, `scale_factor`, `hubble_param`, `cosmology`, `cosmic_time` (**Gyr**) |
| Box and conversions | `box_size_kpc` (**physical kpc**), `unit_inputs`, `unit_factors` |

### Particle accessors

Use `snap.gas`, `snap.stars`, `snap.dark_matter`, or `snap.black_holes`.
Each provides `get_fields(fields, rows=None)` to read **raw HDF5 arrays**.
The convenience property `snap.gas.temperature` reads temperatures for all gas
particles in **K**.

## ParticleSet

Keep an ordered gas selection linked to snapshot and emission readers.

### Create

```python
ParticleSet(raw_snap_rows, particle_ids, snap=None, emissioncat=None)
```

### Methods

| Method | Result |
| --- | --- |
| `with_sources(snap=None, emissioncat=None)` | New selection bound to readers |
| `get_quantity(name, line=None, to_unit=None, ...)` | Array aligned with the selection |

### Quantities and attributes

- Supported quantity names: `"InternalEnergy"`, `"Temperature"`, `"Luminosity"`.
- Selection attributes: `raw_snap_rows`, `particle_ids`.

## ParticleEmissionCatalogue

Read saved per-particle emission and prepare maps, spectra, profiles, and
line-ratio products.

### Open

```python
read_EmissionCatalogue(filename, verbose=False)
# Equivalent reader class:
ParticleEmissionCatalogue(filename, ...)
```

### Inspection and analysis methods

| Method | Result |
| --- | --- |
| `describe()` | Summary dictionary |
| `get_fields(field, line=None, selection=..., snapshot=None)` | Particle values |
| `make_map(line, field="luminosity", ...)` | Luminosity or surface-brightness map |
| `make_weighted_map(line=None, quantity="temperature", weighted_by="mass", ...)` | Weighted temperature or line-of-sight velocity map |
| `make_phase_diagram(selection=..., snapshot=None, bins=80)` | Density–temperature particle counts |
| `make_spectrum(line, velocity_edges_kms=None, wavelength_edges_angstrom=None, ...)` | Luminosity spectrum |
| `make_radial_profile(lines=None, bins=20, quantity="luminosity", ...)` | Spherical profiles |
| `make_line_ratio(profile, numerator=..., denominator=..., ...)` | Radial luminosity ratio |
| `make_line_ratio_map(numerator_map, denominator_map, ...)` | Pixel luminosity ratio |

### Plotting methods

Prepare a product with a `make_*` method, then pass it to its plotting method.

| Method | Result |
| --- | --- |
| `plot_map(image, ...)` | Map axes |
| `plot_phase_diagram(phase, ...)` | Phase-diagram axes |
| `plot_spectrum(spectrum, ...)` | Spectrum axes |
| `plot_profile(profile, ...)` | Radial-profile axes |

Public methods accept `verbose=True` for unit reporting.

### Fields

| Group | Field names |
| --- | --- |
| Particle identity | `snapshot_row`, `particle_id` |
| Geometry and motion | `position_kpc`, `velocity_kms`, `volume_cm3`, `smoothing_length_kpc` |
| Line emission | `luminosity_erg_s`, `volume_emissivity_erg_s_cm3` |
| Snapshot-backed aliases | `temperature`, `density` |

### Attributes

| Group | Names |
| --- | --- |
| Contents and diagnostics | `particle_count`, `line_labels`, `diagnostics[line]` |
| Provenance | `metadata`, `provenance`, `table_metadata`, `parameters_yaml` |
| Reference frame | `center_kpc`, `halo_center_kpc`, `bulk_velocity_kms`, `halo_bulk_velocity_kms` |
| Domain | `box_size_kpc`, `periodic` |

## Telescope

Describe an instrument independently of its observing target.

### Create

```python
Telescope(name, aperture_diameter, spectral_resolution, pixel_scale, ...)
```

### Methods

| Method | Result |
| --- | --- |
| `describe()` | Settings and units |
| `covers(wavelength_angstrom)` | Band-coverage flag or array of flags |
| `spectral_fwhm(wavelength_angstrom)` | Line-spread-function FWHM in **Å** |
| `spectral_sigma(wavelength_angstrom)` | Gaussian line-spread-function sigma in **Å** |

### Attributes and properties

| Name | Meaning / units |
| --- | --- |
| `name` | Instrument name |
| `aperture_diameter` | Aperture diameter in **m** |
| `spectral_resolution` | Resolving power **R = λ / FWHM** |
| `pixel_scale` | **arcsec/pixel** |
| `wavelength_range` | Observed wavelength limits in **Å** |
| `throughput`, `quantum_efficiency` | Dimensionless efficiency factors |
| `psf_fwhm` | Point-spread-function FWHM in **arcsec** |
| `read_noise` | **electron RMS/pixel/read** |
| `dark_current` | **electron/s/pixel** |
| `collecting_area_m2` | Geometric collecting area in **m²** |
| `velocity_fwhm_kms` | Instrumental velocity FWHM in **km/s** |

## Observation

Project saved emission into observed flux-density cubes, using the default
SIMBA cosmology.

### Create

```python
Observation(telescope, shape_px=..., velocity_edges_kms=..., ...)
```

### Methods

| Method | Result |
| --- | --- |
| `describe()` | Observing settings |
| `observe(catalogue, lines=..., rest_wavelengths=..., selection=..., ...)` | `SpectralCube` |

### Options and current limits

| Group | Options |
| --- | --- |
| Epoch and exposure | `redshift`, `exposure_time` (**s**) |
| Projection | `los_axis`, `center`, `velocity_frame`, `sky_center_deg` |
| Instrument response | `apply_psf`, `apply_lsf` |
| Thermal line width | `thermal_broadening`; also supply `snapshot=` and `atomic_masses_amu=` to `observe()` |

**Noise is currently disabled.** Detector-count factors are recorded in metadata.

## SpectralCube

Hold observed flux density in **`(channel, y, x)`** order.

### Create / open

Normally returned by `Observation.observe()`. To construct or reopen a cube:

```python
SpectralCube(windows, metadata)
read_SpectralCube(filename)
```

### Methods

| Method | Result |
| --- | --- |
| `cube[line]` | Single-line `SpectralCube` |
| `plot_slice(index=0, ...)` | Channel-map axes |
| `integrate_spectral_axis()` | Prepared map of integrated flux per pixel |
| `extract_spectrum(x, y)` | One pixel's spectrum dictionary |
| `save_fits(filename, overwrite=False)` | Saved FITS path |
| `SpectralCube.read_fits(filename)` | Restored cube |

### Attributes and properties

| Name | Meaning / units |
| --- | --- |
| `data`, `shape` | Single-line flux-density array and its dimensions |
| `line_labels` | Available line labels |
| `wavelength_axis` | Observed wavelength centres in **Å** |
| `wavelength_edges_angstrom` | Observed wavelength bin edges in **Å** |
| `spatial_extent` | Angular bounds in **arcsec** |
| `unit` / `units` | Flux density: **erg s⁻¹ cm⁻² Å⁻¹**, per spatial pixel |
| `metadata`, `diagnostics` | Observation provenance and per-line diagnostics |
| `wcs_header` | Existing Observation header metadata, when available |

Select **`cube[line]` before array analysis** for multi-line results.
FITS input/output uses explicit axes; celestial WCS is deferred.

## TrackSnapshots

Register complete, single-file snapshots and match gas IDs backward in time.

### Create

```python
read_RawSnapshots(files, unit_inputs=None)
# Equivalent reader class:
TrackSnapshots(files, ...)
```

### Methods

| Method | Result |
| --- | --- |
| `track_backward(selected_rows=..., current_snapshot=..., target_snapshots=..., ...)` | `ParticleTracks` |
| `clear_cache()` | Release gas-ID lookup arrays |

### Attributes and scope

- `files`: registered snapshot paths.
- Tracking currently supports **`ptype="gas"`**.
- Pass `expected_particle_ids=` to verify the starting selection.

## ParticleTracks

Returned by `TrackSnapshots.track_backward()`. Arrays follow the original
selected-particle order.

### Methods

| Method | Result |
| --- | --- |
| `describe()` | Matching counts by epoch |
| `get_fields(snapshot=..., fields=..., ...)` | `TrackedFields` |
| `plot_history(los_axis="z", center_kpc=None, n_samples=None, seed=None, ...)` | Comoving position-history axes |

### Attributes

| Name | Meaning |
| --- | --- |
| `particle_ids` | Original selected particle IDs |
| `current_snapshot` | Starting snapshot |
| `rows[snapshot]` | Matched snapshot rows; **`-1` means no match** |
| `found[snapshot]` | Flags indicating which particles were found |

## TrackedFields

Returned by `ParticleTracks.get_fields()`. This is a data container with
**no analysis methods**.

| Attribute | Meaning |
| --- | --- |
| `values` | Field name → masked array |
| `found` | Boolean flags indicating matched particles |
| `snapshot` | Snapshot path |

## DataCube

Read the existing **PPP/PPV HDF5 cube schema**. Use
[SpectralCube](#spectralcube) for the observed cubes returned by `Observation`.

### Open

```python
read_DataCube(filename)
# Equivalent reader class:
DataCube(filename)
```

### Methods

| Method | Result |
| --- | --- |
| `describe()` | Print cube summary |
| `get_diagnostics(lines=None)` | Per-line diagnostics |
| `get_fields(field, lines=None, selection=None)` | Voxel arrays |
| `get_statistics(field="luminosity", lines=None, ...)` | Value statistics |
| `get_radial_profile(lines=None, bins=20, ...)` | PPP spherical profiles |
| `plot_radial_profile(lines=None, bins=20, ...)` | Figure and axes |
| `plot(cube_type=None, lines=None, ...)` | Cube projection plots |

### Fields and attributes

- Fields: `"emission"`, `"luminosity"`, as available in the file.
- Attributes: `cube_type`, `axis_order`, `shape`, `line_labels`, `metadata`.
