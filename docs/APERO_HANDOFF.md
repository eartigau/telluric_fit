# Handoff: porting this telluric correction into APERO

You know APERO. This file tells you what this repository does, what to take from it, what to change, and what not to carry over. You decide where everything goes in APERO.

Written 2026-12-14. Everything here was developed and tested on **NIRPS, HE mode, fibre A**.

**Contents**

1. [The job](#1-the-job)
2. [Check you have the right code](#2-check-you-have-the-right-code)
3. [The seven steps at a glance](#3-the-seven-steps-at-a-glance)
4. [Conventions](#4-conventions)
5. [Static inputs](#5-static-inputs)
6. [Shared building blocks](#6-shared-building-blocks)
7. [Step by step](#7-step-by-step)
8. [Defects not to port](#8-defects-not-to-port)
9. [Parameters](#9-parameters)
10. [Acceptance tests](#10-acceptance-tests)
11. [Decisions that are yours](#11-decisions-that-are-yours)
12. [Out of scope](#12-out-of-scope)
- [Appendix A: joint water + sky fit, tested code](#appendix-a-joint-water--sky-fit-tested-code)
- [Appendix B: calling LBL's template](#appendix-b-calling-lbls-template)
- [Appendix C: reference values](#appendix-c-reference-values)

---

## 1. The job

Turn the scripts of this repository into seven APERO steps that take extracted e2dsff spectra (hot stars and science targets) and return telluric-corrected spectra plus one template per object.

The atmosphere is modelled explicitly with four absorbers: H2O, CH4, CO2 and O2. Each has a TAPAS transmission spectrum `T_m` and a strength, called its **exponent** `e_m`. The transmission of an exposure is

```
T = product over m of T_m ** e_m      (each term convolved to the instrument resolution)
```

An exponent of 1 is the TAPAS reference atmosphere at zenith, so the exponents of the dry gases (CH4, CO2, O2) are close to the airmass.

- On **hot stars** all four exponents are fitted.
- On **science targets** the three dry exponents are predicted from airmass, pressure, temperature and date. Only water is fitted, together with the OH sky emission.

The order of the steps and their content were decided by the project owner (Étienne Artigau). Please do not reorder or merge them without asking.

## 2. Check you have the right code

Use branch `main` at commit **`19b3f7e` or later**. Anything up to `850996d` is the wrong code.

| Commit | Content |
|---|---|
| `fa4f70a` | noise model of the exponent fit |
| `19b3f7e` | CO2/CH4 swap fixed, morning data in the residual maps |

`git show <commit>` shows each change on its own. To check your copy, run these from the repository root. Each must print at least one line:

```bash
grep -n "def spectrum_variance" tellu_tools.py                      # noise model of the exponent fit
grep -n "def extracted_readnoise" tellu_tools.py
grep -n "co2_vmr = expo_optimal\[2\]" smart_fit.py                  # CO2/CH4 swap fixed
grep -n "co2_vmr = expos\[2\]" predict_abso.py
grep -n "tbl\['CO2_VMR'\] = tbl\['EXPO_CO2'\]" compil_stats.py
grep -n "tbl\['SUNSETD'\] > 5.0" residuals.py                       # morning data, not evening
```

Corrections already in that code:

| Correction | Where |
|---|---|
| Noise model: each pixel difference is divided by its own error (photon + readout) | `tellu_tools.py`: `spectrum_variance`, `extracted_readnoise`, `optimize_exponents` |
| CO2 and CH4 abundances no longer computed from each other's exponent | `smart_fit.py`, `predict_abso.py`, `compil_stats.py` |
| Residual maps of dry-gas pixels use morning data | `residuals.py` |

Everything in [section 8](#8-defects-not-to-port) is **still wrong** in the code and must be fixed during the port.

Line numbers below are for commit `19b3f7e`. If they have moved, search for the function name.

## 3. The seven steps at a glance

| # | Step | Runs on | Reads | Writes | Source here | Work |
|---|---|---|---|---|---|---|
| 1 | `mk_tellu` | each hot-star spectrum | e2dsff | residual spectrum + one table row | `smart_fit.py` | port, small changes |
| 2 | `mk_tellu_model` | all hot stars | table of step 1 | dry-gas model | `compil_stats.py` | rewrite, much shorter |
| 3 | `mk_tellu_residual` | all hot stars | residual spectra of step 1 | per-pixel correction maps | `residuals.py` | port, small changes |
| 4 | `fit_tellu`, pass 1 | each science spectrum | e2dsff, steps 2 and 3 | corrected spectrum | `predict_abso.py` | rewrite around Appendix A |
| 5 | `mk_template` (1) | each object | spectra of step 4 | template | LBL | new wrapper, Appendix B |
| 6 | `fit_tellu`, pass 2 | each science spectrum | e2dsff, steps 2, 3 and 5 | **final corrected spectrum** | same code as step 4 | one extra input |
| 7 | `mk_template` (2) | each object | spectra of step 6 | **final template** | same code as step 5 | none |

```
hot stars --> 1 mk_tellu --+--> 2 mk_tellu_model -----+
                           |                          |
                           +--> 3 mk_tellu_residual --+
                                                      v
science ------------------------------------> 4 fit_tellu (1) --> 5 mk_template (1)
   |                                                                     |
   +------------------------------------> 6 fit_tellu (2) <--------------+
                                                |
                                                +--> 7 mk_template (2)
```

Step 6 starts again from the **original** e2dsff, not from the output of step 4. The only thing pass 1 hands to pass 2 is the template.

Closest counterparts I found in APERO (branch `v0.8.running`, `fc56edf98`). This is a starting point, not a recommendation:

| Step | Recipe (`_nirps_he`, `_nirps_ha`, `_spirou`) | Functions in `apero/science/telluric/` |
|---|---|---|
| 1 | `apero_mk_tellu` | `gen_tellu.tellu_preclean`, `mk_tellu.calculate_tellu_res_absorption` |
| 2 | none found | |
| 3 | `apero_mk_model` | `mk_tellu.make_trans_model` (linear in water and "others", per pixel) |
| 4, 6 | `apero_fit_tellu` | `gen_tellu.tellu_preclean`, `gen_tellu.clean_ohline_pca`, `fit_tellu.calc_res_model` |
| 5, 7 | `apero_mk_template` | `template_tellu.*`, to be replaced by LBL's code |

Main differences from APERO's current scheme: four absorbers instead of water + "others", dry gases predicted and not fitted on science targets, a fit on pixel-to-pixel differences in units of their noise instead of a CCF, water and sky fitted together, and LBL's template.

## 4. Conventions

Getting one of these wrong gives plausible but biased results. Two of them already caused errors in this repository.

| Item | Convention |
|---|---|
| Molecule order | **`[H2O, CH4, CO2, O2]`**, everywhere (`MOLECULES` in `tellu_tools_config.py`). Use names instead of indices if you can. |
| Main-absorber map | 0 = H2O, 1 = CH4, 2 = CO2, 3 = O2, 4 = none |
| Flux | electrons, as in the e2dsff, not blaze-corrected. The noise model needs electrons. |
| Wavelength | nm. The observed grid is in the observatory frame, the solution of the exposure (nightly). |
| Reference grid | `waveref`, 75 orders x 4088 pixels. Absorption grid, sky components, residual spectra and maps all live on it. |
| Airmass `X` | mean of `ESO TEL AIRM START` and `END` |
| Pressure `P` | mean of `ESO TEL AMBI PRES START` and `END`, in hPa. Reference `P0 = 772.77` hPa (TAPAS `PAMBIENT`). Always used as **`P / P0`**. |
| Temperature | `ESO TEL AMBI TEMP` + 273.15, in K, always used as `theta = temperature / 273.15`. `T` alone is always the transmission. |
| Date | `MJDMID` |
| Morning | more than 5 hours after sunset (`delay_since_sunset`, `tellu_tools.py:1345`) |
| S/N | `EXTSN060` |
| Normalised exponent | `e / (X * P / P0)`. Close to 1 for dry gases. |
| BERV | km/s in the headers, m/s in LBL |
| Doppler shift | always relativistic: ratio `sqrt((1 + v/c) / (1 - v/c))` |
| Speed of light | from `astropy.constants`, never typed in |

Units are mislabelled in some header comments written by this code: pressure is in hPa (not kPa), `H2OCV` is in mm (not cm), `VMR_CH4` is in ppb (not ppm). The values are right.

## 5. Static inputs

| Input | Shape or content | Where it comes from | Depends on the instrument |
|---|---|---|---|
| `LaSilla_NIRPS_tapas.fits` | table: wavelength (920 to 2000 nm, 500 m/s step), H2O, CO2, CH4, O2 | TAPAS, La Silla, zenith. The `O2` column is O2 multiplied by O3, N2O and NO2. | site only |
| TAPAS header values | `PAMBIENT` 772.77 hPa, `VMR_CO2` 421.219 ppm, `VMR_CH4` 1852.29 ppb, `H2OCV` 6.689 mm | same file | site only |
| Resolution map | `E2DS_FWHM` [km/s] and `E2DS_EXPO`, per pixel | APERO: `C7A164F31A_pp_e2dsff_A_waveref_res_e2ds_A.fits` | yes |
| `waveref.fits` | reference wavelength solution | APERO calibration | yes |
| Blaze | per pixel | APERO: `07337C08CA_pp_blaze_A.fits`, one blaze for all. In APERO, use the blaze of the exposure. | yes |
| `sky_pca_components.fits` | 10 x 306600 (75 x 4088 flattened) | made by `mk_sky_pca.py`, see below | yes |
| Hot-star list | 49 names | `hot_stars` in `telluric_config_nirps.yaml` | no |
| Main-absorber map | 75 x 4088 integers | end of `compil_stats.py`. Depends on TAPAS and `waveref` only, not on the observations: make it once. | yes |

APERO already has its own TAPAS file (`tapas_all_sp.fits.gz`), resolution maps, reference wavelength solution and blazes. Use those where they hold the same information, but keep the four molecules separate.

**Files that are not in this repository.** Ask the project owner for them if you cannot see these paths:

| File | On the laptop, under `/Users/eartigau/Projets/pRV/telluriques/telluric_fit_home/` |
|---|---|
| TAPAS table | `LaSilla_NIRPS_tapas.fits` |
| Sky components | `sky_NIRPS/sky_pca_components.fits` |
| Script that made them | `telluric_fit_old/mk_sky_pca.py` |
| Test spectra of Appendix C | `hotstars_NIRPS/` |
| Science test spectra | `scidata_NIRPS/PROXIMA/` (700 e2dsff) |

The resolution map, `waveref.fits` and the blaze are **missing on the laptop**. They should be on the cluster fir, in the `calib_NIRPS/` folder of the `project_path` given in `telluric_config_nirps.yaml` (not checked). You may prefer the ones in APERO's own calibration database.

**Sky components.** `mk_sky_pca.py` reads e2dsff frames of the sky, puts them on `waveref`, removes a low-pass per order, keeps pixels in sky lines (3 sigma, dilated by 3 pixels) and runs a 10-component EMPCA, separately in 950-1400 nm and 1400-1900 nm. Outside sky lines the components are zero.

**Main-absorber map.** At each pixel, the absorber with the lowest raw TAPAS transmission at exponent 1, or "none" if all four are above 0.95.

## 6. Shared building blocks

Write these once and call them from every step. The dry-gas model in particular must be **one function**, used both to fit (step 2) and to predict (steps 4 and 6): the pressure error of section 8 came from writing it twice.

### 6.1 Absorption grid

Source: `precompute_absorption_grid` (`tellu_tools.py:1979`), `variable_res_conv` (1827), `get_interpolated_absorption` (2161), `get_transmission_weights` (350).

For each molecule and each exponent of a list: interpolate the TAPAS transmission on `waveref`, raise it to the exponent, convolve it with the resolution map, and compute a weight between 0 and 1 for each pixel. Between two exponents, interpolate linearly in `log(e)`. To get an exposure's transmission, interpolate each molecule on the exposure's wavelengths and multiply. Weights multiply too.

The weights express which pixels can be trusted:

- a sigmoid that falls to 0.5 at transmission `depth_max` (width 0.02);
- zero from any pixel under `depth_saturated` outwards until the transmission is back above `reject_saturated`.

A weight under 0.5 means the pixel is rejected (NaN) in every output.

**Changes to make:**

- Water exponents must start at **0.02**, not 0.2: `0.02 * 1.1 ** np.arange(74)`. Reason in [section 8, item 4](#8-defects-not-to-port). The grid goes from 92 to 116 spectra (about 550 MB in double precision).
- The current code computes a spectrum at the exact exponent but stores it under the exponent **rounded to 3 decimals**. That is harmless at 0.2 (under 0.1%) but is an error of up to 1.4% near 0.02. Keep the exact value.

### 6.2 Noise model

Source: `spectrum_variance` (`tellu_tools.py:2413`) and `extracted_readnoise` (2444).

```
variance = max( smooth3(S) + readnoise**2 , 1 )        [e-^2]
readnoise = 5.0 * EFFRON                               [e-], EFFRON from the header, 12 if absent
```

- `S` is the raw extracted flux, before sky subtraction and before any normalisation.
- `smooth3` is a 3-pixel running mean. With the raw flux, a pixel that fluctuates low would get a smaller error and more weight.
- The factor 5.0 turns `EFFRON` (per detector pixel) into the readout noise of an extracted pixel. It was **measured on 40 NIRPS HE hot-star frames** (16-84% range 4.5 to 5.1). It must be measured again for HA and for SPIRou.

### 6.3 Fit metric

Source: `optimize_exponents` (`tellu_tools.py:2450`).

For a trial transmission `T`:

```
c    = S / T                              corrected spectrum
s    = sqrt(variance) / T                 its error
d[i] = (c[i+1] - c[i]) / sqrt(s[i+1]**2 + s[i]**2)
metric = weighted standard deviation of d
```

The right exponents make the corrected spectrum smooth, so they minimise this scatter. Because `d` is in units of its own error, **a perfect correction gives a metric of 1**. On real spectra 1.05 to 1.20 is good.

The denominator is essential. Dividing by `T` amplifies the noise in the lines, so without it the scatter grows with the exponent whether or not the lines are well removed, and the fit stops at too little absorption.

The weight of a pair of pixels is the product of:

- the line weight, the lower of the two pixels (6.1);
- the blaze, divided by its 90th percentile in the order, and zero where that is under 0.3;
- an outlier weight per order, `1 / (1 + exp(n - 6))`, where `n` is the deviation in robust sigmas (half of the 16-84% range).

Only 980 to 1800 nm is used. Line weights are **held fixed** during a minimisation, then updated, and the fit is repeated until the exponents move by less than 0.5% (6 rounds at most).

The metric does not change if an order is multiplied by a constant, so nothing needs to be normalised before the fit.

### 6.4 Dry-gas model

New. One function that returns the model vector for given observing conditions:

```
ln[ e / (X * P/P0) ] = a0 + a1*t + a2*cos(phi) + a3*sin(phi) + a4*ln(X) + a5*ln(theta) + a6*ln(P/P0)

t     = (MJD - 60000) / 365.24
phi   = 2*pi*MJD / 365.24
theta = ambient temperature [K] / 273.15
```

Seven coefficients per gas, for CH4, CO2 and O2. It is linear in the coefficients, so it is solved directly, without starting values. Water is not modelled.

## 7. Step by step

### Step 1: `mk_tellu`

**On each hot-star spectrum.** Source: `process_single_hotstar` (`smart_fit.py:106`).

1. Read the e2dsff, its header, its wavelength solution and its blaze. Get airmass, pressure, temperature, hours since sunset and S/N (`update_header`, `tellu_tools.py:1160`).
2. Compute the variance from the raw flux (6.2).
3. Fit the four exponents one at a time, in the order H2O, CH4, CO2, O2, with the other three held. Start the dry gases at the airmass. Bounds: dry gases within 10% of the airmass, water from 0.02 to 20.
4. **Change:** repeat step 3 until no exponent moves by more than 0.5%. The current code goes through the four only once.
5. **Change:** for water, scan the metric over the whole range, then refine around the best point, as in Appendix A. Do not start a simplex at 1.0.
6. Divide each order by its 90th percentile, then by `T`.
7. Subtract a running median (150 km/s) and fit the sky components to what is left, where the line weight is at least 0.5 (`sky_pca_fast`, `tellu_tools.py:719`). Subtract that sky.
8. Divide by the blaze, resample on `waveref`, take the natural log, and set pixels with a weight under 0.5 to NaN.

**Write** the log residual spectrum (75 x 4088), the exponents in its header, the per-order noise table (`make_noise_table`, 2779), and one table row with: file, star, `MJDMID`, airmass, pressure, temperature, humidity, hours since sunset, S/N, BERV, the four exponents, the final metric, and a flag for any exponent at a bound.

**Drop:** plots, `input()` prompts, the `scp` from rali, the process pool and its retry logic.

### Step 2: `mk_tellu_model`

**On the table of step 1.** Source: `compil_stats.py`, for the selection only. The non-linear fits, the conversions to ppm and the figures are not needed.

1. Keep hot stars of the config list with airmass up to 2 and S/N of at least 100.
2. For **O2**, two more conditions: the spectrum was taken in the morning, and its normalised O2 exponent is between 0.92 and 1.08. O2 emission in twilight fills the absorption lines and makes the exponent too small.
3. Fit the seven coefficients of 6.4 for each gas by least squares. Reject points beyond 4 robust sigmas and repeat until none is rejected.

**Write** the coefficients, their covariance, the number of spectra, the scatter, and the range of dates, airmass, temperature and pressure covered, so that step 4 can warn when it extrapolates.

### Step 3: `mk_tellu_residual`

**On the residual spectra of step 1, order by order.** Source: `_process_single_order` (`residuals.py:88`).

1. Keep hot stars of the config list with a water exponent under 7. Set to NaN the pixels where the product of the four raw TAPAS transmissions is under 0.3. Subtract the median of the order.
2. For each star, remove its own spectrum:
   - shift all its spectra to the star's frame with the BERV, and take their median;
   - remove from each spectrum a straight line in wavelength relative to that median, then take the median again;
   - smooth it (11-pixel median, then Savitzky-Golay of 101 pixels, order 3), shift it back and subtract it.
3. Remove from each spectrum what is left at low frequency (`savgol_filter_robust`, 101 pixels, order 3, 5 sigma).
4. At each pixel with at least half of the spectra valid, fit a straight line `a + b * d` with rejection at 3 sigma:

| Main absorber at the pixel | `d` | Spectra used |
|---|---|---|
| H2O or none | water exponent | all |
| CH4 or CO2 | airmass | morning |
| O2 | airmass | morning, and normalised O2 exponent between 0.92 and 1.08 |

5. Compute the scatter around that line at each pixel (half of the 16-84% range), and its smooth envelope (11-pixel median, then Savitzky-Golay of 101 pixels, order 3).

**Write** four maps of 75 x 4088: `a`, `b`, scatter, envelope. All are in natural log of the flux.

**Changes:** use the hot-star list of the config file (the code uses 11 hard-coded names), apply the O2 limits, and compute the scatter on the same spectra as the fit (the code uses all of them).

### Step 4: `fit_tellu`, pass 1

**On each science spectrum.** Replaces `process_single_file` (`predict_abso.py:504`).

1. Read the e2dsff, header, wavelength solution and blaze. Compute the variance (6.2).
2. Predict the CH4, CO2 and O2 exponents with the model of step 2. **They are not fitted.**
3. Fit water and sky together with the code of [Appendix A](#appendix-a-joint-water--sky-fit-tested-code), with `star=None`. For a trial water exponent and fixed weights, the square of the metric is quadratic in the sky amplitudes, so they come from a linear solve. The only search is in one dimension, over the water exponent. There are 20 sky amplitudes: 10 in 950-1400 nm and 10 in 1400-1900 nm.
4. Correct, with the maps of step 3 resampled on the exposure's wavelengths:

```
C = (S - sky) / ( T * exp(a + b*d) )        d = airmass or water exponent, as in the table of step 3
```

   Where `a` or `b` is not defined, use 0 for `a + b*d`. Where `abs(a + b*d)` is above e (2.718), set the pixel to NaN.

5. Set to NaN: pixels with a line weight under 0.5, pixels whose step 3 scatter is over 2 times its envelope, and pixels where the sky is brighter than the star (`sky > S - sky`).

Source for 4 and 5: `apply_post_correction` (`predict_abso.py:347`) and the end of `process_single_file`.

**Write** a file that LBL can read, built from the e2dsff alone:

| Extension | Content |
|---|---|
| `FluxA` | corrected spectrum `C`, still with the blaze, with the **full e2dsff header** plus the exponents, the metric and the pass number |
| `WaveA` | wavelength solution used |
| `BlazeA` | blaze used |
| `Recon` | `T * exp(a + b*d)` |
| `SKYCORR_SCI` | sky that was subtracted |

**Drop:** `get_velo` (velocity by cross-correlation), `fetch_template` and the synthetic models, `clean_template_ratio`, APERO `Template_s1dv` files, and the need for an existing `t.fits`. None of them has a use in the new scheme.

### Step 5: `mk_template` (1)

**On all the step 4 spectra of an object.** Call LBL as in [Appendix B](#appendix-b-calling-lbls-template).

The template comes out in the **barycentric frame with the systemic velocity still in it**. It is corrected for BERV only. So step 6 needs the BERV and nothing else.

Save the number of spectra and the **BERV range** in the template header. They decide how far it can be trusted (see step 6).

### Step 6: `fit_tellu`, pass 2

**Same function as step 4**, starting again from the original e2dsff, with one more input: the star.

1. Evaluate the template of step 5 at the exposure's wavelengths:

```
star(wave) = template( wave * sqrt((1 + BERV/c) / (1 - BERV/c)) )
```

2. Give it to the fit (`star=` in Appendix A). The metric is then computed on `(S - sky) / (star * T)`, with the error divided by `star * T` too. No velocity search and no scaling per order are needed, since the metric ignores constant factors.
3. Pixels where the template is NaN are left out of the **fit**. They are still corrected in the output.
4. Divide the output by `T` and the residual correction only, **not by the star**.

**Warning to raise.** When all the spectra of an object have nearly the same BERV, the telluric residuals of pass 1 stay fixed in the star's frame, enter the template, and pass 2 divides them out. The metric does not show it. Measured on Proxima:

| Spectra in the template | BERV range | Water error after pass 2 (median / worst) | Metric |
|---|---|---|---|
| 5 | -21.1 to +21.5 km/s | -0.2% / 0.8% | 1.10 |
| 10 | -21.0 to +21.4 km/s | +0.1% / 0.7% | 1.14 |
| 5 | -0.6 to +0.9 km/s | -0.2% / 1.5% | 1.12 |
| 5 | -20.1 to -19.9 km/s | **+4.6% / 7.6%** | 1.12 |

The BERV range matters, the number of spectra much less. Flag such objects. The threshold is still to be set on more targets.

### Step 7: `mk_template` (2)

Same call as step 5, on the step 6 spectra. No third pass is needed: on 42 Proxima spectra it changed the water exponents by 0.25% (scatter).

## 8. Defects not to port

| # | Defect | Where | What to do |
|---|---|---|---|
| 1 | **Pressure ratio inverted**: the fit uses `P0/P`, the prediction `P/P0`. Biases the prediction by about 0.2%. | `compil_stats.py:451` vs `compute_initial_exponents`, `predict_abso.py:230` | one function for both (6.4) |
| 2 | **Eleven hot stars hard-coded** for the residual maps, 49 in the config. It dropped 721 of 3,732 spectra. | `hotstar()` in `tellu_tools.py:1256`, list in `tellu_tools_config.py` | use the config list |
| 3 | **O2 in twilight**: "morning" includes dawn. 392 of the 1,043 O2 fits at the lower bound are morning spectra. | `residuals.py` | O2 limits of step 3 |
| 4 | **Water fit fails on dry nights.** Under 0.2 the grid returns the same spectrum for every exponent, so the metric is flat and the simplex runs to 0.001. This hit 184 of 3,732 hot-star fits, on 39 of 518 nights, and even spectra whose true exponent is 0.25. | `EXPO_GRID_CONFIG`, `optimize_exponents` | grid from 0.02 **and** a scan before the refinement. Both are needed. |
| 5 | Molecule labels of the summary plots in the wrong order | `residuals.py:650` | order of section 4 |
| 6 | NIRPS hard-coded: `DEFAULT_INSTRUMENT`, default arguments, ESO keywords in the science step, calibrations read when the module is imported | `tellu_tools.py:176` and others | pass the instrument explicitly |
| 7 | Stale results reused: outputs are skipped if the file exists, maps if they are newer than the spectra, the table if its number of rows matches | all scripts | APERO's own bookkeeping |
| 8 | `DeprecationWarning` and `FutureWarning` turned into errors for the whole process, on import | top of `smart_fit.py`, `predict_abso.py`, `compil_stats.py`, `residuals.py` | leave out |
| 9 | `compil_stats.py` is a script that runs on import. `residuals.py` is mostly one too. | | take functions, not files |
| 10 | Speed of light typed in as a number | several files | `astropy.constants` |

**Files with nothing to port:** `datashare.py`, `sync_*`, `slinky_tools.py`, `wrap_slinky_proxima.py`, `run_pipeline.py`, `predict_abso_config.py`, `reset.py`, `index.html`, `deploy.sh`, `OBSOLETE_*`. `README.md` describes the **old** six-step pipeline. It helps to read the old code, but this file wins where they differ.

## 9. Parameters

All of these should become APERO parameters.

| Parameter | Value | Used in |
|---|---|---|
| Wavelengths used by the fit | 980 to 1800 nm | metric |
| Water exponent grid | 0.02 to 21, steps of 10% | grid |
| CH4, CO2, O2 exponent grid | 0.9 to 3.1, steps of 10% | grid |
| H2O `depth_max`, `depth_saturated`, `reject_saturated` | 0.6, 0.5, 0.8 | line weights |
| CH4 and CO2, same three | 0.5, 0.2, 0.8 | line weights |
| O2, same three | 0.8, 0.2, 0.9 | line weights |
| Sigmoid width | 0.02 | line weights |
| Rejection limit on the weight | 0.5 | all outputs |
| Minimum blaze (of its 90th percentile) | 0.3 | metric |
| Outlier limit | 6 sigma, width 1 | metric |
| Readout noise over `EFFRON` | 5.0 (HE only) | noise model |
| Convergence of the exponents | 0.5% | steps 1, 4, 6 |
| Bounds of the dry gases | airmass +/- 10% | step 1 |
| Running median of hot stars | 150 km/s | step 1 |
| Sky bands | 950-1400 and 1400-1900 nm, 10 components each | steps 1, 4, 6 |
| Maximum airmass, minimum S/N | 2, 100 | step 2 |
| Normalised O2 exponent | 0.92 to 1.08 | steps 2, 3 |
| Morning | more than 5 h after sunset | steps 2, 3 |
| Clipping | 4 sigma (step 2), 3 sigma (step 3) | |
| Maximum water exponent | 7 | step 3 |
| Minimum raw transmission | 0.3 | step 3 |
| Minimum fraction of valid spectra | 0.5 | step 3 |
| Scatter over envelope | 2.0 | steps 4, 6 |

## 10. Acceptance tests

Numbers measured on 2026-12-14 with the code of this repository and the prototype of Appendix A. Limits of those measurements are listed below the table.

| After | Test | Expected |
|---|---|---|
| Building blocks | Exponents of the 16 hot stars of Appendix C | within 0.5% |
| Step 1 | Fits at the lower water bound | none |
| Step 1 | Metric | 1.04 to 1.15 |
| Step 2 | Prediction on nights left out of the fit (5 groups of nights) | bias under 0.05%. Scatter about 0.3% (CO2), 0.5% (O2), 0.7% (CH4) |
| Step 2 | Yearly trend, `a1` | CO2 about +0.8%/yr, CH4 about +0.4%/yr. Swapped values mean swapped molecules. |
| Step 4 | Metric on an M dwarf, without a template | 2 to 3.5. This is normal, the star's lines are still there. |
| Step 6 | Metric | 1.1 to 1.2 |
| Step 6 | Multiply the water exponent by 1.2 and the sky by 1.5 in real spectra | ratios recovered within 1% |
| Step 6 | Water exponent against BERV, Proxima | no trend. Pass 1 has one (-0.17% per km/s, errors up to 16%), pass 2 must not. |
| Step 7 | LBL velocities of Proxima | scatter no worse than with the present correction. **Not tested yet.** |

How these were measured, and what they do not cover:

- On a laptop without the reference calibrations. `waveref` was taken from the stored absorption grid, the blaze from one `t.fits`, the wavelength solutions from the header coefficients.
- Absorption under a water exponent of 0.2 was approximated by `T(0.2) ** (e / 0.2)`, since the resolution map was missing. Compute it properly.
- The per-pixel correction (step 3) was **not applied** in the two-pass test. Steps 4 to 6 were tested without it.
- The dry-gas model was fitted on exponents from before the noise model. It must be redone after step 1 has run on all hot stars. The O2 exponents move most, upwards by up to 4%.
- Science tests are on Proxima only: a bright, very cool star with a wide BERV range. Try a faint star, a warmer star and a star with little BERV range.
- Cost: 10 to 15 s per spectrum for the joint fit, 13 s for a template from 20 spectra.

## 11. Decisions that are yours

1. **Names and places.** Recipes, science modules, file definitions, product names, databases. Step names here match existing APERO recipes (`mk_tellu`, `fit_tellu`, `mk_template`): decide whether to replace them or keep both during validation. Keeping both makes the comparison of section 10 easy.
2. **Two passes.** How to run `fit_tellu` and `mk_template` twice, and how to tell the products apart. Pass 1 products can be deleted after step 7 (about 15 MB per spectrum).
3. **When to rebuild.** Steps 2 and 3 need all hot stars. Decide when new hot stars trigger new models, and how science products record which model they used.
4. **Assets.** Where TAPAS, the sky components, the hot-star list and the main-absorber map go, and how the absorption grid is built and stored per instrument mode.
5. **HA mode.** Needs its own resolution map, sky components, absorption grid, residual maps and readout-noise factor. Nothing here was tested on HA.
6. **Header keywords read downstream.** LBL reads `TLPEH2O` and `TLPEOTR`, which had the water and "others" exponents. There are now three dry exponents: choose what `TLPEOTR` holds.
7. **LBL as a dependency.** See Appendix B for the branch. Call it, do not copy it.
8. **Derived products.** s1d files and the packaged `t.fits` from the new corrected spectra.

Ask the project owner before changing the steps, the dry-gas model, the metric or the selection of hot stars.

## 12. Out of scope

Handled by other sessions, do not port from here:

- slinky and the cavity slope (`slinky_tools.py`, `wrap_slinky_proxima.py`). Just read the best wavelength solution available for the exposure;
- support for SPIRou and other instruments.

---

## Appendix A: joint water + sky fit, tested code

This is the heart of steps 4 and 6. It is a prototype: correct, not optimised, and without APERO style. On the 16 hot stars it gives the same water exponent as `optimize_exponents` within 0.0063 wherever the latter works, and recovers the five dry-night spectra where it fails.

Inputs: `absorption(molecule, exponent)` returns the transmission and line weights on the exposure's wavelengths (6.1). `sky_components` are already resampled on those wavelengths, with NaN replaced by 0. `blaze_weight` is the blaze over its 90th percentile, zero under 0.3.

```python
import numpy as np
from scipy.optimize import minimize_scalar

SKY_BANDS = [(950, 1400), (1400, 1900)]     # nm
FIT_RANGE = (980, 1800)                     # nm


def joint_water_sky_fit(wave, flux, variance, dry_exponents, absorption,
                        sky_components, blaze_weight, star=None,
                        scan=np.geomspace(0.03, 12, 22)):
    """
    Water exponent and sky emission, fitted together.

    wave, flux, variance, blaze_weight, star : (orders, pixels); flux in electrons
    dry_exponents  : dict, exponents of CH4, CO2 and O2 (predicted, not fitted)
    absorption     : function (molecule, exponent) -> (transmission, weights) on wave
    sky_components : (components, orders, pixels) on wave, 0 where undefined
    star           : template on wave (pass 2), or None (pass 1)

    Returns the water exponent, the sky (electrons) and the metric (1 = noise).
    """
    star = np.ones_like(flux) if star is None else star
    trans_dry, weight_dry = np.ones_like(wave), np.ones_like(wave)
    for molecule, exponent in dry_exponents.items():
        trans, weight = absorption(molecule, exponent)
        trans_dry, weight_dry = trans_dry * trans, weight_dry * weight
    middle = 0.5 * (wave[:, 1:] + wave[:, :-1])
    in_fit = (middle > FIT_RANGE[0]) & (middle < FIT_RANGE[1])
    bands = [in_fit & (middle > low) & (middle < high) for low, high in SKY_BANDS]

    def pair_weights(water):
        """Weight of each pair of neighbouring pixels: the lower of the two."""
        weight = absorption('H2O', water)[1] * weight_dry * blaze_weight
        return np.minimum(weight[:, 1:], weight[:, :-1])

    def solve(water, weights):
        """Metric and sky amplitudes of each band for one water exponent."""
        with np.errstate(all='ignore'):
            scale = 1.0 / (star * trans_dry * absorption('H2O', water)[0])
            var = variance * scale ** 2
            error = np.sqrt(var[:, 1:] + var[:, :-1])
            data = np.diff(flux * scale, axis=1) / error
        chi2, norm, amplitudes = 0.0, 0.0, []
        for band in bands:
            good = band & np.isfinite(data) & (weights > 0)
            y, w0 = data[good], weights[good]
            with np.errstate(all='ignore'):
                design = np.array([(np.diff(comp * scale, axis=1) / error)[good]
                                   for comp in sky_components]).T
            amps = np.zeros(len(sky_components))
            for _ in range(4):          # outlier weights, then the linear solve
                res = y - design @ amps
                p16, p84 = np.percentile(res, [16, 84])
                nsig = np.abs(res - np.median(res)) / ((p84 - p16) / 2)
                w = w0 / (1 + np.exp(np.clip(nsig - 6, -500, 500)))
                root = np.sqrt(w)
                amps = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
            chi2 += np.sum(w * (y - design @ amps) ** 2)
            norm += np.sum(w)
            amplitudes.append(amps)
        return np.sqrt(chi2 / norm), amplitudes

    # scan the whole range first: never start a local search blindly
    weights = pair_weights(1.0)
    best = int(np.argmin([solve(water, weights)[0] for water in scan]))
    low, high = scan[max(best - 1, 0)], scan[min(best + 1, len(scan) - 1)]
    previous = None
    for _ in range(4):                  # refine, update the line weights, repeat
        fit = minimize_scalar(lambda u: solve(np.exp(u), weights)[0], method='bounded',
                              bounds=(np.log(low), np.log(high)), options=dict(xatol=1e-3))
        water = float(np.exp(fit.x))
        weights = pair_weights(water)
        if previous is not None and abs(water / previous - 1) < 0.005:
            break
        previous, low, high = water, water / 1.3, water * 1.3

    metric, amplitudes = solve(water, weights)
    sky = np.zeros_like(flux)
    for (low, high), amps in zip(SKY_BANDS, amplitudes):
        sky += np.where((wave > low) & (wave < high), np.tensordot(amps, sky_components, axes=1), 0)
    return water, np.maximum(sky, 0), metric
```

Two things to watch:

- The scan above covers 0.03 to 12. Keep it inside the absorption grid.
- A negative sky is clipped after the fit, not during it.

## Appendix B: calling LBL's template

**Which LBL.** Branch `pca2d-checked` of `github.com/njcuk9999/lbl` (tested at `dcdaa49`). The method used, BSD (*BERV Spectral Drizzle*), fits local polynomials through the pixels of all the spectra without resampling any of them. LBL `main` (0.67.8, the version installed next to APERO on the laptop) does **not** have it. That branch needs `numba`.

**Files.** `DATA_DIR/science/<object>/*.fits`, in the layout of step 4. The template is written to `DATA_DIR/templates/LBL_Template_<object>_nirps_he.fits`.

```python
import sys
from lbl.recipes import lbl_template

argv, sys.argv = sys.argv, sys.argv[:1]      # LBL parses sys.argv and stops on your recipe's arguments
try:
    lbl_template.main(INSTRUMENT='NIRPS_HE',
                      DATA_SOURCE='CADC',     # read flux, wavelength and blaze from FluxA, WaveA, BlazeA
                      DATA_TYPE='SCIENCE',
                      DATA_DIR=data_dir,
                      OBJECT_SCIENCE=object_name,
                      BLAZE_CORRECTED=False,
                      TEMPLATE_METHOD='BSD',
                      SMALL_RV_SHIFT=True,
                      OVERWRITE=True)
finally:
    sys.argv = argv
```

- `DATA_SOURCE='CADC'` is required even though the files come from APERO. With `'APERO'`, LBL ignores `WaveA` and rebuilds the wavelengths from the header coefficients, so any improved solution would be lost.
- `OBJECT_TEMPLATE` is not accepted by this recipe on this branch.
- `SMALL_RV_SHIFT=True` assumes that the star's own velocity is constant to about 100 m/s. Use `False` for binaries and hot Jupiters.
- Use a different `DATA_DIR` for each pass.
- In the output, extension 1 is the template: use `wavelength` [nm] and `flux`. `flux` has NaN where there is no valid data: interpolate over finite points only, and carry the NaN over to the exposure.

## Appendix C: reference values

Exponents given by the current `smart_fit.py` (with the noise model), and the water exponent given by Appendix A. File names are `NIRPS_<date>_pp_e2dsff_A.fits`.

The five water values in bold are known failures of the current code (0.0010 is the bound, defect 4). For those, compare with the last column.

| Date | Star | Airmass | H2O | CH4 | CO2 | O2 | H2O, Appendix A |
|---|---|---|---|---|---|---|---|
| 2023-01-21T01_10_27_534 | HR1903 | 1.1860 | 0.5575 | 1.1568 | 1.1332 | 1.1206 | 0.5565 |
| 2023-03-02T07_46_08_050 | HR4467 | 1.2945 | 0.9703 | 1.2573 | 1.2353 | 1.2358 | 0.9700 |
| 2023-10-28T09_15_04_756 | HR1903 | 1.2055 | 0.7257 | 1.1810 | 1.1697 | 1.1274 | 0.7255 |
| 2024-02-08T09_09_14_487 | HR6743 | 1.6930 | 4.9067 | 1.6239 | 1.6265 | 1.6203 | 4.9130 |
| 2024-03-08T02_32_27_353 | HR1903 | 1.7250 | 1.5367 | 1.6707 | 1.6553 | 1.6472 | 1.5363 |
| 2024-03-12T09_39_35_441 | HR6743 | 1.1460 | 0.3543 | 1.1281 | 1.1156 | 1.1080 | 0.3540 |
| 2024-04-08T09_58_07_230 | HR5671 | 1.4770 | 0.6423 | 1.4404 | 1.4210 | 1.4043 | 0.6422 |
| 2024-05-26T22_57_59_811 | HR4023 | 1.0290 | **0.0010** | 1.0165 | 0.9972 | 0.9261 | 0.1940 |
| 2024-07-08T10_38_32_480 | HR9098 | 1.0525 | **0.0010** | 1.0262 | 1.0192 | 0.9785 | 0.2480 |
| 2024-07-26T10_46_52_994 | HR1903 | 1.7040 | 0.4054 | 1.6481 | 1.6474 | 1.5881 | 0.4061 |
| 2024-12-24T01_32_40_429 | HR1903 | 1.4485 | 1.1489 | 1.4032 | 1.4058 | 1.3862 | 1.1475 |
| 2025-05-04T10_10_44_834 | HR5671 | 1.8420 | 0.8351 | 1.8010 | 1.7866 | 1.7402 | 0.8354 |
| 2025-06-20T10_21_53_080 | HR7590 | 1.6040 | **0.0010** | 1.5586 | 1.5586 | 1.5016 | 0.1815 |
| 2025-07-10T10_49_34_820 | HR7590 | 1.9400 | **0.0010** | 1.8765 | 1.8820 | 1.8178 | 0.2499 |
| 2025-09-11T10_01_49_907 | HR1903 | 1.1670 | **0.0010** | 1.1492 | 1.1424 | 1.1033 | 0.1015 |
| 2026-01-02T06_22_09_038 | HR1903 | 1.5250 | 0.4825 | 1.4816 | 1.4839 | 1.4554 | 0.4814 |

For the last column, the dry-gas exponents were predicted from the observing conditions, not taken from this table.
