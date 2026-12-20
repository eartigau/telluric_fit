"""
Slinky-only wrapper for Proxima (NIRPS HE): no telluric fit, no residual maps.

Only the wavelength solution is corrected, with slinky_tools.refine_wavesol:
  - cavity (slinky) effect of the Fabry-Perot;
  - zero point and slope (m/s and m/s/um) measured on the HC lines every night.
The flux of the APERO t.fits files is left untouched.

Steps
-----
  1. sync   : copy the latest t.fits, FP/HC line lists and nightly wavelength
              solutions from rali (incremental, only what changed)
  2. refine : slinky_tools.refine_wavesol on all nights
  3. apply  : write the corrected solution in a copy of every t.fits

Usage
-----
    python wrap_slinky_proxima.py               # the three steps
    python wrap_slinky_proxima.py --only-sync
    python wrap_slinky_proxima.py --skip-sync

Folders, under ROOT
-------------------
    orig_NIRPS/PROXIMA/          t.fits as copied from rali
    calib_NIRPS/                 FP/HC line lists and wavelength solutions
    calib_NIRPS_patched/         corrected nightly wavelength solutions
    science/PROXIMA_slinky/      corrected t.fits (*t_slinky.fits), the product
    slinky_NIRPS_plots/          diagnostics
    proxima_slinky_summary.csv   zero point and slope applied to each exposure
"""

import argparse
import glob
import hashlib
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy import constants
from astropy.io import fits
from astropy.table import Table

import slinky_tools

OBJECT = 'PROXIMA'
ROOT = '/Volumes/irrisor/proxima_corrected'
REMOTE = 'rali'
REMOTE_DIR = '/cosmos99/nirps/apero-data/nirps_he_online'

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ORIG_DIR = os.path.join(ROOT, 'orig_NIRPS', OBJECT)
CALIB_DIR = os.path.join(ROOT, 'calib_NIRPS')
PATCHED_DIR = os.path.join(ROOT, 'calib_NIRPS_patched')
PLOT_DIR = os.path.join(ROOT, 'slinky_NIRPS_plots')
OUT_DIR = os.path.join(ROOT, 'science', f'{OBJECT}_slinky')

C_MS = constants.c.value

COLORS = {'info': '\033[38;5;28m', 'value': '\033[94m',
          'warn': '\033[38;5;208m', 'stop': '\033[91m'}


def log(message, level='info'):
    """Print 'YYMMDD HH:MM:SS.SS | message', coloured by level."""
    stamp = datetime.now().strftime('%y%m%d %H:%M:%S.%f')[:-4]
    print(f'{stamp} | {COLORS[level]}{message}\033[0m', flush=True)


def stop(message):
    log(message, 'stop')
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 1: sync
# ---------------------------------------------------------------------------

def rsync(label, source, dest, options, stdin=None):
    """One incremental rsync from rali. Returns the number of files copied."""
    # -L: the files of objects/ are links. No -a: exFAT has no owner nor mode.
    # modify-window: exFAT rounds the dates.
    cmd = ['rsync', '-rtLz', '--modify-window=2', '--stats', *options,
           f'{REMOTE}:{REMOTE_DIR}/{source}/', dest + '/']
    out = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'rsync {label}: code {out.returncode}\n{out.stderr}')
    n = re.search(r'files transferred: ([\d,]+)', out.stdout).group(1)
    n = int(n.replace(',', ''))
    log(f'  {label}: {n} file(s) copied', 'value')
    return n


def sync():
    log(f'Sync from {REMOTE}:{REMOTE_DIR}')
    for path in (ORIG_DIR, CALIB_DIR):
        os.makedirs(path, exist_ok=True)

    # the nightly FP/HC line lists are in red/<night>/, they go flat in CALIB_DIR
    find = (f"cd {REMOTE_DIR}/red && find . -mindepth 2 -maxdepth 2 "
            f"\\( -name '*_wave_[fh][pc]lines_A.fits' -o -name '*_wave_night_A.fits' \\)")
    out = subprocess.run(['ssh', REMOTE, find], capture_output=True, text=True)
    lists = sorted(out.stdout.split())
    if out.returncode != 0 or not lists:
        stop(f'Cannot list the FP/HC files on {REMOTE}:\n{out.stderr}')

    def only(*patterns):
        return [f'--include={p}' for p in patterns] + ['--exclude=*']

    flat = ['--files-from=-', '--no-relative']
    jobs = [
        ('wavelength solutions', 'calib', CALIB_DIR,
         only('*_wave_night_A.fits', '*_wavesol_ref_A.fits',
              '*_waveref_fplines_A.fits', '*_waveref_hclines_A.fits'), None),
        ('FP line lists', 'red', CALIB_DIR, flat,
         '\n'.join(f for f in lists if 'fplines' in f)),
        ('HC line lists', 'red', CALIB_DIR, flat,
         '\n'.join(f for f in lists if 'hclines' in f)),
        (f'{OBJECT} t.fits 2022-2024', f'objects/{OBJECT}', ORIG_DIR,
         only('NIRPS.202[2-4]*t.fits'), None),
        (f'{OBJECT} t.fits 2025+', f'objects/{OBJECT}', ORIG_DIR,
         only('NIRPS.202[5-9]*t.fits'), None),
    ]
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = [pool.submit(rsync, *job) for job in jobs]
    errors = [str(f.exception()) for f in futures if f.exception()]
    if errors:
        stop('Sync incomplete, run it again:\n' + '\n'.join(errors))

    # A few nights have FP lines but their solution never reached calib/ (e.g.
    # 2024-05-15); refine_wavesol stops without it. calib/ wins when both exist.
    rsync('solutions missing from calib/', 'red', CALIB_DIR,
          flat + ['--ignore-existing'],
          '\n'.join(f for f in lists if 'wave_night' in f))


# ---------------------------------------------------------------------------
# Step 2: refine
# ---------------------------------------------------------------------------

def refine():
    """Run refine_wavesol, from scratch whenever a calibration changed.

    The cavity reference is a median over all the nights: one more night changes
    it for all of them, while slinky_tools keeps the files already written.
    """
    for path in (PATCHED_DIR, PLOT_DIR):
        os.makedirs(path, exist_ok=True)

    inputs = [f for f in sorted(glob.glob(f'{CALIB_DIR}/*.fits'))
              if not f.endswith('_slinky.fits')]
    if not inputs:
        stop(f'No calibration in {CALIB_DIR}, run the sync first')
    state = '\n'.join(f'{os.path.basename(f)} {os.path.getsize(f)} '
                      f'{int(os.path.getmtime(f))}' for f in inputs)
    state = hashlib.md5(state.encode()).hexdigest()

    # the plots of a former run too: their night numbering may differ
    derived = (glob.glob(f'{CALIB_DIR}/*_slinky.fits')
               + glob.glob(f'{PATCHED_DIR}/*_slinky.fits')
               + glob.glob(f'{PLOT_DIR}/*'))
    state_file = os.path.join(PATCHED_DIR, 'calibrations.md5')
    known = open(state_file).read() if os.path.isfile(state_file) else ''
    if known != state:
        if derived:
            log(f'Calibrations changed: {len(derived)} derived files remade', 'warn')
        for f in derived:
            os.remove(f)
        with open(state_file, 'w') as fh:
            fh.write(state)
    else:
        # a run killed while writing leaves an uncorrected copy behind
        for f in glob.glob(f'{PATCHED_DIR}/*_slinky.fits'):
            if not fits.getheader(f).get('SLINKY', False):
                log(f'Unfinished file removed: {os.path.basename(f)}', 'warn')
                os.remove(f)

    with open(os.path.join(SCRIPT_DIR, 'telluric_config_nirps.yaml')) as fh:
        cfg = yaml.safe_load(fh)['slinky']
    params = dict(slinky_tools._INSTRUMENT_DEFAULTS['NIRPS'],
                  instrument='NIRPS', doplot=False,
                  calib_dir=CALIB_DIR, patched_wavesol=PATCHED_DIR,
                  plot_folder=PLOT_DIR,
                  wave_leverage=cfg['wave_leverage'], wslinky=cfg['wslinky'])
    slinky_tools.refine_wavesol(params)


# ---------------------------------------------------------------------------
# Step 3: apply
# ---------------------------------------------------------------------------

def load_patched(wavefile):
    """Original and corrected solutions of one night, None if not corrected."""
    path = os.path.join(PATCHED_DIR, wavefile.replace('.fits', '_slinky.fits'))
    if not os.path.isfile(path):
        return None
    with fits.open(path) as hdul:
        hdr, wave = hdul[0].header, hdul[1].data.astype(float)
    if not hdr.get('SLINKY', False):
        return None
    return fits.getdata(os.path.join(CALIB_DIR, wavefile)), wave, hdr


def apply():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(f'{ORIG_DIR}/*t.fits'))
    if not files:
        stop(f'No t.fits in {ORIG_DIR}, run the sync first')
    log(f'Writing {len(files)} corrected t.fits in {OUT_DIR}')

    nights, rows, skipped = {}, [], []
    for i, file in enumerate(files):
        name = os.path.basename(file)
        outname = os.path.join(OUT_DIR, name.replace('.fits', '_slinky.fits'))
        with fits.open(file) as hdul:
            wavefile = hdul['FluxA'].header['WAVEFILE']
            if wavefile not in nights:
                nights[wavefile] = load_patched(wavefile)
            if nights[wavefile] is None:
                skipped.append(name)
                log(f'  {name}: no corrected solution for {wavefile}', 'warn')
                # never leave the product of an older run behind
                if os.path.isfile(outname):
                    os.remove(outname)
                continue
            wave_night, wave, hdr_wave = nights[wavefile]
            if not np.allclose(hdul['WaveA'].data, wave_night, rtol=1e-10,
                               atol=0, equal_nan=True):
                log(f'  {name}: its WaveA is not the one of {wavefile}', 'warn')

            dv = np.nanmedian(wave / hdul['WaveA'].data - 1) * C_MS
            hdul['WaveA'].data = wave
            for hdu in hdul:
                hdr = hdu.header
                # The coefficients describe the uncorrected solution and LBL
                # reads them first when it finds them
                for key in [k for k in hdr if re.fullmatch(r'WAVE\d{4}', k)]:
                    del hdr[key]
                for key in ('WAVEFILE', 'CDBWAVE'):
                    if hdr.get(key) == wavefile:
                        hdr[key] = wavefile.replace('.fits', '_slinky.fits')
                if hdu.name.upper() in ('PRIMARY', 'FLUXA', 'WAVEA'):
                    for key in ('SLINKY', 'ZPCAV', 'ZPCAVER', 'SLPCAV', 'SLPCAVER'):
                        hdr[key] = (hdr_wave[key], hdr_wave.comments[key])
            mjd = hdul['FluxA'].header['MJDMID']
            hdul.writeto(outname + '.part', overwrite=True, checksum=True)
        os.replace(outname + '.part', outname)
        rows.append((name, mjd, wavefile, hdr_wave['ZPCAV'], hdr_wave['ZPCAVER'],
                     hdr_wave['SLPCAV'], hdr_wave['SLPCAVER'], dv))
        if (i + 1) % 50 == 0:
            log(f'  {i + 1}/{len(files)}')

    if not rows:
        stop('No file could be corrected')
    tbl = Table(rows=rows, names=['FILE', 'MJDMID', 'WAVEFILE', 'ZP', 'ZP_ERR',
                                  'SLOPE', 'SLOPE_ERR', 'DV_MEDIAN'])
    tbl.write(os.path.join(ROOT, 'proxima_slinky_summary.csv'), overwrite=True)

    fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(9, 6))
    ax[0].errorbar(tbl['MJDMID'], tbl['ZP'], yerr=tbl['ZP_ERR'], fmt='.')
    ax[1].errorbar(tbl['MJDMID'], tbl['SLOPE'], yerr=tbl['SLOPE_ERR'], fmt='.')
    ax[0].set(ylabel='HC zero point [m/s]', title=f'{OBJECT}: slinky correction')
    ax[1].set(ylabel='HC slope [m/s/µm]', xlabel='MJD')
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, 'proxima_zp_slope.pdf'))

    log(f'{len(rows)} files corrected, {len(nights)} wavelength solutions', 'value')
    log(f'zero point: median {np.median(tbl["ZP"]):.2f}, rms {np.std(tbl["ZP"]):.2f} m/s; '
        f'slope: median {np.median(tbl["SLOPE"]):.2f}, rms {np.std(tbl["SLOPE"]):.2f} m/s/um',
        'value')
    if skipped:
        log(f'{len(skipped)} files skipped: no corrected solution', 'warn')


def main():
    parser = argparse.ArgumentParser(description='Slinky-only correction of Proxima')
    parser.add_argument('--skip-sync', action='store_true', help='use the files on disk')
    parser.add_argument('--only-sync', action='store_true', help='copy and stop there')
    args = parser.parse_args()

    if not os.path.isdir(os.path.dirname(ROOT)):
        stop(f'{os.path.dirname(ROOT)} is not mounted')
    if not args.skip_sync:
        sync()
    if not args.only_sync:
        refine()
        apply()
    log('Done')


if __name__ == '__main__':
    main()
