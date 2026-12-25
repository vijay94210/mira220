"""Apply the checked-in multispectral baseline to DB850 RAW images.

Independent of prior experiment outputs and the openRGB-IR checkout. This is
an opt-in experimental workflow, not the default flat-patch production ISP.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml

from mira220 import MIRA_RAW_SIZE, ROOT
from .fullres_run import native_interpolate, apply_frozen, support_mask
from .multispectral_run import index_values
from .tile_run import CHANNELS, RAW_PATTERN

DEFAULT_BASELINE = ROOT/'config/models/multispectral_hybrid_v1.yaml'


def read_baseline(path=DEFAULT_BASELINE):
    model=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if model['input_channels']!=list(CHANNELS) or model['output_channels']!=list(CHANNELS):
        raise ValueError('Baseline must use R/G/B/IR in that order')
    if model['raw_shape']!=[1400,1600] or not np.array_equal(model['raw_pattern'],RAW_PATTERN):
        raise ValueError('Baseline RAW shape or CFA convention does not match the native interpolation')
    A,b=np.asarray(model['A']),np.asarray(model['b'])
    if A.shape!=(4,4) or b.shape!=(4,) or not (np.isfinite(A).all() and np.isfinite(b).all()):
        raise ValueError('Baseline coefficients must be finite 4x4 matrix and 4-vector')
    p=model['input_preprocessing']
    if not (p['input_scale_dn']>0 and 0<=p['black_dn_assumed']<p['support_clip_dn']<=4095 and p['support_radius_raw_pixels']>=3):
        raise ValueError('Invalid baseline preprocessing settings')
    return model


def reconstruct(raw,model):
    p=model['input_preprocessing'];black=p['black_dn_assumed']
    linear=apply_frozen(native_interpolate(raw,black)/p['input_scale_dn'],model['A'],model['b'])
    support=support_mask(raw,p['support_clip_dn'],black,p['support_radius_raw_pixels'])
    return np.where(support[...,None],linear,np.nan).astype(np.float32),support


def process_raw(path,dest,model):
    if path.stat().st_size!=MIRA_RAW_SIZE:
        raise ValueError('Expected unpacked 1600 x 1400 uint16 little-endian RAW')
    raw=np.fromfile(path,dtype='<u2').reshape(model['raw_shape']);cube,mask=reconstruct(raw,model)
    # An existing capture directory is not silently overwritten.
    dest.mkdir(parents=True,exist_ok=False)
    tifffile.imwrite(dest/'R_G_B_IR.tiff',cube,photometric='minisblack')
    tifffile.imwrite(dest/'input_support_mask.tiff',mask.astype(np.uint8),photometric='minisblack')
    for j,ch in enumerate(CHANNELS):tifffile.imwrite(dest/f'{ch}.tiff',cube[...,j],photometric='minisblack')
    indices=index_values(cube)
    for name,a in indices.items():tifffile.imwrite(dest/f'{name}.tiff',a.astype(np.float32),photometric='minisblack')
    # Simple fixed display mapping only; not a white-balanced reflectance image.
    rgb=np.uint8(np.clip(np.nan_to_num(cube[...,:3]),0,1)**(1/2.2)*255);rgb[~mask]=128
    cv2.imwrite(str(dest/'RGB_preview.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    report={'source_raw':str(path.resolve()),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'model':model['name'],
            'filter_assumption':'DB850; not automatically verified','input_supported_fraction':float(mask.mean()),
            'index_valid_fraction':{name:float(np.isfinite(a).mean()) for name,a in indices.items()},
            'note':'Linear relative-channel predictions. Negative values retained for scientific channels, invalid index values and unsupported sites are NaN. RGB preview is display-only.'}
    (dest/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def process_path(source,output_dir,model_path=DEFAULT_BASELINE,recursive=False):
    source=Path(source);output_dir=Path(output_dir);model=read_baseline(model_path)
    if source.is_file(): files=[source];base=source.parent
    elif source.is_dir():
        files=sorted(p for p in (source.rglob('*') if recursive else source.iterdir()) if p.is_file() and p.suffix.lower()=='.raw');base=source
    else:raise FileNotFoundError(source)
    if not files:raise ValueError('No RAW files found; provide DB850 captures only')
    output_dir.mkdir(parents=True,exist_ok=True)
    snapshot=output_dir/'baseline_model.yaml'
    # Prevent accidental mixing of baseline versions within the same run.
    if snapshot.exists() and yaml.safe_load(snapshot.read_text(encoding='utf-8'))!=model:
        raise ValueError(f'Output already contains a different baseline: {snapshot}')
    snapshot.write_text(yaml.safe_dump(model,sort_keys=False),encoding='utf-8')
    rows=[]
    for path in files:
        dest=output_dir/path.relative_to(base).with_suffix('')
        try:
            if path.suffix.lower()!='.raw':raise ValueError('Input must be a .raw file')
            if dest.exists():raise FileExistsError(f'Output already exists: {dest}')
            result=process_raw(path,dest,model);rows.append({'status':'processed',**result});print(f'Processed {path.name}: {result["input_supported_fraction"]:.1%} input supported')
        except (OSError,ValueError) as exc:
            rows.append({'status':'failed','source_raw':str(path),'error':str(exc)});print(f'Could not process {path.name}: {exc}')
    (output_dir/'run_summary.json').write_text(json.dumps({'model':model['name'],'captures':rows},indent=2),encoding='utf-8')
    return 0 if all(r['status']=='processed' for r in rows) else 1
