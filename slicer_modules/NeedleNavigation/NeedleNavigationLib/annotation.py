# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""Manual reference coordinates and error metrics for frozen capture geometry."""
import math
import importlib.util
from pathlib import Path
import numpy as np

_spec = importlib.util.spec_from_file_location(
    'NeedleAnnotationPixels', Path(__file__).resolve().parents[1]/'tracker_runtime/pixel_coordinates.py')
_pixels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pixels)


def image_world_matrix(metadata):
    context = metadata.get('slicer_reference_at_click',{})
    if 'ijk_to_ras' not in context or 'image_to_world' not in context:
        raise ValueError('Capture has no saved physical geometry; make a new Capture')
    matrix = np.asarray(context['image_to_world'],dtype=float) @ np.asarray(context['ijk_to_ras'],dtype=float)
    if matrix.shape!=(4,4) or not np.all(np.isfinite(matrix)):
        raise ValueError('Invalid saved image geometry')
    return matrix


def canonical_from_world(world_ras,metadata):
    width,height = metadata['dimensions']
    ijk = np.linalg.solve(image_world_matrix(metadata),np.r_[world_ras,1.])
    ijk = ijk[:3]/ijk[3]
    if not np.all(np.isfinite(ijk)) or abs(ijk[2])>.51:
        raise ValueError('Click inside the captured image plane')
    if not (0<=ijk[0]<=width-1 and 0<=ijk[1]<=height-1):
        raise ValueError('Click inside the ultrasound image')
    return list(_pixels.from_slicer_ij(ijk[:2], (height,width)))


def world_from_canonical(point,metadata):
    width,height = metadata['dimensions']
    i,j = _pixels.to_slicer_ij(point,(height,width))
    ijk=[i,j,0.,1.]
    out=image_world_matrix(metadata) @ ijk
    return out[:3]/out[3]


def reference_metrics(point,metadata):
    if len(point)!=2 or not all(math.isfinite(float(v)) and 0<=float(v)<512 for v in point):
        raise ValueError('Invalid manual reference point')
    width,height=metadata['dimensions']
    world=world_from_canonical(point,metadata)
    errors={}
    for key,predicted in metadata['points_512'].items():
        if predicted is None:
            errors[key]=None
            continue
        delta=np.asarray(predicted,dtype=float)-point
        errors[key]=dict(error_512=float(np.linalg.norm(delta)),
                         dx512=float(delta[0]),dy512=float(delta[1]),
                         error_mm=float(np.linalg.norm(world_from_canonical(predicted,metadata)-world)))
    return dict(reference_type='manually_annotated_reference_tip',
                point_512=list(map(float,point)),
                point_native=list(_pixels.from_canonical(point,(height,width))),
                point_world_ras_mm=world.tolist(),
                error_sign='predicted minus manual reference',errors=errors)


def draw_reference(rgb,point):
    """Green reference dot with black rim; preserve native dimensions exactly."""
    image=np.array(rgb,dtype=np.uint8,copy=True)
    height,width=image.shape[:2]
    cx,cy=_pixels.from_canonical(point,(height,width))
    yy,xx=np.ogrid[:height,:width]
    dist=(xx-cx)**2+(yy-cy)**2
    radius=max(3.,5.*min(width,height)/512)
    image[dist<=(radius+2)**2]=(0,0,0)
    image[dist<=radius**2]=(0,255,0)
    return image


def draw_target(rgb,point):
    """Magenta target plus. No detector/encoder marks in paired comparisons."""
    image=np.array(rgb,dtype=np.uint8,copy=True)
    height,width=image.shape[:2]
    center=_pixels.raster_point(point,(height,width))
    if center is None:
        raise ValueError('Target is outside the captured image')
    cx,cy=center
    radius=max(7,int(round(10*min(width,height)/512)))
    for offset in range(-radius,radius+1):
        for thickness in range(-1,2):
            for x,y in ((cx+offset,cy+thickness),(cx+thickness,cy+offset)):
                if 0<=x<width and 0<=y<height:
                    image[y,x]=(255,0,255)
    return image
