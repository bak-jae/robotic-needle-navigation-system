# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""On-demand exact inference-frame exports. No ROS or motor commands here."""
from pathlib import Path
from datetime import datetime, timezone
import json
import math
import time

import cv2
import numpy as np

try:
    from . import pixel_coordinates as pixels
except ImportError:
    import pixel_coordinates as pixels


def raw_cnn_peak(heatmap, canonical_size=512):
    """Unconstrained network argmax, before any ROI/encoder/temporal prior."""
    y, x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    if canonical_size != pixels.CANONICAL_SIZE:
        raise ValueError('Unsupported canonical coordinate size')
    cx,cy = pixels.to_canonical((x,y),heatmap.shape)
    return cx,cy,float(heatmap[y,x])


def point(x, y):
    if x is None or y is None or not all(math.isfinite(float(v)) for v in (x,y)):
        return None
    return [float(x),float(y)]


def export_capture(folder, frame, result, encoder, metadata):
    """Write plain source plus joint and separate overlays at native aspect ratio.

    Colors/shapes remain distinguishable when points overlap: CNN cyan square,
    encoder yellow plus, final multimodal red X. Coordinates stay in a JSON sidecar.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    gray = np.ascontiguousarray(frame, dtype=np.uint8)
    h,w = gray.shape
    points = {
        'cnn': point(result.cnn_x, result.cnn_y),
        'encoder': point(encoder.tip_x, encoder.tip_y),
        'multimodal': point(result.final_x,result.final_y) if result.detected else None,
    }
    styles = [('cnn','CNN only',(255,255,0),cv2.MARKER_SQUARE,24),
              ('encoder','Encoder',(0,255,255),cv2.MARKER_CROSS,18),
              ('multimodal','Multimodal',(0,0,255),cv2.MARKER_TILTED_CROSS,12)]
    original = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    combined = original.copy()

    def mark(image, key, color, kind, size):
        p = points[key]
        center = pixels.raster_point(p,gray.shape)
        if center is not None:
            cv2.drawMarker(image,center,color,kind,max(8,int(size*min(w,h)/512)),2)

    def save(name, image):
        if not cv2.imwrite(str(folder/name),image):
            raise OSError('Failed to write '+name)

    save('original.png',gray)
    np.save(folder/'original.npy',gray)
    for index,(key,label,color,kind,size) in enumerate(styles):
        single = original.copy()
        mark(single,key,color,kind,size)
        mark(combined,key,color,kind,size)
        p = points[key]
        state = 'unavailable' if p is None else ('outside image' if not (0<=p[0]<512 and 0<=p[1]<512) else '')
        text = label+(' ('+state+')' if state else '')
        cv2.putText(combined,text,(8,22+index*22),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
        save(key+'.png',single)
    save('comparison.png',combined)
    np.save(folder/'comparison_rgb.npy',cv2.cvtColor(combined,cv2.COLOR_BGR2RGB))
    payload = dict(metadata, utc=datetime.now(timezone.utc).isoformat(),
                   dimensions=[w,h], points_512=points,
                   coordinate_convention=pixels.COORDINATE_CONVENTION,
                   preprocessing=pixels.PREPROCESSING,
                   points_native={k:None if p is None else list(pixels.from_canonical(p,gray.shape)) for k,p in points.items()},
                   cnn_definition='global heatmap argmax; no encoder, ROI, static hold or Kalman',
                   multimodal_definition='existing final pipeline output, including static hold/conditional Kalman',
                   tracking_reason=result.reason, used_kalman=bool(result.used_kalman))
    peak = getattr(result,'cnn_peak_value',None)
    payload['cnn_peak_value'] = float(peak) if peak is not None and math.isfinite(float(peak)) else None
    (folder/'positions.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return payload


def process_requests(root, frame, result, encoder, metadata, on_error=None):
    """Local Slicer and tracker share files for manual requests, not image pairing.

    Each request is fulfilled by THIS inference frame, so raw image/CNN/final
    coordinates cannot be accidentally joined from different asynchronous topics.
    Responses are atomic; incomplete output folders are never reported as success.
    """
    root = Path(root)
    inbox = root/'.requests'
    if not inbox.exists():
        return
    for request in sorted(inbox.glob('*.request.json')):
        response = None
        try:
            token = request.name.removesuffix('.request.json')
            if len(token)!=32 or any(c not in '0123456789abcdef' for c in token):
                continue
            response = inbox/(token+'.response.json')
            command = json.loads(request.read_text(encoding='utf-8'))
            if time.time()>float(command['expires_unix']):
                request.unlink(missing_ok=True)
                continue
            if not inbox.joinpath(token+'.claimed').exists():
                inbox.joinpath(token+'.claimed').touch(exist_ok=False)
            else:
                continue
            if not result.detected or result.cnn_x is None:
                raise ValueError('No inferred tip available (warm-up / needle not visible). Try Capture again.')
            folder = root/(datetime.now().strftime('%Y%m%d_%H%M%S_')+token[:8])
            export_capture(folder,frame,result,encoder,dict(metadata,
                request_id=token,requested_unix=command['requested_unix'],
                export_unix=time.time(),frame_association='exact tracker inference input; encoder is latest received geometry'))
            reply = dict(ok=True,request_id=token,folder=str(folder))
        except Exception as exc:
            reply = dict(ok=False,error=str(exc))
            if on_error is not None:
                on_error(str(exc))
        if response is not None:
            temp = response.with_suffix('.tmp')
            temp.write_text(json.dumps(reply),encoding='utf-8')
            temp.replace(response)
            request.unlink(missing_ok=True)
