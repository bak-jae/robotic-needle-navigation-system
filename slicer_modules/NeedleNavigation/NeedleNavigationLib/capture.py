# Copyright 2026 Pusan National University, Advanced Robotics Lab
# SPDX-License-Identifier: LicenseRef-PNU-ARL-Academic-Research-Only-1.0

"""Manual capture bridge for the local external tracker and Slicer Yellow Slice.

Image and all plotted coordinates are exported together by the tracker, avoiding
the old numeric-result/preview topic timing ambiguity. No motor APIs are used.
"""
import json
from pathlib import Path
import time
import uuid
import importlib.util
import csv
import shutil
from datetime import datetime, timezone

import numpy as np

_spec = importlib.util.spec_from_file_location('NeedleCaptureAnnotation',Path(__file__).with_name('annotation.py'))
_annotation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_annotation)

PAIR_DIRECTORY_NAME = 'capture_adjust comparison'


class CaptureController:
    def __init__(self, widget, qt, vtk):
        self.w, self.qt, self.vtk = widget, qt, vtk
        self.root = widget._hello_epos_root()/'captures'
        self.pending = None
        self.volume = None
        self.folder = None
        self.metadata = None
        self.base_rgb = None
        self.actual_point = None
        self.pair_root = None
        self.cycle_root = None
        self.cycle_folders = []
        self.click_interactor = None
        self.click_observer = None
        self.timer = qt.QTimer()
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)

    def status(self, text):
        self.w.captureStatusLabel.setText(text)

    def reference_context(self):
        w=self.w
        volume=w.inputVolumeSelector.currentNode()
        if not w._initialized or volume is None or volume.GetImageData() is None:
            raise ValueError('Select an ultrasound input first')
        matrix=self.vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        return dict(volume=volume.GetName(),spacing=list(volume.GetSpacing()),
            dimensions=list(volume.GetImageData().GetDimensions()),
            ijk_to_ras=w._image_geometry._array(matrix).tolist(),
            image_to_world=w._image_geometry._world_matrix(volume.GetParentTransformNode()).tolist(),
            geometry_signature=repr(w._image_geometry.signature),
            angle_correction_gain=w._adjustment_rotation_gain)

    def start_cycle_series(self, goal, count):
        if self.pending:
            raise ValueError('Wait for the current Capture to finish')
        root = self.w._hello_epos_root()/'cycle_evaluation'
        root.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        self.cycle_root = root/(datetime.now().strftime('%Y%m%d_%H%M%S_')+token[:8])
        self.cycle_root.mkdir()
        self.cycle_folders = []
        self.w.cycleReviewCombo.clear()
        self.record_cycle(0, goal, count)

    def record_cycle(self, cycle, goal, count):
        if self.cycle_root is None:
            raise ValueError('Cycle review series is unavailable')
        if not self.w._image_geometry.update():
            raise ValueError('Input geometry is not ready')
        context = self.reference_context()
        frame = np.array(self.w._current_max_projection(), dtype=np.uint8, copy=True)
        height, width = frame.shape
        if (width, height) != tuple(context['dimensions'][:2]):
            raise ValueError('Input image size changed')
        target = [float(value) for value in goal]
        if not all(np.isfinite(value) and 0 <= value < 512 for value in target):
            raise ValueError('Target is outside the ultrasound image')
        folder = self.cycle_root/('cycle_%03d' % cycle)
        folder.mkdir()
        token = uuid.uuid4().hex
        metadata = dict(request_id=token, utc=datetime.now(timezone.utc).isoformat(),
            dimensions=[width,height], slicer_reference_at_click=context,
            coordinate_convention=_annotation._pixels.COORDINATE_CONVENTION,
            points_512={'target':target}, cycle_index=int(cycle), cycle_count=int(count),
            cycle_root=str(self.cycle_root),
            source='Slicer current raw ultrasound projection before next motor command; not necessarily the exact tracker input frame')
        rgb = np.repeat(frame[:,:,None], 3, axis=2)
        np.save(folder/'original.npy', frame)
        self.write_png(folder/'original.png', rgb)
        np.save(folder/'comparison_rgb.npy', _annotation.draw_target(rgb, target))
        (folder/'positions.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
        self.cycle_folders.append(folder)
        self.w.cycleReviewCombo.addItem('Before Adjustment' if cycle == 0 else f'After Adjustment {cycle}')
        self.w.capturePathLabel.setText(str(self.cycle_root))
        self.update_cycle_review_controls()

    def record_cycle_status(self, reason, cycle, count, phase):
        if self.cycle_root is None:
            return
        status = dict(utc=datetime.now(timezone.utc).isoformat(), reason=str(reason),
                      cycle_index=int(cycle), cycle_count=int(count), phase=phase)
        (self.cycle_root/'run_status.json').write_text(
            json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')

    def update_cycle_review_controls(self):
        available = bool(self.cycle_folders) and not self.w._adjustment_active
        self.w.cycleReviewCombo.enabled = available
        self.w.openCycleReviewButton.enabled = available
        self.w.loadCycleSeriesButton.enabled = not self.w._adjustment_active

    def load_cycle_series(self):
        try:
            if self.w._adjustment_active:
                raise ValueError('Wait for adjustment to finish')
            path = self.qt.QFileDialog.getExistingDirectory(None, 'Open Cycle Series', str(self.w._hello_epos_root()/'cycle_evaluation'))
            if not path:
                return
            root = Path(path)
            folders = []
            for folder in sorted(root.glob('cycle_[0-9][0-9][0-9]')):
                meta = json.loads((folder/'positions.json').read_text(encoding='utf-8'))
                if meta.get('cycle_root') != str(root):
                    raise ValueError('Cycle metadata does not match this series')
                folders.append((folder, int(meta['cycle_index'])))
            if not folders:
                raise ValueError('No saved cycle images found')
            self.cycle_root = root
            self.cycle_folders = [folder for folder, _ in folders]
            self.w.cycleReviewCombo.clear()
            for _, cycle in folders:
                self.w.cycleReviewCombo.addItem('Before Adjustment' if cycle == 0 else f'After Adjustment {cycle}')
            self.update_cycle_review_controls()
            self.status('Cycle series loaded. Select a cycle and click Open Cycle')
        except Exception as exc:
            self.status('Open Cycle Series failed: '+str(exc))

    def open_cycle(self):
        try:
            if self.pending:
                raise ValueError('Wait for the current Capture to finish')
            if self.w._adjustment_active:
                raise ValueError('Wait for adjustment to finish')
            index = int(self.w.cycleReviewCombo.currentIndex)
            if not 0 <= index < len(self.cycle_folders):
                raise ValueError('Select a saved cycle')
            self.open_folder(self.cycle_folders[index])
        except Exception as exc:
            self.status('Open Cycle failed: '+str(exc))

    def capture_pair(self,stage):
        """Freeze raw ultrasound + the fixed navigation goal, without inference.

        Each phase gets a fresh manual reference. Only explicit Save Annotation
        writes the completed before/after image and reference error row.
        """
        try:
            if self.pending:
                raise ValueError('Wait for the current Capture to finish')
            if stage not in ('before','after'):
                raise ValueError('Unknown comparison phase')
            w=self.w
            if not w._image_geometry.update():
                raise ValueError('Input geometry is not ready')
            context=self.reference_context()
            v=w._legacy_widget
            if not bool(getattr(v,'_preview_has_target',False)):
                raise ValueError('Select the target in Red Slice first')
            frame=np.array(w._current_max_projection(),dtype=np.uint8,copy=True)
            height,width=frame.shape
            if (width,height)!=tuple(context['dimensions'][:2]):
                raise ValueError('Input image size changed; try again')
            w._latest_projection=np.ascontiguousarray(frame)
            signature=[float(v._preview_target_theta),float(v._preview_target_d),
                       repr(w._image_geometry.signature)]
            token=uuid.uuid4().hex
            metadata=dict(request_id=token,utc=datetime.now(timezone.utc).isoformat(),
                dimensions=[width,height],slicer_reference_at_click=context,
                coordinate_convention=_annotation._pixels.COORDINATE_CONVENTION,
                pair_stage=stage,points_512={},
                source='Slicer current raw ultrasound projection; no detection required')
            if stage=='before':
                target=list(w._motor_target_to_tracker_point_512(*signature[:2]))
                if not all(0<=float(p)<512 for p in target):
                    raise ValueError('Selected target is outside the ultrasound image')
                metadata['points_512']={'target':target}
                world=_annotation.world_from_canonical(target,metadata).tolist()
                self.pair_root=w._hello_epos_root()/PAIR_DIRECTORY_NAME/(
                    datetime.now().strftime('%Y%m%d_%H%M%S_')+token[:8])
                self.pair_root.mkdir(parents=True)
                state=dict(pair_id=token,target_signature=signature,target_512=target,
                           target_world_ras_mm=world,annotations={})
            else:
                if self.pair_root is None:
                    raise ValueError('Capture and save Before Adjustment first')
                state=json.loads((self.pair_root/'pair.json').read_text(encoding='utf-8'))
                if 'before' not in state['annotations']:
                    raise ValueError('Mark and Save Annotation for the Before image first')
                if state['target_signature']!=signature:
                    raise ValueError('Target or geometry changed; start a new Before capture')
                # Preserve the original world-space goal, rather than following
                # either the moved encoder tip or the manual reference.
                target=_annotation.canonical_from_world(state['target_world_ras_mm'],metadata)
                metadata['points_512']={'target':target}
            metadata.update(pair_id=state['pair_id'],pair_root=str(self.pair_root),
                            target_world_ras_mm=state['target_world_ras_mm'])
            folder=self.pair_root/(stage+'_capture_'+token[:8])
            folder.mkdir()
            np.save(folder/'original.npy',frame)
            rgb=np.repeat(frame[:,:,None],3,axis=2)
            self.write_png(folder/'original.png',rgb)
            base=_annotation.draw_target(rgb,target)
            np.save(folder/'comparison_rgb.npy',base)
            (folder/'positions.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
            (self.pair_root/'pair.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
            self.stop_marking()
            self.folder,self.metadata,self.base_rgb=folder,metadata,base
            self.actual_point=None
            self.show(base)
            self.w.capturePathLabel.setText(str(self.pair_root))
            self.status(stage.title()+' captured. Mark Actual Tip, then Save Annotation (green: actual; magenta: target)')
        except Exception as exc:
            self.status('Comparison capture failed: '+str(exc))

    def request(self, _checked=False):
        if self.pending is not None:
            self.status('Capture pending...')
            return
        try:
            w = self.w
            volume = w.inputVolumeSelector.currentNode()
            if not w._initialized or volume is None or volume.GetImageData() is None:
                raise ValueError('Select an ultrasound input and start the tracker first')
            matrix = self.vtk.vtkMatrix4x4()
            volume.GetIJKToRASMatrix(matrix)
            context = dict(volume=volume.GetName(),spacing=list(volume.GetSpacing()),
                dimensions=list(volume.GetImageData().GetDimensions()),
                ijk_to_ras=w._image_geometry._array(matrix).tolist(),
                image_to_world=w._image_geometry._world_matrix(volume.GetParentTransformNode()).tolist(),
                geometry_signature=repr(w._image_geometry.signature),
                angle_correction_gain=w._adjustment_rotation_gain)
            inbox = self.root/'.requests'
            inbox.mkdir(parents=True,exist_ok=True)
            token = uuid.uuid4().hex
            path = inbox/(token+'.request.json')
            temp = path.with_suffix('.tmp')
            now = time.time()
            temp.write_text(json.dumps(dict(requested_unix=now,expires_unix=now+10)),encoding='utf-8')
            temp.replace(path)
            self.stop_marking()
            self.pending = dict(path=path,token=token,deadline=now+10,context=context)
            w.captureButton.enabled = False
            self.status('Capturing the next processed frame...')
            self.timer.start()
        except Exception as exc:
            self.status('Capture failed: '+str(exc))

    def poll(self):
        if self.pending is None:
            self.timer.stop()
            return
        p = self.pending
        response = p['path'].parent/(p['token']+'.response.json')
        try:
            if response.exists():
                reply = json.loads(response.read_text(encoding='utf-8'))
                if not reply.get('ok'):
                    raise ValueError(reply.get('error','Tracker could not capture'))
                folder = Path(reply['folder']).resolve()
                if folder.parent != self.root.resolve():
                    raise ValueError('Unexpected capture output path')
                metadata_path = folder/'positions.json'
                metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
                if metadata['request_id'] != p['token']:
                    raise ValueError('Capture response does not match request')
                # Coordinates can only use the geometry captured with this
                # request if the inference source kept those native dimensions.
                if tuple(metadata['dimensions']) != tuple(p['context']['dimensions'][:2]):
                    raise ValueError('Capture image size changed; make a new Capture')
                rgb = np.load(folder/'comparison_rgb.npy',allow_pickle=False)
                if rgb.shape != (metadata['dimensions'][1],metadata['dimensions'][0],3):
                    raise ValueError('Capture image and coordinates have different dimensions')
                metadata['slicer_reference_at_click'] = p['context']
                metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
                self.w.capturePathLabel.setText(str(folder))
                self.folder, self.metadata = folder, metadata
                self.base_rgb = rgb
                self.actual_point = None
                if repr(self.w._image_geometry.signature) != p['context']['geometry_signature']:
                    self.status('Capture saved; geometry changed, preview not updated')
                else:
                    self.show(self.base_rgb)
                    self.status('Saved. CNN: cyan square | Encoder: yellow + | Multimodal: red X')
                self.finish()
            elif time.time()>p['deadline']:
                raise TimeoutError('No capture response. Start/restart the updated tracker and try again')
        except Exception as exc:
            self.status('Capture failed: '+str(exc))
            self.finish()

    def show(self, rgb):
        w = self.w
        self.volume = w._update_display_volume(self.volume,'NeedleCaptureComparison',
            w._tracker_frame_to_slicer_array(rgb),None)
        # A frozen capture must keep its saved geometry even if the live input
        # spacing/transform changes before the operator annotates it.
        if self.metadata is not None and hasattr(self.volume,'SetIJKToRASMatrix'):
            matrix = self.vtk.vtkMatrix4x4()
            world = _annotation.image_world_matrix(self.metadata)
            for row in range(4):
                for col in range(4):
                    matrix.SetElement(row,col,float(world[row,col]))
            self.volume.SetIJKToRASMatrix(matrix)
            self.volume.SetAndObserveTransformNodeID(None)
        w._show_tracking_in_slice_views()
        yellow = w.slicer_layout_manager().sliceWidget('Yellow')
        if yellow is None:
            raise ValueError('Yellow Slice is not available')
        yellow.mrmlSliceCompositeNode().SetBackgroundVolumeID(self.volume.GetID())
        yellow.mrmlSliceCompositeNode().SetForegroundVolumeID(None)
        yellow.sliceLogic().FitSliceToAll()
        # Keep the Yellow camera convention identical to the live original view.
        red = w.slicer_layout_manager().sliceWidget('Red')
        if red is not None and hasattr(red,'mrmlSliceNode') and hasattr(yellow,'mrmlSliceNode'):
            yellow.mrmlSliceNode().GetSliceToRAS().DeepCopy(red.mrmlSliceNode().GetSliceToRAS())
            yellow.mrmlSliceNode().UpdateMatrices()
            center = _annotation.world_from_canonical((256.,256.),self.metadata)
            yellow.mrmlSliceNode().JumpSliceByCentering(*center)
            yellow.sliceLogic().FitSliceToAll()
        w._capture_view_active = True

    def resume(self, _checked=False):
        self.stop_marking()
        self.w._capture_view_active = False
        self.w._show_tracking_in_slice_views()
        self.status('Live tracking view')

    def open_capture(self):
        if self.pending:
            self.status('Wait for Capture to finish first')
            return
        try:
            path = self.qt.QFileDialog.getExistingDirectory(None,'Open Capture folder',str(self.root))
            if not path:
                return
            self.open_folder(Path(path))
        except Exception as exc:
            self.status('Open Capture failed: '+str(exc))

    def open_folder(self, folder):
            folder = Path(folder)
            metadata = json.loads((folder/'positions.json').read_text(encoding='utf-8'))
            rgb = np.load(folder/'comparison_rgb.npy',allow_pickle=False)
            if tuple(rgb.shape[:2]) != (metadata['dimensions'][1],metadata['dimensions'][0]):
                raise ValueError('Capture image and coordinates have different dimensions')
            _annotation.image_world_matrix(metadata)
            self.stop_marking()
            self.folder,self.metadata,self.base_rgb = folder,metadata,rgb
            if metadata.get('pair_stage') in ('before','after'):
                candidate=Path(metadata['pair_root']).resolve()
                expected=(self.w._hello_epos_root()/PAIR_DIRECTORY_NAME).resolve()
                if candidate.parent!=expected:
                    raise ValueError('Unexpected comparison pair path')
                self.pair_root=candidate
            self.actual_point = None
            self.show(rgb)
            self.w.capturePathLabel.setText(str(folder))
            self.status('Capture opened. Click Mark Actual Tip, then click the needle tip in Yellow')

    def mark_actual_tip(self):
        try:
            if self.pending or self.folder is None or self.base_rgb is None:
                raise ValueError('Make or open a Capture first')
            if self.click_observer is not None:
                self.stop_marking()
                self.status('Manual point placement cancelled')
                return
            raw=np.load(self.folder/'original.npy',allow_pickle=False)
            unmarked=np.repeat(raw[:,:,None],3,axis=2)
            self.show(unmarked if self.actual_point is None else _annotation.draw_reference(unmarked,self.actual_point))
            yellow = self.w.slicer_layout_manager().sliceWidget('Yellow')
            self.click_interactor = yellow.sliceView().interactorStyle().GetInteractor()
            self.click_observer = self.click_interactor.AddObserver('LeftButtonPressEvent',self.on_point_click,1.0)
            self.status('Click the actual needle tip in Yellow (green reference point)')
        except Exception as exc:
            self.stop_marking()
            self.status('Mark Actual Tip failed: '+str(exc))

    def on_point_click(self, caller, _event):
        try:
            yellow = self.w.slicer_layout_manager().sliceWidget('Yellow')
            if (not self.w._capture_view_active or self.pending or yellow is None
                    or yellow.mrmlSliceCompositeNode().GetBackgroundVolumeID()!=self.volume.GetID()):
                self.stop_marking()
                raise ValueError('Capture view changed; click Mark Actual Tip again')
            x,y = caller.GetEventPosition()
            ras = [0.,0.,0.,1.]
            yellow.mrmlSliceNode().GetXYToRAS().MultiplyPoint([float(x),float(y),0.,1.],ras)
            self.actual_point = _annotation.canonical_from_world(np.asarray(ras[:3])/ras[3],self.metadata)
            self.stop_marking()
            self.show(_annotation.draw_reference(self.base_rgb,self.actual_point))
            self.status('Manual reference set. Click Save Annotation to save image and errors')
        except Exception as exc:
            self.status('Point not set: '+str(exc))

    def stop_marking(self):
        if self.click_interactor is not None and self.click_observer is not None:
            self.click_interactor.RemoveObserver(self.click_observer)
        self.click_interactor,self.click_observer = None,None

    def save_annotation(self):
        try:
            if self.folder is None or self.actual_point is None or self.pending:
                raise ValueError('Click Mark Actual Tip and place a point first')
            payload = _annotation.reference_metrics(self.actual_point,self.metadata)
            payload.update(utc=datetime.now(timezone.utc).isoformat(),capture_request_id=self.metadata['request_id'])
            if 'cycle_index' in self.metadata:
                payload.update(cycle_index=self.metadata['cycle_index'], cycle_count=self.metadata['cycle_count'])
            paired=self.metadata.get('pair_stage') in ('before','after')
            if paired:
                payload.update(pair_id=self.metadata['pair_id'],stage=self.metadata['pair_stage'],
                    target_512=self.metadata['points_512']['target'],
                    target_world_ras_mm=self.metadata['target_world_ras_mm'],
                    error_sign='target minus manually annotated actual tip')
            # Version each annotation: re-marking never overwrites the original
            # capture, model coordinates, or an earlier manual annotation.
            folder=self.folder/('annotation_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:6])
            folder.mkdir()
            combined=_annotation.draw_reference(self.base_rgb,self.actual_point)
            original=np.load(self.folder/'original.npy',allow_pickle=False)
            raw_rgb=np.repeat(original[:,:,None],3,axis=2)
            raw_rgb=_annotation.draw_reference(raw_rgb,self.actual_point)
            for name,rgb in [('annotated_comparison.png',combined),('manual_reference.png',raw_rgb)]:
                labels=[(8,22 if paired else 88,'Actual tip (manual)',(0,255,0))]
                if paired and name=='annotated_comparison.png':labels.append((8,44,'Target',(255,0,255)))
                self.write_png(folder/name,rgb,labels)
            np.save(folder/'annotated_rgb.npy',combined)
            (folder/'annotation.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            with (folder/'annotation_errors.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.writer(stream)
                writer.writerow(['method','error_mm','error_512','dx512','dy512'])
                for method,error in payload['errors'].items():
                    writer.writerow([method]+(['','','',''] if error is None else
                        [error['error_mm'],error['error_512'],error['dx512'],error['dy512']]))
            errors=payload['errors']
            summary=' | '.join(key+': '+('N/A' if e is None else f"{e['error_mm']:.2f} mm") for key,e in errors.items())
            self.w.capturePathLabel.setText(str(folder))
            if paired:
                self.save_pair_result(folder,payload)
            elif 'cycle_index' in self.metadata:
                path=Path(self.metadata['cycle_root'])/'cycle_measurements.csv'
                exists=path.exists()
                error=payload['errors']['target']
                with path.open('a',newline='',encoding='utf-8') as stream:
                    writer=csv.writer(stream)
                    if not exists: writer.writerow(['cycle','utc','actual_x512','actual_y512','target_x512','target_y512','error_mm','annotation_folder'])
                    writer.writerow([payload['cycle_index'],payload['utc'],*payload['point_512'],*self.metadata['points_512']['target'],error['error_mm'],str(folder)])
                self.status(f"Cycle {payload['cycle_index']} saved. Actual-to-target: {error['error_mm']:.2f} mm")
            else:
                self.status('Annotation saved. '+summary)
        except Exception as exc:
            self.status('Save Annotation failed: '+str(exc))

    def write_png(self,path,rgb,labels=()):
        height,width=rgb.shape[:2]
        rgba=np.dstack((rgb,np.full((height,width),255,dtype=np.uint8)))
        image=self.qt.QImage(rgba.tobytes(),width,height,self.qt.QImage.Format_RGBA8888).copy()
        if labels:
            painter=self.qt.QPainter(image)
            for x,y,text,color in labels:
                painter.setPen(self.qt.QColor(*color))
                painter.drawText(x,y,text)
            painter.end()
        if not image.save(str(path)):
            raise OSError('Failed to write '+str(path))

    def save_pair_result(self,folder,payload):
        root=Path(self.metadata['pair_root'])
        state=json.loads((root/'pair.json').read_text(encoding='utf-8'))
        stage=payload['stage']
        if state['pair_id']!=payload['pair_id']:
            raise ValueError('Comparison pair ID changed')
        # Versioned source annotations remain intact; root images are the latest
        # explicitly saved annotations for convenient side-by-side comparison.
        shutil.copy2(folder/'annotated_comparison.png',root/(stage+'.png'))
        shutil.copy2(folder/'annotation.json',root/(stage+'.json'))
        error=payload['errors']['target']['error_mm']
        state['annotations'][stage]=dict(error_mm=error,annotation_folder=str(folder),
            utc=payload['utc'],actual_512=payload['point_512'])
        if all(key in state['annotations'] for key in ('before','after')):
            before=state['annotations']['before']['error_mm']
            after=state['annotations']['after']['error_mm']
            state['comparison']=dict(before_error_mm=before,after_error_mm=after,
                improvement_mm=before-after,improvement_percent=100*(before-after)/before if before>1e-9 else None)
        (root/'pair.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
        path=root/'reference_measurements.csv'
        exists=path.exists()
        with path.open('a',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream)
            if not exists:writer.writerow(['pair_id','stage','utc','actual_x512','actual_y512','target_x512','target_y512','error_mm','annotation_folder'])
            writer.writerow([payload['pair_id'],stage,payload['utc'],*payload['point_512'],*payload['target_512'],error,str(folder)])
        self.w.capturePathLabel.setText(str(root))
        if 'comparison' in state:
            c=state['comparison']
            self.status(f"Actual-to-target: {c['before_error_mm']:.2f} → {c['after_error_mm']:.2f} mm | improvement {c['improvement_mm']:+.2f} mm")
        else:
            self.status(f'Before saved: actual-to-target {error:.2f} mm. After Adjust, Capture After Adjustment.')

    def finish(self):
        if self.pending:
            p = self.pending['path']
            for path in (p,p.parent/(self.pending['token']+'.response.json'),
                         p.parent/(self.pending['token']+'.claimed')):
                path.unlink(missing_ok=True)
        self.pending = None
        self.timer.stop()
        self.w.captureButton.enabled = True

    def close(self):
        self.stop_marking()
        self.finish()
