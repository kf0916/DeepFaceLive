import os
import time
from enum import IntEnum

import numpy as np
from modelhub import onnx as onnx_models
from xlib import os as lib_os
from xlib.face import FRect
from xlib.image import ImageProcessor
from xlib.mp import csw as lib_csw
from xlib.python import all_is_not_None

from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState, BackendFaceSwapInfo)


class DetectorType(IntEnum):
    CENTER_FACE = 0
    S3FD = 1
    YOLOV5 = 2

DetectorTypeNames = ['CenterFace', 'S3FD', 'YoloV5']

class FaceSortBy(IntEnum):
    LARGEST = 0
    DIST_FROM_CENTER = 1
    LEFT_RIGHT = 2
    RIGHT_LEFT = 3
    TOP_BOTTOM = 4
    BOTTOM_TOP = 5

FaceSortByNames = ['@FaceDetector.LARGEST', '@FaceDetector.DIST_FROM_CENTER',
                   '@FaceDetector.LEFT_RIGHT', '@FaceDetector.RIGHT_LEFT',
                   '@FaceDetector.TOP_BOTTOM', '@FaceDetector.BOTTOM_TOP' ]

def _iou_ltrb(a, b) -> float:
    """IoU of two bboxes in FRect.as_ltrb_bbox layout [l, r, t, b]"""
    inter_l, inter_t = max(a[0], b[0]), max(a[2], b[2])
    inter_r, inter_b = min(a[1], b[1]), min(a[3], b[3])
    if inter_r <= inter_l or inter_b <= inter_t:
        return 0.0
    inter = (inter_r-inter_l)*(inter_b-inter_t)
    union = (a[1]-a[0])*(a[3]-a[2]) + (b[1]-b[0])*(b[3]-b[2]) - inter
    return inter/union if union > 0 else 0.0

def _center_dist_ltrb(a, b) -> float:
    """
    center distance of two bboxes [l, r, t, b] normalized by the mean box
    size. 0 = same place, ~1 = boxes about one box-width apart
    """
    scale = ((a[1]-a[0]) + (b[1]-b[0]) + (a[3]-a[2]) + (b[3]-b[2])) * 0.25
    if scale <= 0:
        return 1e6
    dx = (a[0]+a[1])*0.5 - (b[0]+b[1])*0.5
    dy = (a[2]+a[3])*0.5 - (b[2]+b[3])*0.5
    return float(np.hypot(dx, dy)) / scale

def _track_debug(msg : str):
    # point the DFL_TRACK_DEBUG env var to a file path to trace
    # track create / match / miss / expire events from the worker
    log_path = os.environ.get('DFL_TRACK_DEBUG')
    if not log_path:
        return
    try:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f'{time.strftime("%H:%M:%S")} {msg}\n')
    except:
        pass

class FaceDetector(BackendHost):
    def __init__(self,  weak_heap :  BackendWeakHeap,
                        reemit_frame_signal : BackendSignal,
                        bc_in : BackendConnection,
                        bc_out : BackendConnection,
                        backend_db : BackendDB = None):
        self._weak_heap = weak_heap
        self._bc_out = bc_out
        super().__init__(backend_db=backend_db,
                         sheet_cls=Sheet,
                         worker_cls=FaceDetectorWorker,
                         worker_state_cls=WorkerState,
                         worker_start_args=[weak_heap, reemit_frame_signal, bc_in, bc_out] )

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()

    def get_weak_heap(self) -> BackendWeakHeap: return self._weak_heap
    def get_bc_out(self) -> BackendConnection: return self._bc_out

class FaceDetectorWorker(BackendWorker):
    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal,
                       bc_in : BackendConnection,
                       bc_out : BackendConnection):

        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.pending_bcd = None

        self.temporal_rects = []
        # persistent IoU tracks: track_id -> {'bbox': smoothed ltrb, 'buf': [4pts], 'missed': int}
        self.tracks = {}
        self.next_track_id = 0
        self.CenterFace = None
        self.S3FD = None
        self.YoloV5Face = None

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()
        cs.detector_type.call_on_selected(self.on_cs_detector_type)
        cs.device.call_on_selected(self.on_cs_devices)
        cs.fixed_window_size.call_on_number(self.on_cs_fixed_window_size)
        cs.threshold.call_on_number(self.on_cs_threshold)
        cs.max_faces.call_on_number(self.on_cs_max_faces)
        cs.sort_by.call_on_selected(self.on_cs_sort_by)
        cs.track_face_ids.call_on_flag(self.on_cs_track_face_ids)
        cs.temporal_smoothing.call_on_number(self.on_cs_temporal_smoothing)

        cs.detector_type.enable()
        cs.detector_type.set_choices(DetectorType, DetectorTypeNames, none_choice_name=None)
        cs.detector_type.select(state.detector_type if state.detector_type is not None else DetectorType.YOLOV5)


    def on_cs_detector_type(self, idx, detector_type):
        state, cs = self.get_state(), self.get_control_sheet()

        if state.detector_type == detector_type:
            if detector_type == DetectorType.CENTER_FACE:
                cs.device.enable()
                cs.device.set_choices( onnx_models.CenterFace.get_available_devices(), none_choice_name='@misc.menu_select')
                cs.device.select(state.center_face_state.device)
            elif detector_type == DetectorType.S3FD:
                cs.device.enable()
                cs.device.set_choices (onnx_models.S3FD.get_available_devices(), none_choice_name='@misc.menu_select')
                cs.device.select(state.S3FD_state.device)
            elif detector_type == DetectorType.YOLOV5:
                cs.device.enable()
                cs.device.set_choices (onnx_models.YoloV5Face.get_available_devices(), none_choice_name='@misc.menu_select')
                cs.device.select(state.YoloV5_state.device)
        else:
            state.detector_type = detector_type
            self.save_state()
            self.restart()



    def on_cs_devices(self, idx, device):
        state, cs = self.get_state(), self.get_control_sheet()
        detector_type = state.detector_type

        if device is not None and \
           (detector_type == DetectorType.CENTER_FACE and state.center_face_state.device == device) or \
           (detector_type == DetectorType.S3FD and state.S3FD_state.device == device) or \
           (detector_type == DetectorType.YOLOV5 and state.YoloV5_state.device == device):

            detector_state = state.get_detector_state()

            cs.max_faces.enable()
            cs.max_faces.set_config(lib_csw.Number.Config(min=0, max=256, step=1, decimals=0, allow_instant_update=True))
            cs.max_faces.set_number(detector_state.max_faces or 1)

            if detector_type in [DetectorType.CENTER_FACE, DetectorType.S3FD, DetectorType.YOLOV5]:
                cs.fixed_window_size.enable()
                cs.fixed_window_size.set_config(lib_csw.Number.Config(min=0, max=4096, step=32, decimals=0, zero_is_auto=True, allow_instant_update=True))
                cs.fixed_window_size.set_number(detector_state.fixed_window_size if detector_state.fixed_window_size is not None else 480)

                cs.threshold.enable()
                cs.threshold.set_config(lib_csw.Number.Config(min=0.01, max=1.0, step=0.01, decimals=2, allow_instant_update=True))
                cs.threshold.set_number(detector_state.threshold if detector_state.threshold is not None else 0.5)

                cs.sort_by.enable()
                cs.sort_by.set_choices(FaceSortBy, FaceSortByNames)
                cs.sort_by.select(detector_state.sort_by if detector_state.sort_by is not None else FaceSortBy.LARGEST)

                cs.temporal_smoothing.enable()
                cs.temporal_smoothing.set_config(lib_csw.Number.Config(min=1, max=150, step=1, allow_instant_update=True))
                cs.temporal_smoothing.set_number(detector_state.temporal_smoothing if detector_state.temporal_smoothing is not None else 1)

                cs.track_face_ids.enable()
                cs.track_face_ids.set_flag(detector_state.track_face_ids if detector_state.track_face_ids is not None else True)

            if detector_type == DetectorType.CENTER_FACE:
                self.CenterFace = onnx_models.CenterFace(device)
            elif detector_type == DetectorType.S3FD:
                self.S3FD = onnx_models.S3FD(device)
            elif detector_type == DetectorType.YOLOV5:
                self.YoloV5Face = onnx_models.YoloV5Face(device)
        else:
            if detector_type == DetectorType.CENTER_FACE:
                state.center_face_state.device = device
            elif detector_type == DetectorType.S3FD:
                state.S3FD_state.device = device
            elif detector_type == DetectorType.YOLOV5:
                state.YoloV5_state.device = device

            self.save_state()
            self.restart()


    def on_cs_fixed_window_size(self, fixed_window_size):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.fixed_window_size.get_config()
        fixed_window_size = state.get_detector_state().fixed_window_size = int(np.clip(fixed_window_size, cfg.min, cfg.max))
        cs.fixed_window_size.set_number(fixed_window_size)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_threshold(self, threshold):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.threshold.get_config()
        threshold = state.get_detector_state().threshold = np.clip(threshold, cfg.min, cfg.max)
        cs.threshold.set_number(threshold)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_max_faces(self, max_faces):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.max_faces.get_config()
        max_faces = state.get_detector_state().max_faces = np.clip(max_faces, cfg.min, cfg.max)
        cs.max_faces.set_number(max_faces)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_sort_by(self, idx, sort_by):
        state, cs = self.get_state(), self.get_control_sheet()
        state.get_detector_state().sort_by = sort_by
        # renumber faces immediately with the new rule. with tracking on this
        # is also the manual "re-lock" the user can trigger any time
        if len(self.tracks) != 0:
            _track_debug(f'clear by sort_by change (had {len(self.tracks)} tracks)')
        self.tracks = {}
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_track_face_ids(self, track_face_ids):
        state, cs = self.get_state(), self.get_control_sheet()
        state.get_detector_state().track_face_ids = track_face_ids
        if len(self.tracks) != 0:
            _track_debug(f'clear by track_face_ids toggle (had {len(self.tracks)} tracks)')
        self.tracks = {}
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_temporal_smoothing(self, temporal_smoothing):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.temporal_smoothing.get_config()
        temporal_smoothing = state.get_detector_state().temporal_smoothing = int(np.clip(temporal_smoothing, cfg.min, cfg.max))
        if temporal_smoothing == 1:
            self.temporal_rects = []
        cs.temporal_smoothing.set_number(temporal_smoothing)
        self.save_state()
        self.reemit_frame_signal.send()

    # an unmatched track is forgotten only after this many frames, so a person
    # that turns away or is briefly occluded keeps its face_id when re-detected.
    # while missed it holds the face_id order; see TRACK_MISSED_HOLD below
    TRACK_MAX_MISSED = 900
    # how long a missed track keeps emitting its frozen last position; after
    # that it goes dormant: no output, but the face_id slot is kept in memory.
    # keep this short (~0.5 s): a long hold leaves a zombie box parked at the
    # last seen position while the real face keeps moving
    TRACK_MISSED_HOLD = 15
    TRACK_IOU_THRESHOLD = 0.1
    # center-distance fallback (in mean-box-size units) for when box jitter or
    # fast motion momentarily breaks IoU against the predicted position. the
    # detector moves a face ~1 box width between ticks at typical fps, so a
    # tighter gate churns one new track per few frames and parks zombies
    TRACK_DIST_THRESHOLD = 1.5
    TRACK_MAX_COUNT = 64
    _track_cfg_logged = False

    def _sort_rects(self, rects, sort_by):
        if sort_by == FaceSortBy.LARGEST:
            return FRect.sort_by_area_size(rects)
        elif sort_by == FaceSortBy.DIST_FROM_CENTER:
            return FRect.sort_by_dist_from_2D_point(rects, 0.5, 0.5)
        elif sort_by == FaceSortBy.LEFT_RIGHT:
            return FRect.sort_by_dist_from_horizontal_point(rects, 0)
        elif sort_by == FaceSortBy.RIGHT_LEFT:
            return FRect.sort_by_dist_from_horizontal_point(rects, 1)
        elif sort_by == FaceSortBy.TOP_BOTTOM:
            return FRect.sort_by_dist_from_vertical_point(rects, 0)
        elif sort_by == FaceSortBy.BOTTOM_TOP:
            return FRect.sort_by_dist_from_vertical_point(rects, 1)
        return list(rects)

    def _track_faces(self, rects, sort_by, temporal_smoothing, is_frame_reemitted, max_faces):
        """
        bind detections to persistent tracks with IoU against the position
        predicted from the track velocity, so face_id keeps pointing to the
        same person across frames. face_id order is track acquisition order;
        faces appearing in the same frame are numbered with the current
        sort_by rule. a missed track emits its frozen last position for
        TRACK_MISSED_HOLD frames to hold the face_id order, then goes dormant
        (no output) until re-acquired near its last position or forgotten
        after TRACK_MAX_MISSED frames.
        returns the list of (possibly smoothed) FRect ordered by face_id
        """
        # greedy best-score first match. few faces, O(n^2) is fine
        pairs = []
        for ri, rect in enumerate(rects):
            bbox = rect.as_ltrb_bbox()
            for tid, track in self.tracks.items():
                # predicted position is the only clue separating two faces
                # while they physically cross each other
                pred = track['bbox'] + track['vel']
                score = _iou_ltrb(bbox, pred)
                if score < self.TRACK_IOU_THRESHOLD:
                    dist = _center_dist_ltrb(bbox, pred)
                    if dist < self.TRACK_DIST_THRESHOLD:
                        # ranked strictly below any real IoU match
                        score = self.TRACK_IOU_THRESHOLD * (1.0 - dist/self.TRACK_DIST_THRESHOLD)
                    else:
                        continue
                pairs.append((score, ri, tid))
        pairs.sort(key=lambda x: x[0], reverse=True)

        rect_track, track_rect = {}, {}
        for score, ri, tid in pairs:
            if ri in rect_track or tid in track_rect:
                continue
            rect_track[ri] = tid
            track_rect[tid] = ri
            _track_debug(f'match id={tid} score={score:.3f}')

        # brand new faces get ids in the order given by the sort rule
        new_rects = self._sort_rects([rects[ri] for ri in range(len(rects)) if ri not in rect_track], sort_by)
        for rect in new_rects:
            for ri in range(len(rects)):
                if ri not in rect_track and rects[ri] is rect:
                    tid = self.next_track_id
                    rect_track[ri] = tid
                    track_rect[tid] = ri
                    self.tracks[tid] = {'bbox' : rect.as_ltrb_bbox(),
                                        'vel' : np.zeros(4, np.float32),
                                        'out_pts' : rect.as_4pts(),
                                        'buf' : [], 'missed' : 0}
                    self.next_track_id += 1
                    _track_debug(f'create id={tid} bbox={rect.as_ltrb_bbox()}')
                    break

        while len(self.tracks) > self.TRACK_MAX_COUNT:
            # cap runaway track creation on noisy crowd detections
            worst = max(self.tracks.keys(), key=lambda tid: self.tracks[tid]['missed'])
            _track_debug(f'evict id={worst}')
            del self.tracks[worst]

        face_urects = []
        for tid in sorted(self.tracks.keys()):
            track = self.tracks[tid]

            if tid in track_rect:
                rect = rects[track_rect[tid]]

                if temporal_smoothing != 1:
                    if not is_frame_reemitted or len(track['buf']) == 0:
                        # stale history from before a long absence should not be averaged in
                        if track['missed'] > 2:
                            track['buf'] = []
                        track['buf'].append( rect.as_4pts() )

                    if len(track['buf']) != 0:
                        track['buf'] = track['buf'][-temporal_smoothing:]
                        face_urect = FRect.from_4pts ( np.mean(track['buf'],0 ) )
                    else:
                        face_urect = rect
                else:
                    face_urect = rect

                new_bbox = face_urect.as_ltrb_bbox()
                track['vel'] = 0.6*track['vel'] + 0.4*(new_bbox - track['bbox'])
                track['bbox'] = new_bbox
                track['out_pts'] = face_urect.as_4pts()
                track['missed'] = 0
                face_urects.append(face_urect)

            elif not is_frame_reemitted:
                track['missed'] += 1
                if track['missed'] > self.TRACK_MAX_MISSED:
                    del self.tracks[tid]    # ids monotonically grow, never reused
                    _track_debug(f'expire id={tid}')
                    continue
                if track['missed'] <= self.TRACK_MISSED_HOLD:
                    # face briefly lost: hold its slot with the last known position
                    _track_debug(f'miss id={tid} n={track["missed"]}')
                    face_urects.append( FRect.from_4pts(track['out_pts']) )
                elif track['missed'] == self.TRACK_MISSED_HOLD + 1:
                    # dormant: freeze velocity so a much later re-acquisition
                    # matches against the true last position, not a phantom
                    # extrapolation, and stop counting this track's idle frames
                    # in the debug stream
                    track['vel'] = np.zeros(4, np.float32)
                    _track_debug(f"dormant id={tid} first_pt={track['out_pts'][0]}")

            else:
                # re-emitted frame (paused video): keep the last output stable,
                # but dormant tracks stay silent like in the miss branch
                if track['missed'] <= self.TRACK_MISSED_HOLD:
                    face_urects.append( FRect.from_4pts(track['out_pts']) )

        if max_faces != 0 and len(face_urects) > max_faces:
            face_urects = face_urects[:max_faces]

        return face_urects

    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self.pending_bcd is None:
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)
                is_frame_reemitted = bcd.get_is_frame_reemitted()

                detector_type = state.detector_type
                if (detector_type == DetectorType.CENTER_FACE and self.CenterFace is not None) or \
                    (detector_type == DetectorType.S3FD and self.S3FD is not None) or \
                    (detector_type == DetectorType.YOLOV5 and self.YoloV5Face is not None):

                    detector_state = state.get_detector_state()

                    frame_image_name = bcd.get_frame_image_name()
                    frame_image = bcd.get_image(frame_image_name)

                    if frame_image is not None:
                        _,H,W,_ = ImageProcessor(frame_image).get_dims()

                        rects = []
                        if detector_type == DetectorType.CENTER_FACE:
                            rects = self.CenterFace.extract (frame_image, threshold=detector_state.threshold, fixed_window=detector_state.fixed_window_size)[0]
                        elif detector_type == DetectorType.S3FD:
                            rects = self.S3FD.extract (frame_image, threshold=detector_state.threshold, fixed_window=detector_state.fixed_window_size)[0]
                        elif detector_type == DetectorType.YOLOV5:
                            rects = self.YoloV5Face.extract (frame_image, threshold=detector_state.threshold, fixed_window=detector_state.fixed_window_size)[0]

                        # to list of FaceURect
                        rects = [ FRect.from_ltrb( (l/W, t/H, r/W, b/H) ) for l,t,r,b in rects ]

                        if os.environ.get('DFL_TRACK_DEBUG'):
                            # raw detector view per frame: lets an offline analysis
                            # rebuild what the detector saw vs what tracking emitted
                            if not FaceDetectorWorker._track_cfg_logged:
                                FaceDetectorWorker._track_cfg_logged = True
                                _track_debug(f"cfg th={float(detector_state.threshold):.2f} "
                                             f"fws={int(detector_state.fixed_window_size)} "
                                             f"max_faces={int(detector_state.max_faces)} "
                                             f"sort={int(detector_state.sort_by)} "
                                             f"lock={detector_state.track_face_ids}")
                            _track_debug('det n=%d ' % len(rects) + ' | '.join(
                                '%.2f,%.2f w%.3f' % ((l+r)*0.5, (t+b)*0.5, r-l)
                                for l, r, t, b in (rc.as_ltrb_bbox() for rc in rects)))

                        track_face_ids = detector_state.track_face_ids if detector_state.track_face_ids is not None else True
                        temporal_smoothing = detector_state.temporal_smoothing

                        if track_face_ids:
                            face_urects = self._track_faces(rects, detector_state.sort_by,
                                                            temporal_smoothing, is_frame_reemitted,
                                                            detector_state.max_faces)
                        else:
                            # legacy: face_id is just the per-frame sort position
                            face_urects = self._sort_rects(rects, detector_state.sort_by)

                            max_faces = detector_state.max_faces
                            if max_faces != 0 and len(face_urects) > max_faces:
                                face_urects = face_urects[:max_faces]

                            if temporal_smoothing != 1 and len(face_urects) != 0:
                                if len(self.temporal_rects) != len(face_urects):
                                    self.temporal_rects = [ [] for _ in range(len(face_urects)) ]

                                for face_id, face_urect in enumerate(face_urects):
                                    if not is_frame_reemitted or len(self.temporal_rects[face_id]) == 0:
                                        self.temporal_rects[face_id].append( face_urect.as_4pts() )

                                    self.temporal_rects[face_id] = self.temporal_rects[face_id][-temporal_smoothing:]

                                    face_urects[face_id] = FRect.from_4pts ( np.mean(self.temporal_rects[face_id],0 ) )

                        for face_urect in face_urects:
                            if face_urect.get_area() != 0:
                                fsi = BackendFaceSwapInfo()
                                fsi.image_name = frame_image_name
                                fsi.face_urect = face_urect
                                bcd.add_face_swap_info(fsi)

                    self.stop_profile_timing()
                    self.pending_bcd = bcd


        if self.pending_bcd is not None:
            if self.bc_out.is_full_read(1):
                self.bc_out.write(self.pending_bcd)
                self.pending_bcd = None
            else:
                time.sleep(0.001)


class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.detector_type = lib_csw.DynamicSingleSwitch.Client()
            self.device = lib_csw.DynamicSingleSwitch.Client()
            self.sort_by = lib_csw.DynamicSingleSwitch.Client()
            self.track_face_ids = lib_csw.Flag.Client()
            self.fixed_window_size = lib_csw.Number.Client()
            self.threshold = lib_csw.Number.Client()
            self.max_faces = lib_csw.Number.Client()
            self.temporal_smoothing = lib_csw.Number.Client()

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.detector_type = lib_csw.DynamicSingleSwitch.Host()
            self.device = lib_csw.DynamicSingleSwitch.Host()
            self.sort_by = lib_csw.DynamicSingleSwitch.Host()
            self.track_face_ids = lib_csw.Flag.Host()
            self.fixed_window_size = lib_csw.Number.Host()
            self.threshold = lib_csw.Number.Host()
            self.max_faces = lib_csw.Number.Host()
            self.temporal_smoothing = lib_csw.Number.Host()

class DetectorState(BackendWorkerState):
    fixed_window_size : int = None
    threshold : float = None
    max_faces : int = None
    sort_by : FaceSortBy = None
    track_face_ids : bool = None
    temporal_smoothing : int = None

class CenterFaceState(BackendWorkerState):
    device = None

class S3FDState(BackendWorkerState):
    device = None

class YoloV5FaceState(BackendWorkerState):
    device = None

class WorkerState(BackendWorkerState):
    def __init__(self):
        self.detector_type : DetectorType = None
        self.detector_state = {}
        self.center_face_state = CenterFaceState()
        self.S3FD_state = S3FDState()
        self.YoloV5_state = YoloV5FaceState()

    def get_detector_state(self) -> DetectorState:
        state = self.detector_state.get(self.detector_type, None)
        if state is None:
            state = self.detector_state[self.detector_type] = DetectorState()
        return state
