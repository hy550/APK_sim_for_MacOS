"""
Native Apple Silicon Neural Engine (ANE) OCR engine for ALAS on macOS.

Drop-in subclass of OnnxOcr that runs the DenseNet-lite CNN backbone + fused
Bidirectional GRU i2h projection 100% on the Apple Neural Engine via CoreML
EnumeratedShapes with zero-copy FP16 IOSurface buffers, and executes the
Bidirectional GRU recurrence + output linear classifier + softmax + CTC decode
via Apple Accelerate AMX inside bin/ane_models/libalas_ane_vision.dylib.

Models: bin/ane_models/<lang>.mlmodelc + <lang>.gru.bin, compiled from
bin/onnx_models/<lang>.onnx by dev_tools/ocr_ane/build_ane_models.py and tied
to bin/cnocr_models/<lang> .params SHA-256 via bin/ane_models/manifest.json.
"""
import ctypes
import json
import os
import threading

import cv2
import numpy as np

try:
    from module.logger import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from module.ocr.onnx_ocr import (
    IMG_HEIGHT,
    OnnxModelMismatch,
    OnnxOcr,
    SEQ_LEN_CMPR_RATIO,
    _sha256,
    read_charset,
)

ANE_MODEL_DIR = os.environ.get('ALAS_ANE_MODEL_DIR', './bin/ane_models')

_lib_lock = threading.Lock()
_lib_instance = None
_ane_manifest_cache = {}


class AneModelMismatch(OnnxModelMismatch):
    pass


def _ane_manifest(model_dir):
    if model_dir not in _ane_manifest_cache:
        with open(os.path.join(model_dir, 'manifest.json'), encoding='utf-8') as fp:
            _ane_manifest_cache[model_dir] = json.load(fp)
    return _ane_manifest_cache[model_dir]


def _load_ane_lib(model_dir=None):
    global _lib_instance
    if _lib_instance is not None:
        return _lib_instance
    with _lib_lock:
        if _lib_instance is not None:
            return _lib_instance
        base = model_dir or os.environ.get('ALAS_ANE_MODEL_DIR', ANE_MODEL_DIR)
        lib_path = os.path.abspath(os.path.join(base, 'libalas_ane_vision.dylib'))
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f'Native ANE vision library not found: {lib_path}')
        lib = ctypes.CDLL(lib_path)

        lib.alas_ane_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.alas_ane_create.restype = ctypes.c_void_p

        lib.alas_ane_destroy.argtypes = [ctypes.c_void_p]
        lib.alas_ane_destroy.restype = None

        lib.alas_ane_num_classes.argtypes = [ctypes.c_void_p]
        lib.alas_ane_num_classes.restype = ctypes.c_int32

        lib.alas_ane_max_width.argtypes = [ctypes.c_void_p]
        lib.alas_ane_max_width.restype = ctypes.c_int32

        lib.alas_ane_infer_probs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.alas_ane_infer_probs.restype = ctypes.c_int32

        lib.alas_ane_infer_ctc.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        lib.alas_ane_infer_ctc.restype = ctypes.c_int32

        lib.alas_ane_neural_footprint_bytes.argtypes = []
        lib.alas_ane_neural_footprint_bytes.restype = ctypes.c_uint64

        lib.alas_ane_verify_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.alas_ane_verify_plan.restype = ctypes.c_int32

        _lib_instance = lib
        return lib


def ane_neural_footprint_mb(model_dir=None):
    """Return current process Apple Neural Engine memory footprint in MB."""
    lib = _load_ane_lib(model_dir)
    return lib.alas_ane_neural_footprint_bytes() / 1_000_000.0


def verify_ane_plan(mlmodelc_path, model_dir=None):
    """Return dict {total, ane, gpu, cpu} from CoreML MLComputePlan."""
    lib = _load_ane_lib(model_dir)
    tot, ane, gpu, cpu = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
    rc = lib.alas_ane_verify_plan(
        os.path.abspath(mlmodelc_path).encode('utf-8'),
        ctypes.byref(tot), ctypes.byref(ane), ctypes.byref(gpu), ctypes.byref(cpu),
    )
    if rc != 0:
        raise RuntimeError(f'alas_ane_verify_plan failed (rc={rc}) for {mlmodelc_path}')
    return {'total': tot.value, 'ane': ane.value, 'gpu': gpu.value, 'cpu': cpu.value}


class AneOcr(OnnxOcr):
    """Apple Neural Engine OCR engine with exact OnnxOcr/AlOcr API parity."""
    CNOCR_CONTEXT = 'ane'
    engine_name = 'ane'

    def __init__(self, model_name='densenet-lite-gru', model_epoch=None, cand_alphabet=None,
                 root=None, context='ane', name=None):
        super().__init__(model_name=model_name, model_epoch=model_epoch, cand_alphabet=cand_alphabet,
                         root=root, context=context, name=name)
        self._ane_handle = None
        self._lib = None
        self._num_classes = 0
        self._max_width = 0
        self._cand_mask = None
        self._out_ids = None
        self._fallback_onnx = None

    def init(self, model_name='densenet-lite-gru', model_epoch=None, cand_alphabet=None,
             root=None, context='ane', name=None):
        if model_name != 'densenet-lite-gru':
            raise AneModelMismatch(f'Only densenet-lite-gru is compiled for ANE, not {model_name}')
        model_dir = os.environ.get('ALAS_ANE_MODEL_DIR', ANE_MODEL_DIR)
        self._model_dir = root
        lang = name or os.path.basename(os.path.normpath(root))
        entry = _ane_manifest(model_dir)['models'].get(lang)
        if entry is None:
            raise AneModelMismatch(f'No ANE model for {lang} in {model_dir}')
        params = os.path.join(root, '%s-%s-%04d.params' % (self.MODEL_FILE_PREFIX, model_name, model_epoch))
        if (entry['epoch'] != model_epoch
                or not os.path.exists(params)
                or _sha256(params) != entry['source_params_sha256']):
            raise AneModelMismatch(
                f'{lang}: ANE model was compiled from different cnocr weights ({params}); '
                f're-run dev_tools/ocr_ane/build_ane_models.py'
            )
        mlmodelc_path = os.path.abspath(os.path.join(model_dir, lang + '.mlmodelc'))
        gru_bin_path = os.path.abspath(os.path.join(model_dir, lang + '.gru.bin'))
        if not os.path.isdir(mlmodelc_path):
            raise FileNotFoundError(f'Compiled CoreML ANE bundle not found: {mlmodelc_path}')
        if not os.path.isfile(gru_bin_path):
            raise FileNotFoundError(f'ANE GRU/FC weights not found: {gru_bin_path}')
        if _sha256(gru_bin_path) != entry['gru_bin_sha256']:
            raise AneModelMismatch(f'{gru_bin_path} does not match manifest.json')

        self._alphabet, self._inv_alph_dict = read_charset(os.path.join(root, 'label_cn.txt'))
        self._cand_alph_idx = None
        self._cand_mask = None

        lib = _load_ane_lib(model_dir)
        # 0 = MLComputeUnits.cpuAndNeuralEngine (forces ANE, 0% GPU interference)
        compute_units = int(os.environ.get('ALAS_ANE_COMPUTE_UNITS', '0'))
        logger.info('Loading OCR model (ANE): %s' % mlmodelc_path)
        handle = lib.alas_ane_create(
            mlmodelc_path.encode('utf-8'),
            gru_bin_path.encode('utf-8'),
            compute_units,
        )
        if not handle:
            raise RuntimeError(f'Failed to initialize Apple Neural Engine model: {mlmodelc_path}')

        self._lib = lib
        self._ane_handle = handle
        self._num_classes = int(lib.alas_ane_num_classes(handle))
        self._max_width = int(lib.alas_ane_max_width(handle))
        self._out_ids = np.zeros(max(512, self._max_width // SEQ_LEN_CMPR_RATIO + 16), dtype=np.int32)
        if cand_alphabet is not None:
            self._set_cand(cand_alphabet)

    def __del__(self):
        handle = getattr(self, '_ane_handle', None)
        lib = getattr(self, '_lib', None)
        if handle and lib:
            try:
                lib.alas_ane_destroy(handle)
            except Exception:
                pass
            self._ane_handle = None

    def _set_cand(self, cand_alphabet):
        if cand_alphabet is None:
            self._cand_alph_idx = None
            self._cand_mask = None
        else:
            idxs = sorted([0] + [self._inv_alph_dict[word] for word in cand_alphabet])
            self._cand_alph_idx = idxs
            mask = np.zeros(self._num_classes, dtype=np.uint8)
            mask[idxs] = 1
            self._cand_mask = np.ascontiguousarray(mask, dtype=np.uint8)

    def _get_fallback_onnx(self):
        if self._fallback_onnx is None:
            self._fallback_onnx = OnnxOcr(*self._args)
            self._fallback_onnx._ensure_loaded()
        return self._fallback_onnx

    def _ocr_lines(self, img_list):
        if len(img_list) == 0:
            return []

        lib = self._lib
        handle = self._ane_handle
        alphabet = self._alphabet
        max_w = self._max_width
        out_ids = self._out_ids
        out_ptr = out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        max_out = int(out_ids.shape[0])
        mask_ptr = (
            self._cand_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if self._cand_mask is not None
            else None
        )

        results = []
        for img in img_list:
            new_width = int(round(IMG_HEIGHT / img.shape[0] * img.shape[1]))
            if new_width < SEQ_LEN_CMPR_RATIO:
                # Match OnnxOcr / cnocr behavior on ultra-narrow (<4px) strips
                raise ValueError(f'OCR image width after resize ({new_width}px) is < {SEQ_LEN_CMPR_RATIO}px')
            if new_width > max_w:
                # Rare oversized strip (>640px): seamlessly fall back to ONNX Runtime for this line
                fb = self._get_fallback_onnx()
                fb._cand_alph_idx = self._cand_alph_idx
                results.append(fb._ocr_lines([img])[0])
                continue

            resized = cv2.resize(img, (new_width, IMG_HEIGHT))
            arr = np.ascontiguousarray(resized.astype(np.float32) / 255.0, dtype=np.float32)
            valid_steps = new_width // SEQ_LEN_CMPR_RATIO
            n = lib.alas_ane_infer_ctc(
                handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                new_width,
                valid_steps,
                mask_ptr,
                out_ptr,
                max_out,
            )
            if n < 0:
                raise RuntimeError(f'ANE OCR inference failed (rc={n}, width={new_width})')
            results.append([
                alphabet[int(out_ids[i])] if alphabet[int(out_ids[i])] != '<space>' else ' '
                for i in range(n)
            ])
        return results
