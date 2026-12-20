#!/usr/bin/env python3
"""
Compile ALAS ONNX OCR models (bin/onnx_models/*.onnx) into native Apple Silicon
CoreML Neural Engine (.mlmodelc) + compact Accelerate AMX GRU/FC weight bundles
in bin/ane_models/.

Pure Python + Apple Xcode `xcrun coremlcompiler`: zero extra Python dependencies
(no mxnet, onnx, torch, or coremltools required).

Architecture split per model:
  1. <lang>.mlmodelc (runs 100% on Apple Silicon ANE via EnumeratedShapes):
     - Entire DenseNet-lite CNN backbone (14 Conv + 13 BatchNorm + 14 ReLU +
       5 Concat + 3 MaxPool)
     - Fused 2x1 Conv2D implementing BOTH forward & backward Bidirectional GRU
       input-to-hidden projections (256x2=512 -> 2x384=768, with b_ih bias)
     - Single unbroken CoreML NeuralNetwork graph, FP16 IOSurface I/O, zero
       CPU/GPU fallback, fixed EnumeratedShapes buckets (zero runtime recompile)
  2. <lang>.gru.bin (read by libalas_ane_vision.dylib for Accelerate AMX):
     - Bidirectional GRU hidden-to-hidden weights R (2, 384, 128) & b_r (2, 384)
     - Output classifier pred_fc_weight (C, 256) & pred_fc_bias (C,)
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ONNX_DIR = os.path.join(ROOT, 'bin', 'onnx_models')
ANE_DIR = os.path.join(ROOT, 'bin', 'ane_models')

# Width buckets (all multiples of 4) for CoreML EnumeratedShapes on ANE.
# Covers 100% of real ALAS single-line OCR crops (min ~12px, p50 119px, max 280px)
# plus wide multi-word Chinese/JP lines up to 640px without runtime recompilation.
WIDTH_BUCKETS = [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 260, 288, 352, 480, 640]
GRU_BIN_MAGIC = b'ALASANE1'


# ---- Minimal pure-Python ONNX protobuf reader ----

def _read_varint(buf, pos):
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v, pos = _read_varint(buf, pos)
            yield fnum, wtype, v
        elif wtype == 1:
            yield fnum, wtype, buf[pos:pos + 8]
            pos += 8
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            yield fnum, wtype, buf[pos:pos + ln]
            pos += ln
        elif wtype == 5:
            yield fnum, wtype, buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f'Unsupported protobuf wire type {wtype}')


def _parse_attr(b):
    name = ''
    f_val = None
    i_val = None
    s_val = None
    ints = []
    for fn, wt, v in _iter_fields(b):
        if fn == 1:
            name = v.decode('utf-8')
        elif fn == 2:
            f_val = struct.unpack('<f', v)[0]
        elif fn == 3:
            i_val = v if v < (1 << 63) else v - (1 << 64)
        elif fn == 4:
            s_val = v.decode('utf-8')
        elif fn == 8:  # repeated int64 ints
            if wt == 0:
                ints.append(v if v < (1 << 63) else v - (1 << 64))
            else:
                p = 0
                while p < len(v):
                    iv, p = _read_varint(v, p)
                    ints.append(iv if iv < (1 << 63) else iv - (1 << 64))
    if ints:
        return name, ints
    if s_val is not None:
        return name, s_val
    if f_val is not None:
        return name, f_val
    return name, i_val


def _parse_node(b):
    ins, outs, op, name, attrs = [], [], '', '', {}
    for fn, wt, v in _iter_fields(b):
        if fn == 1:
            ins.append(v.decode('utf-8'))
        elif fn == 2:
            outs.append(v.decode('utf-8'))
        elif fn == 3:
            name = v.decode('utf-8')
        elif fn == 4:
            op = v.decode('utf-8')
        elif fn == 5:
            an, av = _parse_attr(v)
            attrs[an] = av
    return op, name, ins, outs, attrs


def _parse_tensor(b):
    dims, dtype, name, raw, floats, int64s = [], 0, '', b'', [], []
    for fn, wt, v in _iter_fields(b):
        if fn == 1:
            if wt == 0:
                dims.append(v)
            else:
                p = 0
                while p < len(v):
                    iv, p = _read_varint(v, p)
                    dims.append(iv)
        elif fn == 2:
            dtype = v
        elif fn == 4:
            if wt == 5:
                floats.append(struct.unpack('<f', v)[0])
            else:
                floats.extend(struct.unpack(f'<{len(v) // 4}f', v))
        elif fn == 7:
            if wt == 0:
                int64s.append(v if v < (1 << 63) else v - (1 << 64))
            else:
                p = 0
                while p < len(v):
                    iv, p = _read_varint(v, p)
                    int64s.append(iv if iv < (1 << 63) else iv - (1 << 64))
        elif fn == 8:
            name = v.decode('utf-8')
        elif fn == 9:
            raw = v
    if raw:
        dt = {1: np.float32, 7: np.int64, 10: np.float16}[dtype]
        arr = np.frombuffer(raw, dtype=dt).reshape(dims).copy()
    elif floats:
        arr = np.array(floats, dtype=np.float32).reshape(dims)
    elif int64s:
        arr = np.array(int64s, dtype=np.int64).reshape(dims)
    else:
        arr = np.empty(dims, dtype=np.float32)
    return name, arr


def load_onnx(path):
    with open(path, 'rb') as fp:
        data = fp.read()
    graph_bytes = None
    for fn, wt, v in _iter_fields(data):
        if fn == 7:
            graph_bytes = v
            break
    if graph_bytes is None:
        raise ValueError(f'No GraphProto in {path}')
    nodes, inits = [], {}
    for fn, wt, v in _iter_fields(graph_bytes):
        if fn == 1:
            nodes.append(_parse_node(v))
        elif fn == 5:
            tn, arr = _parse_tensor(v)
            inits[tn] = arr
    return nodes, inits


# ---- Minimal pure-Python CoreML NeuralNetwork protobuf writer ----

def _varint(v):
    out = bytearray()
    if v < 0:
        v += (1 << 64)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _f_varint(num, val):
    return _varint((num << 3) | 0) + _varint(val)


def _f_bytes(num, data):
    return _varint((num << 3) | 2) + _varint(len(data)) + data


def _f_str(num, s):
    return _f_bytes(num, s.encode('utf-8'))


def _f_float(num, v):
    return _varint((num << 3) | 5) + struct.pack('<f', float(v))


def _f_packed_u64(num, vals):
    return _f_bytes(num, b''.join(_varint(v) for v in vals))


def _f_weights(arr):
    # WeightParams.floatValue = 1 (CoreML compiler quantizes/compiles to FP16 on ANE)
    return _f_bytes(1, np.ascontiguousarray(arr, dtype='<f4').tobytes())


def _array_feat(name, default_shape, enum_shapes=None, dtype=65552):
    # dtype: 65552 = FLOAT16, 65568 = FLOAT32
    ma = _f_packed_u64(1, default_shape) + _f_varint(2, dtype)
    if enum_shapes:
        es = b''.join(_f_bytes(1, _f_packed_u64(1, s)) for s in enum_shapes)
        ma += _f_bytes(21, es)
    return _f_str(1, name) + _f_bytes(3, _f_bytes(5, ma))


def _ml_conv(name, inp, out, W, b, k, s, pads, groups):
    cout, kch, kh, kw = W.shape
    pad_field = _f_bytes(50, b'') if pads == [0, 0, 0, 0] else _f_bytes(51, _f_varint(1, 0))
    cp = (
        _f_varint(1, cout)
        + _f_varint(2, kch)
        + _f_varint(10, groups)
        + _f_packed_u64(20, list(k))
        + _f_packed_u64(30, list(s))
        + pad_field
        + _f_bytes(90, _f_weights(W))
    )
    if b is not None:
        cp += _f_varint(70, 1) + _f_bytes(91, _f_weights(b))
    return _f_str(1, name) + _f_str(2, inp) + _f_str(3, out) + _f_bytes(100, cp)


def _ml_bn(name, inp, out, gamma, beta, mean, var, eps):
    bp = (
        _f_varint(1, len(gamma))
        + _f_float(10, eps)
        + _f_bytes(15, _f_weights(gamma))
        + _f_bytes(16, _f_weights(beta))
        + _f_bytes(17, _f_weights(mean))
        + _f_bytes(18, _f_weights(var))
    )
    return _f_str(1, name) + _f_str(2, inp) + _f_str(3, out) + _f_bytes(160, bp)


def _ml_relu(name, inp, out):
    return _f_str(1, name) + _f_str(2, inp) + _f_str(3, out) + _f_bytes(130, _f_bytes(10, b''))


def _ml_concat(name, ins, out):
    return _f_str(1, name) + b''.join(_f_str(2, x) for x in ins) + _f_str(3, out) + _f_bytes(320, b'')


def _ml_maxpool(name, inp, out, k, s):
    pp = _f_varint(1, 0) + _f_packed_u64(10, list(k)) + _f_packed_u64(20, list(s)) + _f_bytes(30, b'')
    return _f_str(1, name) + _f_str(2, inp) + _f_str(3, out) + _f_bytes(120, pp)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_model(lang, onnx_path, out_dir):
    nodes, inits = load_onnx(onnx_path)
    layers = []
    fused_gru = False
    for idx, (op, name, ins, outs, attrs) in enumerate(nodes):
        lname = f'L{idx}_{op}'
        if op == 'Conv':
            W = inits[ins[1]]
            b = inits[ins[2]] if len(ins) > 2 else None
            layers.append(_ml_conv(
                lname, ins[0], outs[0], W, b,
                attrs['kernel_shape'], attrs['strides'], attrs['pads'], attrs['group'],
            ))
        elif op == 'BatchNormalization':
            layers.append(_ml_bn(
                lname, ins[0], outs[0],
                inits[ins[1]], inits[ins[2]], inits[ins[3]], inits[ins[4]],
                attrs['epsilon'],
            ))
        elif op == 'Relu':
            layers.append(_ml_relu(lname, ins[0], outs[0]))
        elif op == 'Concat':
            layers.append(_ml_concat(lname, ins, outs[0]))
        elif op == 'MaxPool':
            layers.append(_ml_maxpool(lname, ins[0], outs[0], attrs['kernel_shape'], attrs['strides']))
        elif op == 'Reshape':
            # Fuse Bidirectional GRU i2h projection (256x2=512 -> 2x384=768) as 2x1 Conv2D on ANE!
            gru_W = inits['gru_W']  # (2, 384, 512)
            gru_B = inits['gru_B']  # (2, 768)
            assert gru_W.shape == (2, 384, 512), f'Unexpected gru_W shape: {gru_W.shape}'
            assert gru_B.shape == (2, 768), f'Unexpected gru_B shape: {gru_B.shape}'
            W_i2h = gru_W.reshape(768, 256, 2, 1).copy()
            b_i2h = np.concatenate([gru_B[0, :384], gru_B[1, :384]]).copy()
            layers.append(_ml_conv('gru_i2h_fused', ins[0], 'gru_i2h', W_i2h, b_i2h, [2, 1], [1, 1], [0, 0, 0, 0], 1))
            fused_gru = True
            break
        else:
            raise NotImplementedError(f'Unexpected op before GRU in {lang}: {op}')

    assert fused_gru, f'Did not reach GRU split point in {lang}'

    # 1. Build and compile .mlmodel -> .mlmodelc via Apple coremlcompiler
    in_feat = _array_feat(
        'data', [1, 32, 128],
        enum_shapes=[[1, 32, w] for w in WIDTH_BUCKETS],
        dtype=65552,  # FLOAT16 IOSurface input
    )
    out_feat = _array_feat(
        'gru_i2h', [768, 1, 32],
        enum_shapes=[[768, 1, w // 4] for w in WIDTH_BUCKETS],
        dtype=65552,  # FLOAT16 IOSurface output
    )
    nn = b''.join(_f_bytes(1, layer) for layer in layers)
    desc = _f_bytes(1, in_feat) + _f_bytes(10, out_feat)
    mlmodel_bytes = _f_varint(1, 7) + _f_bytes(2, desc) + _f_bytes(500, nn)

    os.makedirs(out_dir, exist_ok=True)
    mlmodelc_dst = os.path.join(out_dir, f'{lang}.mlmodelc')
    if os.path.exists(mlmodelc_dst):
        shutil.rmtree(mlmodelc_dst)

    with tempfile.TemporaryDirectory(prefix=f'alas_ane_{lang}_') as tmp:
        mlmodel_path = os.path.join(tmp, f'{lang}.mlmodel')
        with open(mlmodel_path, 'wb') as fp:
            fp.write(mlmodel_bytes)
        res = subprocess.run(
            ['xcrun', 'coremlcompiler', 'compile', mlmodel_path, out_dir],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f'coremlcompiler failed for {lang}: {res.stderr.strip()}')

    # 2. Export compact binary weights for native Accelerate AMX BiGRU + pred_fc
    gru_R = np.ascontiguousarray(inits['gru_R'], dtype='<f4')        # (2, 384, 128)
    gru_b_r = np.ascontiguousarray(inits['gru_B'][:, 384:], dtype='<f4')  # (2, 384)
    fc_W = np.ascontiguousarray(inits['pred_fc_weight'], dtype='<f4')     # (C, 256)
    fc_b = np.ascontiguousarray(inits['pred_fc_bias'], dtype='<f4')       # (C,)
    num_classes = int(fc_W.shape[0])
    hidden_size = 128
    assert gru_R.shape == (2, 3 * hidden_size, hidden_size)
    assert gru_b_r.shape == (2, 3 * hidden_size)
    assert fc_W.shape == (num_classes, 2 * hidden_size)
    assert fc_b.shape == (num_classes,)

    gru_bin_path = os.path.join(out_dir, f'{lang}.gru.bin')
    with open(gru_bin_path, 'wb') as fp:
        # Header: magic (8B), version (u32), hidden_size (u32), num_classes (u32), num_buckets (u32), buckets (u32 * N)
        fp.write(GRU_BIN_MAGIC)
        fp.write(struct.pack('<4I', 1, hidden_size, num_classes, len(WIDTH_BUCKETS)))
        fp.write(struct.pack(f'<{len(WIDTH_BUCKETS)}I', *WIDTH_BUCKETS))
        fp.write(gru_R.tobytes())
        fp.write(gru_b_r.tobytes())
        fp.write(fc_W.tobytes())
        fp.write(fc_b.tobytes())

    return {
        'num_classes': num_classes,
        'hidden_size': hidden_size,
        'width_buckets': WIDTH_BUCKETS,
        'gru_bin_sha256': _sha256_file(gru_bin_path),
    }


def main():
    onnx_manifest_path = os.path.join(ONNX_DIR, 'manifest.json')
    with open(onnx_manifest_path, encoding='utf-8') as fp:
        onnx_manifest = json.load(fp)

    models_out = {}
    targets = sys.argv[1:] or sorted(onnx_manifest['models'].keys())
    for lang in targets:
        entry = onnx_manifest['models'][lang]
        onnx_path = os.path.join(ONNX_DIR, f'{lang}.onnx')
        onnx_sha = _sha256_file(onnx_path)
        assert onnx_sha == entry['onnx_sha256'], f'{lang}.onnx SHA-256 mismatch!'
        meta = build_model(lang, onnx_path, ANE_DIR)
        models_out[lang] = {
            'epoch': entry['epoch'],
            'source_params_sha256': entry['source_params_sha256'],
            'onnx_sha256': onnx_sha,
            **meta,
        }
        print(f'[build_ane_models] compiled {lang}: C={meta["num_classes"]}, '
              f'buckets={len(WIDTH_BUCKETS)} -> {ANE_DIR}/{lang}.mlmodelc')

    manifest = {
        'format_version': 1,
        'width_buckets': WIDTH_BUCKETS,
        'models': models_out,
    }
    manifest_path = os.path.join(ANE_DIR, 'manifest.json')
    with open(manifest_path, 'w', encoding='utf-8') as fp:
        json.dump(manifest, fp, indent=2, sort_keys=True)
        fp.write('\n')
    print(f'[build_ane_models] wrote {manifest_path}')


if __name__ == '__main__':
    main()
