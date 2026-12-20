import Foundation
import CoreML
import CoreVideo
import Accelerate
import Darwin

// MARK: - Helper: IOSurface-backed FP16 MLMultiArray with explicit stride tracking

final class IOSurfaceFP16Buffer {
    let pixelBuffer: CVPixelBuffer
    let multiArray: MLMultiArray
    let channels: Int
    let height: Int
    let width: Int
    let rowStrideElements: Int // UInt16 / Float16 elements per row (CVPixelBuffer bytesPerRow / 2)

    init(channels: Int, height: Int, width: Int) throws {
        self.channels = channels
        self.height = height
        self.width = width
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
        ]
        var pb: CVPixelBuffer?
        let st = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            channels * height,
            kCVPixelFormatType_OneComponent16Half,
            attrs as CFDictionary,
            &pb
        )
        guard st == kCVReturnSuccess, let pixelBuffer = pb else {
            throw NSError(domain: "AlasAneVision", code: Int(st),
                          userInfo: [NSLocalizedDescriptionKey: "CVPixelBufferCreate failed: \(st)"])
        }
        self.pixelBuffer = pixelBuffer
        self.rowStrideElements = CVPixelBufferGetBytesPerRow(pixelBuffer) / MemoryLayout<UInt16>.size
        self.multiArray = MLMultiArray(
            pixelBuffer: pixelBuffer,
            shape: [NSNumber(value: channels), NSNumber(value: height), NSNumber(value: width)]
        )
    }
}

final class BucketIO {
    let bucketWidth: Int
    let seqLen: Int
    let inBuf: IOSurfaceFP16Buffer
    let outBuf: IOSurfaceFP16Buffer
    let inputProvider: MLDictionaryFeatureProvider
    let predOptions: MLPredictionOptions

    init(bucketWidth: Int) throws {
        self.bucketWidth = bucketWidth
        self.seqLen = bucketWidth / 4
        self.inBuf = try IOSurfaceFP16Buffer(channels: 1, height: 32, width: bucketWidth)
        self.outBuf = try IOSurfaceFP16Buffer(channels: 768, height: 1, width: self.seqLen)
        self.inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "data": MLFeatureValue(multiArray: self.inBuf.multiArray)
        ])
        let opts = MLPredictionOptions()
        opts.outputBackings = ["gru_i2h": self.outBuf.multiArray]
        self.predOptions = opts
    }
}

// MARK: - Core ANE OCR Engine

final class AneOcrHandle {
    let model: MLModel
    let hiddenSize: Int
    let numClasses: Int
    let buckets: [Int]
    let maxBucket: Int

    // Compact Accelerate AMX weights (float32, contiguous row-major)
    let gruRFwd: [Float]  // [3*H, H] = [384, 128]
    let gruRBwd: [Float]  // [3*H, H] = [384, 128]
    let gruBrFwd: [Float] // [3*H] = [384]
    let gruBrBwd: [Float] // [3*H] = [384]
    let fcW: [Float]      // [C, 2*H] = [C, 256]
    let fcB: [Float]      // [C]

    // Per-bucket reusable IOSurface I/O + reusable scratch buffers (guarded by lock)
    private let lock = NSLock()
    private var bucketCache: [Int: BucketIO] = [:]
    private var i2hFwd: [Float] = []
    private var i2hBwd: [Float] = []
    private var hSeq: [Float] = []
    private var logits: [Float] = []
    private var gruTemp: [Float] = Array(repeating: 0, count: 384)
    private var hPrev: [Float] = Array(repeating: 0, count: 128)
    private var hCur: [Float] = Array(repeating: 0, count: 128)
    private var expTmp: [Float] = Array(repeating: 0, count: 256)
    private var nPre: [Float] = Array(repeating: 0, count: 128)
    private var nAct: [Float] = Array(repeating: 0, count: 128)

    init(mlmodelcPath: String, gruBinPath: String, computeUnitsRaw: Int32) throws {
        // 1. Load compiled CoreML model onto Apple Neural Engine
        let cfg = MLModelConfiguration()
        switch computeUnitsRaw {
        case 1: cfg.computeUnits = .all
        case 2: cfg.computeUnits = .cpuOnly
        case 3: cfg.computeUnits = .cpuAndGPU
        default: cfg.computeUnits = .cpuAndNeuralEngine
        }
        let url = URL(fileURLWithPath: mlmodelcPath)
        self.model = try MLModel(contentsOf: url, configuration: cfg)

        // 2. Load compact binary GRU + FC weights
        let data = try Data(contentsOf: URL(fileURLWithPath: gruBinPath))
        guard data.count >= 24 else {
            throw NSError(domain: "AlasAneVision", code: -1,
                          userInfo: [NSLocalizedDescriptionKey: "gru.bin too short"])
        }
        let magic = String(data: data.subdata(in: 0..<8), encoding: .ascii)
        guard magic == "ALASANE1" else {
            throw NSError(domain: "AlasAneVision", code: -2,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid gru.bin magic: \(magic ?? "")"])
        }

        var off = 8
        func readU32() -> UInt32 {
            let v = data.subdata(in: off..<(off + 4)).withUnsafeBytes { $0.load(as: UInt32.self) }
            off += 4
            return UInt32(littleEndian: v)
        }
        let version = readU32()
        guard version == 1 else {
            throw NSError(domain: "AlasAneVision", code: -3,
                          userInfo: [NSLocalizedDescriptionKey: "Unsupported gru.bin version \(version)"])
        }
        let h = Int(readU32())
        let c = Int(readU32())
        let nBuckets = Int(readU32())
        var bkts: [Int] = []
        bkts.reserveCapacity(nBuckets)
        for _ in 0..<nBuckets {
            bkts.append(Int(readU32()))
        }
        bkts.sort()
        self.hiddenSize = h
        self.numClasses = c
        self.buckets = bkts
        self.maxBucket = bkts.last ?? 640

        func readFloats(_ count: Int) -> [Float] {
            let byteCount = count * MemoryLayout<Float>.size
            var arr = [Float](repeating: 0, count: count)
            arr.withUnsafeMutableBytes { dst in
                data.copyBytes(to: dst.bindMemory(to: UInt8.self), from: off..<(off + byteCount))
            }
            off += byteCount
            return arr
        }

        let rPerDir = 3 * h * h
        let bPerDir = 3 * h
        self.gruRFwd = readFloats(rPerDir)
        self.gruRBwd = readFloats(rPerDir)
        self.gruBrFwd = readFloats(bPerDir)
        self.gruBrBwd = readFloats(bPerDir)
        self.fcW = readFloats(c * 2 * h)
        self.fcB = readFloats(c)
    }

    private func pickBucket(for width: Int) -> Int? {
        for b in buckets {
            if b >= width { return b }
        }
        return nil
    }

    private func getBucketIO(_ bucketW: Int) throws -> BucketIO {
        if let existing = bucketCache[bucketW] {
            return existing
        }
        let bio = try BucketIO(bucketWidth: bucketW)
        bucketCache[bucketW] = bio
        return bio
    }

    private func ensureScratch(steps T: Int) {
        let gSize = T * 384
        if i2hFwd.count < gSize {
            i2hFwd = [Float](repeating: 0, count: gSize)
            i2hBwd = [Float](repeating: 0, count: gSize)
        }
        let hSize = T * 256
        if hSeq.count < hSize {
            hSeq = [Float](repeating: 0, count: hSize)
        }
    }

    /// Run single line inference:
    ///   - imgPtr: float32 [32, width] contiguous in [0, 1]
    ///   - width: input width in pixels (must be >= 4 and <= maxBucket)
    ///   - validSteps: number of time steps T = width / 4
    ///   - outProbs: float32 [T, C] softmax probabilities
    func inferProbs(imgPtr: UnsafePointer<Float>, width: Int, validSteps T: Int, outProbs: UnsafeMutablePointer<Float>) throws {
        lock.lock()
        defer { lock.unlock() }
        try inferProbsUnlocked(imgPtr: imgPtr, width: width, validSteps: T, outProbs: outProbs)
    }

    private func inferProbsUnlocked(imgPtr: UnsafePointer<Float>, width: Int, validSteps T: Int, outProbs: UnsafeMutablePointer<Float>) throws {
        guard width >= 4, T >= 1, let bucketW = pickBucket(for: width) else {
            throw NSError(domain: "AlasAneVision", code: -10,
                          userInfo: [NSLocalizedDescriptionKey: "Width \(width) outside ANE buckets (max \(maxBucket))"])
        }

        let bio = try getBucketIO(bucketW)
        ensureScratch(steps: T)

        // 1. Copy float32 [32, width] -> IOSurface FP16 [1, 32, bucketW] with zero right-padding
        CVPixelBufferLockBaseAddress(bio.inBuf.pixelBuffer, [])
        if let base = CVPixelBufferGetBaseAddress(bio.inBuf.pixelBuffer) {
            let dstBase = base.assumingMemoryBound(to: Float16.self)
            let stride = bio.inBuf.rowStrideElements
            for y in 0..<32 {
                let srcRow = imgPtr + y * width
                let dstRow = dstBase + y * stride
                for x in 0..<width {
                    dstRow[x] = Float16(srcRow[x])
                }
                if width < bucketW {
                    memset(dstRow + width, 0, (bucketW - width) * MemoryLayout<Float16>.size)
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(bio.inBuf.pixelBuffer, [])

        // 2. Run DenseNet-lite + fused GRU i2h on Apple Neural Engine (zero-copy IOSurface I/O!)
        _ = try model.prediction(from: bio.inputProvider, options: bio.predOptions)

        // 3. Read output [768, 1, T_bucket] FP16 -> transpose to i2hFwd[T, 384] & i2hBwd[T, 384] float32
        CVPixelBufferLockBaseAddress(bio.outBuf.pixelBuffer, .readOnly)
        if let base = CVPixelBufferGetBaseAddress(bio.outBuf.pixelBuffer) {
            let srcBase = base.assumingMemoryBound(to: Float16.self)
            let stride = bio.outBuf.rowStrideElements
            i2hFwd.withUnsafeMutableBufferPointer { fBuf in
                i2hBwd.withUnsafeMutableBufferPointer { bBuf in
                    let fPtr = fBuf.baseAddress!
                    let bPtr = bBuf.baseAddress!
                    for c in 0..<384 {
                        let rowF = srcBase + c * stride
                        let rowB = srcBase + (c + 384) * stride
                        for t in 0..<T {
                            fPtr[t * 384 + c] = Float(rowF[t])
                            bPtr[t * 384 + c] = Float(rowB[t])
                        }
                    }
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(bio.outBuf.pixelBuffer, .readOnly)

        // 4. Bidirectional GRU (H=128, linear_before_reset=1) via Accelerate BLAS + vForce
        runGruDirection(T: T, reverse: false, i2h: i2hFwd, R: gruRFwd, br: gruBrFwd, outColOffset: 0)
        runGruDirection(T: T, reverse: true,  i2h: i2hBwd, R: gruRBwd, br: gruBrBwd, outColOffset: 128)

        // 5. pred_fc: logits[T, C] = hSeq[T, 256] @ fcW[C, 256]^T + fcB[C] via Accelerate AMX sgemm
        let C = numClasses
        let M = Int32(T)
        let N = Int32(C)
        let K: Int32 = 256
        hSeq.withUnsafeBufferPointer { hPtr in
            fcW.withUnsafeBufferPointer { wPtr in
                fcB.withUnsafeBufferPointer { bPtr in
                    // Copy bias into every row of outProbs first, then sgemm with beta = 1.0
                    for t in 0..<T {
                        memcpy(outProbs + t * C, bPtr.baseAddress!, C * MemoryLayout<Float>.size)
                    }
                    cblas_sgemm(
                        CblasRowMajor,
                        CblasNoTrans,
                        CblasTrans,
                        M, N, K,
                        1.0,
                        hPtr.baseAddress!, K,
                        wPtr.baseAddress!, K,
                        1.0,
                        outProbs, N
                    )
                }
            }
        }

        // 6. Numerically stable row-wise Softmax via Accelerate vDSP + vForce vvexpf
        var cCount = Int32(C)
        for t in 0..<T {
            let row = outProbs + t * C
            var maxVal: Float = 0
            vDSP_maxv(row, 1, &maxVal, vDSP_Length(C))
            var negMax = -maxVal
            vDSP_vsadd(row, 1, &negMax, row, 1, vDSP_Length(C))
            vvexpf(row, row, &cCount)
            var sumVal: Float = 0
            vDSP_sve(row, 1, &sumVal, vDSP_Length(C))
            var invSum = 1.0 / sumVal
            vDSP_vsmul(row, 1, &invSum, row, 1, vDSP_Length(C))
        }
    }

    /// Fast path: infer + optional candidate mask + argmax + confidence (>0.5) + CTC collapse in C!
    /// Returns number of decoded label IDs written to outIds (up to maxOut).
    func inferLineCTC(imgPtr: UnsafePointer<Float>, width: Int, validSteps T: Int,
                      candMask: UnsafePointer<UInt8>?, outIds: UnsafeMutablePointer<Int32>, maxOut: Int) throws -> Int32 {
        lock.lock()
        defer { lock.unlock() }
        let C = numClasses
        let lSize = T * C
        if logits.count < lSize {
            logits = [Float](repeating: 0, count: lSize)
        }
        return try logits.withUnsafeMutableBufferPointer { pBuf in
            try inferProbsUnlocked(imgPtr: imgPtr, width: width, validSteps: T, outProbs: pBuf.baseAddress!)
            var prev: Int32 = 0
            var outCount: Int32 = 0
            for t in 0..<T {
                let row = pBuf.baseAddress! + t * C
                var bestIdx: Int32 = 0
                var bestVal: Float = -1.0
                if let mask = candMask {
                    for c in 0..<C {
                        if mask[c] != 0 {
                            let v = row[c]
                            if v > bestVal {
                                bestVal = v
                                bestIdx = Int32(c)
                            }
                        }
                    }
                } else {
                    var maxVal: Float = 0
                    var maxIdx: vDSP_Length = 0
                    vDSP_maxvi(row, 1, &maxVal, &maxIdx, vDSP_Length(C))
                    bestVal = maxVal
                    bestIdx = Int32(maxIdx)
                }
                let cls: Int32 = bestVal > 0.5 ? bestIdx : 0
                if cls != 0 && cls != prev {
                    if Int(outCount) < maxOut {
                        outIds[Int(outCount)] = cls
                        outCount += 1
                    }
                }
                prev = cls
            }
            return outCount
        }
    }

    private func runGruDirection(T: Int, reverse: Bool, i2h: [Float], R: [Float], br: [Float], outColOffset: Int) {
        let H = 128
        for k in 0..<H { hPrev[k] = 0.0 }
        var n256: Int32 = 256
        var n128: Int32 = 128

        i2h.withUnsafeBufferPointer { i2hPtr in
            R.withUnsafeBufferPointer { rPtr in
                br.withUnsafeBufferPointer { brPtr in
                    hSeq.withUnsafeMutableBufferPointer { hOutPtr in
                        gruTemp.withUnsafeMutableBufferPointer { gPtr in
                            hPrev.withUnsafeMutableBufferPointer { hpPtr in
                                hCur.withUnsafeMutableBufferPointer { hcPtr in
                                    expTmp.withUnsafeMutableBufferPointer { ePtr in
                                        nPre.withUnsafeMutableBufferPointer { npPtr in
                                            nAct.withUnsafeMutableBufferPointer { naPtr in
                                                let gBase = gPtr.baseAddress!
                                                let hpBase = hpPtr.baseAddress!
                                                let hcBase = hcPtr.baseAddress!
                                                let eBase = ePtr.baseAddress!
                                                let npBase = npPtr.baseAddress!
                                                let naBase = naPtr.baseAddress!
                                                let rBase = rPtr.baseAddress!
                                                let brBase = brPtr.baseAddress!
                                                let iBase = i2hPtr.baseAddress!
                                                let outBase = hOutPtr.baseAddress!

                                                for step in 0..<T {
                                                    let t = reverse ? (T - 1 - step) : step
                                                    let xRow = iBase + t * 384

                                                    // g = br + R @ h_prev  (384 x 128)
                                                    memcpy(gBase, brBase, 384 * MemoryLayout<Float>.size)
                                                    if step > 0 {
                                                        cblas_sgemv(
                                                            CblasRowMajor,
                                                            CblasNoTrans,
                                                            384, 128,
                                                            1.0,
                                                            rBase, 128,
                                                            hpBase, 1,
                                                            1.0,
                                                            gBase, 1
                                                        )
                                                    }

                                                    // z (0..<128) and r (128..<256): sigmoid(x + g) = 1 / (1 + exp(-(x + g)))
                                                    for k in 0..<256 {
                                                        eBase[k] = -(xRow[k] + gBase[k])
                                                    }
                                                    vvexpf(eBase, eBase, &n256)
                                                    for k in 0..<256 {
                                                        eBase[k] = 1.0 / (1.0 + eBase[k])
                                                    }

                                                    // n = tanh(x_n + r * g_n)  (linear_before_reset = 1)
                                                    for k in 0..<128 {
                                                        let rGate = eBase[128 + k]
                                                        npBase[k] = xRow[256 + k] + rGate * gBase[256 + k]
                                                    }
                                                    vvtanhf(naBase, npBase, &n128)

                                                    // h = (1 - z) * n + z * h_prev
                                                    let dstRow = outBase + t * 256 + outColOffset
                                                    for k in 0..<128 {
                                                        let zGate = eBase[k]
                                                        let hv = (1.0 - zGate) * naBase[k] + zGate * hpBase[k]
                                                        hcBase[k] = hv
                                                        dstRow[k] = hv
                                                    }
                                                    memcpy(hpBase, hcBase, 128 * MemoryLayout<Float>.size)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// MARK: - C ABI Exports

@_cdecl("alas_ane_create")
public func alas_ane_create(
    _ mlmodelcPath: UnsafePointer<CChar>,
    _ gruBinPath: UnsafePointer<CChar>,
    _ computeUnits: Int32
) -> UnsafeMutableRawPointer? {
    do {
        let handle = try AneOcrHandle(
            mlmodelcPath: String(cString: mlmodelcPath),
            gruBinPath: String(cString: gruBinPath),
            computeUnitsRaw: computeUnits
        )
        return Unmanaged.passRetained(handle).toOpaque()
    } catch {
        fputs("[alas_ane_vision] create failed: \(error)\n", stderr)
        return nil
    }
}

@_cdecl("alas_ane_destroy")
public func alas_ane_destroy(_ raw: UnsafeMutableRawPointer?) {
    guard let raw = raw else { return }
    Unmanaged<AneOcrHandle>.fromOpaque(raw).release()
}

@_cdecl("alas_ane_num_classes")
public func alas_ane_num_classes(_ raw: UnsafeMutableRawPointer?) -> Int32 {
    guard let raw = raw else { return 0 }
    return Int32(Unmanaged<AneOcrHandle>.fromOpaque(raw).takeUnretainedValue().numClasses)
}

@_cdecl("alas_ane_max_width")
public func alas_ane_max_width(_ raw: UnsafeMutableRawPointer?) -> Int32 {
    guard let raw = raw else { return 0 }
    return Int32(Unmanaged<AneOcrHandle>.fromOpaque(raw).takeUnretainedValue().maxBucket)
}

@_cdecl("alas_ane_infer_probs")
public func alas_ane_infer_probs(
    _ raw: UnsafeMutableRawPointer?,
    _ imgPtr: UnsafePointer<Float>,
    _ width: Int32,
    _ validSteps: Int32,
    _ outProbs: UnsafeMutablePointer<Float>
) -> Int32 {
    guard let raw = raw else { return -1 }
    let handle = Unmanaged<AneOcrHandle>.fromOpaque(raw).takeUnretainedValue()
    do {
        try handle.inferProbs(imgPtr: imgPtr, width: Int(width), validSteps: Int(validSteps), outProbs: outProbs)
        return 0
    } catch {
        fputs("[alas_ane_vision] infer_probs failed: \(error)\n", stderr)
        return -2
    }
}

@_cdecl("alas_ane_infer_ctc")
public func alas_ane_infer_ctc(
    _ raw: UnsafeMutableRawPointer?,
    _ imgPtr: UnsafePointer<Float>,
    _ width: Int32,
    _ validSteps: Int32,
    _ candMask: UnsafePointer<UInt8>?,
    _ outIds: UnsafeMutablePointer<Int32>,
    _ maxOut: Int32
) -> Int32 {
    guard let raw = raw else { return -1 }
    let handle = Unmanaged<AneOcrHandle>.fromOpaque(raw).takeUnretainedValue()
    do {
        return try handle.inferLineCTC(
            imgPtr: imgPtr,
            width: Int(width),
            validSteps: Int(validSteps),
            candMask: candMask,
            outIds: outIds,
            maxOut: Int(maxOut)
        )
    } catch {
        fputs("[alas_ane_vision] infer_ctc failed: \(error)\n", stderr)
        return -2
    }
}

@_cdecl("alas_ane_neural_footprint_bytes")
public func alas_ane_neural_footprint_bytes() -> UInt64 {
    var ri = rusage_info_v6()
    let ret = withUnsafeMutablePointer(to: &ri) { ptr -> Int32 in
        ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rebound in
            proc_pid_rusage(getpid(), RUSAGE_INFO_V6, rebound)
        }
    }
    return ret == 0 ? ri.ri_neural_footprint : 0
}

@_cdecl("alas_ane_verify_plan")
public func alas_ane_verify_plan(
    _ mlmodelcPath: UnsafePointer<CChar>,
    _ outTotal: UnsafeMutablePointer<Int32>?,
    _ outAne: UnsafeMutablePointer<Int32>?,
    _ outGpu: UnsafeMutablePointer<Int32>?,
    _ outCpu: UnsafeMutablePointer<Int32>?
) -> Int32 {
    let url = URL(fileURLWithPath: String(cString: mlmodelcPath))
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let sem = DispatchSemaphore(value: 0)
    var rc: Int32 = -1
    var tot: Int32 = 0, ane: Int32 = 0, gpu: Int32 = 0, cpu: Int32 = 0
    Task {
        do {
            let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
            if case .neuralNetwork(let nn) = plan.modelStructure {
                tot = Int32(nn.layers.count)
                for layer in nn.layers {
                    if let usage = plan.deviceUsage(for: layer) {
                        switch usage.preferred {
                        case .neuralEngine: ane += 1
                        case .gpu: gpu += 1
                        case .cpu: cpu += 1
                        @unknown default: break
                        }
                    }
                }
                rc = 0
            }
        } catch {
            rc = -2
        }
        sem.signal()
    }
    sem.wait()
    outTotal?.pointee = tot
    outAne?.pointee = ane
    outGpu?.pointee = gpu
    outCpu?.pointee = cpu
    return rc
}
