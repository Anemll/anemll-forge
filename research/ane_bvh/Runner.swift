import CoreAI
import Foundation

struct RunnerFailure: Error, CustomStringConvertible {
    let operation: String
    let underlying: String

    init(_ operation: String, _ error: Error) {
        self.operation = operation
        self.underlying = String(reflecting: error)
    }

    init(_ operation: String, details: String) {
        self.operation = operation
        self.underlying = details
    }

    var description: String { "\(operation): \(underlying)" }
}

func clockMs() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000 }
func median(_ values: [Double]) -> Double {
    let s = values.sorted(); guard !s.isEmpty else { return 0 }
    return s.count.isMultiple(of: 2) ? (s[s.count / 2 - 1] + s[s.count / 2]) * 0.5 : s[s.count / 2]
}
func benchmarkReference(_ body: () -> ([Float], [Bool]), rounds: Int = 7) -> (value: ([Float], [Bool]), medianMs: Double) {
    _ = body() // warm caches and code before collecting samples
    var value = ([Float](), [Bool]())
    var samples = [Double](); samples.reserveCapacity(rounds)
    for _ in 0..<rounds {
        let start = clockMs()
        value = body()
        samples.append(clockMs() - start)
    }
    return (value, median(samples))
}
func ndDesc(_ value: InferenceValue.Descriptor?, _ name: String) -> NDArrayDescriptor {
    guard let value else { fatalError("Missing tensor descriptor: \(name)") }
    switch value { case .ndArray(let d): return d; case .image: fatalError("\(name) is an image"); @unknown default: fatalError("unknown value kind: \(name)") }
}
func makeF16(_ desc: NDArrayDescriptor, _ values: [Float16], _ name: String) -> NDArray {
    precondition(desc.scalarType == .float16, "\(name) must use float16, got \(desc.scalarType)")
    precondition(desc.shape.reduce(1, *) == values.count, "\(name) shape \(desc.shape) != \(values.count) values")
    var a = NDArray(descriptor: desc)
    a.mutableRawView().withUnsafeMutableBytes { ptr, shape, strides in
        let dims = (0..<shape.count).map { shape[$0] }
        let steps = (0..<strides.count).map { strides[$0] }
        let dst = ptr.bindMemory(to: Float16.self, capacity: desc.minimumByteCount / 2)
        var index = [Int](repeating: 0, count: dims.count)
        for value in values.indices {
            var offset = 0
            for axis in dims.indices { offset += index[axis] * steps[axis] }
            dst[offset] = values[value]
            var axis = dims.count - 1
            while axis >= 0 { index[axis] += 1; if index[axis] < dims[axis] { break }; index[axis] = 0; axis -= 1 }
        }
    }
    return a
}
func unpackF16(_ array: NDArray, descriptor: NDArrayDescriptor) -> [Float] {
    array.rawView().withUnsafeBytes { ptr, shape, strides in
        let dims = (0..<shape.count).map { shape[$0] }
        let steps = (0..<strides.count).map { strides[$0] }
        let count = dims.reduce(1, *)
        let src = ptr.bindMemory(to: Float16.self, capacity: descriptor.minimumByteCount / 2)
        var out = [Float](repeating: 0, count: count), index = [Int](repeating: 0, count: dims.count)
        for item in 0..<count {
            var offset = 0
            for axis in dims.indices { offset += index[axis] * steps[axis] }
            out[item] = Float(src[offset])
            var axis = dims.count - 1
            while axis >= 0 { index[axis] += 1; if index[axis] < dims[axis] { break }; index[axis] = 0; axis -= 1 }
        }
        return out
    }
}

func makeInputs(_ scene: BVHScene, _ desc: InferenceFunctionDescriptor) -> [String: NDArray] {
    let values: [String: [Float16]] = ["ray_o": scene.origins, "ray_d": scene.directions,
                                      "node_bounds": scene.bounds, "triangles": scene.triangles]
    var inputs: [String: NDArray] = [:]
    for name in desc.inputNames {
        guard let data = values[name], let spec = desc.inputDescriptor(of: name) else { fatalError("unexpected input: \(name)") }
        inputs[name] = makeF16(ndDesc(spec, name), data, name)
    }
    return inputs
}

func rayShard(_ scene: BVHScene, start: Int, count: Int) -> BVHScene {
    let lo = start * 3, hi = (start + count) * 3
    return BVHScene(depth: scene.depth, side: scene.side, bounds: scene.bounds, triangles: scene.triangles,
                    origins: Array(scene.origins[lo..<hi]), directions: Array(scene.directions[lo..<hi]))
}

final class OutputBuffers {
    var nearestT: NDArray
    var hit: NDArray
    let nearestDescriptor: NDArrayDescriptor
    let hitDescriptor: NDArrayDescriptor?
    let hostReduction: Bool
    init(_ desc: InferenceFunctionDescriptor) {
        guard let t = desc.outputDescriptor(of: "nearest_t") else { fatalError("missing nearest_t output descriptor") }
        nearestDescriptor = ndDesc(t, "nearest_t")
        nearestT = NDArray(descriptor: nearestDescriptor)
        if let h = desc.outputDescriptor(of: "hit") {
            let hd = ndDesc(h, "hit")
            hitDescriptor = hd
            hit = NDArray(descriptor: hd)
            hostReduction = false
        } else {
            hitDescriptor = nil
            hit = NDArray(descriptor: nearestDescriptor)
            hostReduction = true
            precondition(nearestDescriptor.shape.count == 2 && nearestDescriptor.shape[1] > 1,
                         "host-reduction nearest_t must have [rays, leaves] shape")
        }
    }
}

func runInto(_ fn: InferenceFunction, _ inputs: [String: NDArray], _ outputs: OutputBuffers) async throws {
    var views = InferenceFunction.MutableViews()
    views.insert(_overrideLifetime(outputs.nearestT.mutableRawView(), borrowing: outputs), for: "nearest_t")
    if !outputs.hostReduction {
        views.insert(_overrideLifetime(outputs.hit.mutableRawView(), borrowing: outputs), for: "hit")
    }
    do {
        _ = try await fn.run(inputs: inputs, outputViews: views)
    } catch {
        throw RunnerFailure("CoreAI inference", error)
    }
}

struct WorkerCall {
    let function: InferenceFunction
    let inputs: [String: NDArray]
    let outputs: OutputBuffers
}

func runConcurrently(_ workers: [WorkerCall]) async throws {
    try await withThrowingTaskGroup(of: Void.self) { group in
        for worker in workers {
            group.addTask { try await runInto(worker.function, worker.inputs, worker.outputs) }
        }
        try await group.waitForAll()
    }
}

func decode(_ outputs: OutputBuffers) -> (t: [Float], hit: [Bool]) {
    let candidates = unpackF16(outputs.nearestT, descriptor: outputs.nearestDescriptor)
    if outputs.hostReduction {
        let rows = outputs.nearestDescriptor.shape[0]
        let leaves = outputs.nearestDescriptor.shape[1]
        precondition(candidates.count == rows * leaves, "host-reduction output shape does not match its data")
        var nearest = [Float](repeating: 1.0e4, count: rows)
        for ray in 0..<rows {
            let start = ray * leaves
            for leaf in 0..<leaves { nearest[ray] = min(nearest[ray], candidates[start + leaf]) }
        }
        return (nearest, nearest.map { $0 < 1.0e4 })
    }
    guard let hitDescriptor = outputs.hitDescriptor else { fatalError("missing hit output descriptor") }
    return (candidates, unpackF16(outputs.hit, descriptor: hitDescriptor).map { $0 > 0.5 })
}

func parity(_ got: (t: [Float], hit: [Bool]), expected: ([Float], [Bool])) -> (ok: Bool, maxError: Float, hitMismatches: Int, distanceMismatches: Int) {
    let (expectedT, expectedHit) = expected
    guard got.t.count == expectedT.count, got.hit.count == expectedHit.count else { return (false, .infinity, -1, -1) }
    let hitMismatches = zip(got.hit, expectedHit).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
    let mismatchSamples = got.hit.indices.filter {
        got.hit[$0] != expectedHit[$0] ||
        (expectedHit[$0] && (!got.t[$0].isFinite || abs(got.t[$0] - expectedT[$0]) >= 0.02))
    }.prefix(8)
        .map { String(format: "%d:got=%@/expected=%@,t=%.6g/%.6g", $0, got.hit[$0] ? "hit" : "miss", expectedHit[$0] ? "hit" : "miss", got.t[$0], expectedT[$0]) }
    if !mismatchSamples.isEmpty { fputs("Parity samples: \(mismatchSamples.joined(separator: "; "))\n", stderr) }
    var maxError: Float = 0
    var distanceMismatches = 0
    for i in expectedT.indices where expectedHit[i] {
        let error = abs(got.t[i] - expectedT[i])
        if !error.isFinite || error >= 0.02 { distanceMismatches += 1 }
        if error.isFinite { maxError = max(maxError, error) }
    }
    return (hitMismatches == 0 && distanceMismatches == 0, maxError, hitMismatches, distanceMismatches)
}

@main struct BVHRunner {
    static func main() async {
        do {
            try await run()
        } catch {
            fputs("CoreAI BVH run failed: \(String(reflecting: error))\n", stderr)
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            fputs("usage: ane_bvh <model.aimodel> <depth> [ane|gpu] [warmup=10] [repeats=100] [single|dual|multi:N] [verify=1|0]\n", stderr)
            exit(2)
        }
        guard args.count <= 8 else { fputs("too many arguments\n", stderr); exit(2) }
        let path = URL(fileURLWithPath: args[1])
        guard let depth = Int(args[2]), (1...9).contains(depth), !depth.isMultiple(of: 2) else {
            fputs("depth must be one of 1, 3, 5, 7, 9\n", stderr); exit(2)
        }
        let unit = args.count > 3 ? args[3] : "ane"
        guard args.count <= 4 || (Int(args[4]) != nil && Int(args[4])! >= 0) else {
            fputs("warmup must be a non-negative integer\n", stderr); exit(2)
        }
        guard args.count <= 5 || (Int(args[5]) != nil && Int(args[5])! > 0) else {
            fputs("repeats must be a positive integer\n", stderr); exit(2)
        }
        let warmup = args.count > 4 ? Int(args[4])! : 10
        let repeats = args.count > 5 ? Int(args[5])! : 100
        let mode = args.count > 6 ? args[6] : "single"
        let verify = args.count <= 7 || args[7] != "0"
        guard args.count <= 7 || args[7] == "0" || args[7] == "1" else {
            fputs("verify must be 0 or 1\n", stderr); exit(2)
        }
        let workerCount: Int
        switch mode {
        case "single": workerCount = 1
        case "dual": workerCount = 2
        default:
            guard mode.hasPrefix("multi:"), let n = Int(mode.dropFirst("multi:".count)), n > 0, n <= 16 else {
                fputs("mode must be single, dual, or multi:N with N in 1...16\n", stderr); exit(2)
            }
            workerCount = n
        }
        let compute: ComputeUnitKind
        switch unit { case "ane": compute = .neuralEngine; case "gpu": compute = .gpu; default: fputs("unit must be ane or gpu; CPU baseline is the native Swift reference\n", stderr); exit(2) }
        guard workerCount == 1 || unit == "ane" else {
            fputs("concurrent worker modes require unit=ane\n", stderr); exit(2)
        }
        let specializationOptions = SpecializationOptions(preferredComputeUnitKind: compute)
        if ProcessInfo.processInfo.environment["ANE_BVH_PURGE_MODEL_CACHE"] == "1" {
            do {
                try AIModelCache.default.deleteEntry(for: path, options: specializationOptions)
                print("Deleted CoreAI cached specialization for \(unit): \(path.lastPathComponent)")
            } catch {
                throw RunnerFailure("deleting CoreAI model cache entry", error)
            }
        }
        let model: AIModel
        do {
            model = try await AIModel(contentsOf: path, options: specializationOptions)
        } catch {
            throw RunnerFailure("loading \(path.path) for \(unit)", error)
        }
        let fn: InferenceFunction
        do {
            guard let loaded = try model.loadFunction(named: "main") else {
                throw RunnerFailure("loading CoreAI function 'main'", details: "model functions: \(model.functionNames)")
            }
            fn = loaded
        } catch {
            throw RunnerFailure("loading CoreAI function 'main'", details: "\(String(reflecting: error)); model functions: \(model.functionNames)")
        }
        var models = [model]
        var functions = [fn]
        if workerCount > 1 {
            for _ in 1..<workerCount {
                let nextModel: AIModel
                do {
                    nextModel = try await AIModel(contentsOf: path, options: specializationOptions)
                } catch {
                    throw RunnerFailure("loading worker model \(models.count + 1)", error)
                }
                guard let nextFunction = try nextModel.loadFunction(named: "main") else {
                    throw RunnerFailure("loading worker function 'main'", details: "worker model functions: \(nextModel.functionNames)")
                }
                models.append(nextModel); functions.append(nextFunction)
            }
        }
        _ = models
        let desc = fn.descriptor
        guard let rayInput = ndDesc(desc.inputDescriptor(of: "ray_o"), "ray_o").shape.first else { fatalError("ray batch dimension missing") }
        let baseScene = try makeScene(depth: depth, rayCount: rayInput * workerCount)
        let rayPattern = ProcessInfo.processInfo.environment["ANE_BVH_RAY_PATTERN"] ?? "vertical"
        let scene = try makeRayPattern(baseScene, rayPattern)
        let shards = (0..<workerCount).map { rayShard(scene, start: $0 * rayInput, count: rayInput) }
        let inputs = shards.map { makeInputs($0, desc) }
        let outputs = functions.map { OutputBuffers($0.descriptor) }
        let workers = functions.indices.map { WorkerCall(function: functions[$0], inputs: inputs[$0], outputs: outputs[$0]) }
        print("CoreAI outputs: \(Array(desc.outputNames)); requested=\(unit); mode=\(mode); tasks=\(workerCount); batchPerTask=\(rayInput); ray_pattern=\(rayPattern)")
        if workerCount == 1 {
            for _ in 0..<warmup { try await runInto(fn, inputs[0], outputs[0]) }
        } else {
            for _ in 0..<warmup { try await runConcurrently(workers) }
        }
        // The oracle reads the output buffers before the timed loop. Ensure those
        // buffers contain a real inference result even when the caller requests 0 warmups.
        if warmup == 0 {
            if workerCount == 1 { try await runInto(fn, inputs[0], outputs[0]) }
            else { try await runConcurrently(workers) }
        }
        var scalarResult: ([Float], [Bool])?
        var scalarMs = -1.0, neonBruteForceMs = -1.0, neonBVHMs = -1.0
        if verify {
            let scalar = benchmarkReference { referenceScalar(scene) }
            let neonBruteForce = benchmarkReference { referenceNEONBruteForce(scene) }
            let neonBVH = benchmarkReference { referenceNEONBVH(scene) }
            let bruteForceCheck = parity((t: neonBruteForce.value.0, hit: neonBruteForce.value.1), expected: scalar.value)
            let bvhCheck = parity((t: neonBVH.value.0, hit: neonBVH.value.1), expected: scalar.value)
            guard bruteForceCheck.ok && bvhCheck.ok else {
                fputs(String(format: "NEON parity failed: brute_hit=%d brute_distance=%d bvh_hit=%d bvh_distance=%d max_abs_t=%.6g\n",
                              bruteForceCheck.hitMismatches, bruteForceCheck.distanceMismatches,
                              bvhCheck.hitMismatches, bvhCheck.distanceMismatches,
                              max(bruteForceCheck.maxError, bvhCheck.maxError)), stderr)
                exit(1)
            }
            scalarResult = scalar.value
            scalarMs = scalar.medianMs
            neonBruteForceMs = neonBruteForce.medianMs
            neonBVHMs = neonBVH.medianMs
        }
        let decoded = outputs.map(decode)
        let got = (t: decoded.flatMap { $0.t }, hit: decoded.flatMap { $0.hit })
        let check = scalarResult.map { parity(got, expected: $0) } ?? (true, Float(0), 0, 0)
        guard check.0 else {
            fputs(String(format: "Swift oracle parity failed: hit_mismatches=%d distance_mismatches=%d max_abs_t=%.6g\n",
                          check.2, check.3, check.1), stderr)
            exit(1)
        }
        let maxError = check.1

        if workerCount == 1 {
            var times = [Double](); times.reserveCapacity(repeats)
            for _ in 0..<repeats { let t = clockMs(); try await runInto(fn, inputs[0], outputs[0]); times.append(clockMs() - t) }
            print(String(format: "mode=single unit=%@ rays=%d leaves=%d parity=%@ max_abs_t=%.5g swift_scalar_ms=%.4f swift_neon_bruteforce_ms=%.4f swift_neon_bvh_ms=%.4f median_ms=%.4f p10_ms=%.4f p90_ms=%.4f",
                         unit, scene.rayCount, scene.triangleCount, verify ? "true" : "skipped", maxError,
                         scalarMs, neonBruteForceMs, neonBVHMs,
                         median(times), percentile(times, 0.10), percentile(times, 0.90)))
        } else {
            var serial = [Double](), parallel = [Double]()
            for _ in 0..<repeats {
                var t = clockMs()
                for worker in workers { try await runInto(worker.function, worker.inputs, worker.outputs) }
                serial.append(clockMs() - t)
                t = clockMs(); try await runConcurrently(workers); parallel.append(clockMs() - t)
            }
            let rays = scene.rayCount
            print(String(format: "mode=%@ unit=%@ tasks=%d scheduling=system_managed rays=%d leaves=%d parity=%@ swift_scalar_ms=%.4f swift_neon_bruteforce_ms=%.4f swift_neon_bvh_ms=%.4f serial_batch_median_ms=%.4f concurrent_batch_median_ms=%.4f throughput_speedup=%.3f",
                         mode, unit, workerCount, rays, scene.triangleCount, verify ? "true" : "skipped",
                         scalarMs, neonBruteForceMs, neonBVHMs, median(serial), median(parallel), median(serial) / median(parallel)))
        }
    }
    static func percentile(_ values: [Double], _ p: Double) -> Double {
        let s = values.sorted(); guard !s.isEmpty else { return 0 }
        return s[min(s.count - 1, Int((Double(s.count - 1) * p).rounded()))]
    }
}
