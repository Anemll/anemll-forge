import CoreAI
import Foundation

func clockMs() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000 }
func median(_ values: [Double]) -> Double {
    let s = values.sorted(); guard !s.isEmpty else { return 0 }
    return s.count.isMultiple(of: 2) ? (s[s.count / 2 - 1] + s[s.count / 2]) * 0.5 : s[s.count / 2]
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
    let hitDescriptor: NDArrayDescriptor
    init(_ desc: InferenceFunctionDescriptor) {
        guard let t = desc.outputDescriptor(of: "nearest_t"), let h = desc.outputDescriptor(of: "hit") else { fatalError("missing output descriptors") }
        nearestDescriptor = ndDesc(t, "nearest_t"); hitDescriptor = ndDesc(h, "hit")
        nearestT = NDArray(descriptor: nearestDescriptor)
        hit = NDArray(descriptor: hitDescriptor)
    }
}

func runInto(_ fn: InferenceFunction, _ inputs: [String: NDArray], _ outputs: OutputBuffers) async throws {
    var views = InferenceFunction.MutableViews()
    views.insert(_overrideLifetime(outputs.nearestT.mutableRawView(), borrowing: outputs), for: "nearest_t")
    views.insert(_overrideLifetime(outputs.hit.mutableRawView(), borrowing: outputs), for: "hit")
    _ = try await fn.run(inputs: inputs, outputViews: views)
}

func runPair(_ fnA: InferenceFunction, _ fnB: InferenceFunction,
             _ a: [String: NDArray], _ b: [String: NDArray],
             _ outA: OutputBuffers, _ outB: OutputBuffers) async throws {
    async let first: Void = runInto(fnA, a, outA)
    async let second: Void = runInto(fnB, b, outB)
    _ = try await (first, second)
}

func decode(_ outputs: OutputBuffers) -> (t: [Float], hit: [Bool]) {
    return (unpackF16(outputs.nearestT, descriptor: outputs.nearestDescriptor),
            unpackF16(outputs.hit, descriptor: outputs.hitDescriptor).map { $0 > 0.5 })
}

func parity(_ got: (t: [Float], hit: [Bool]), scene: BVHScene) -> (Bool, Float) {
    let (expectedT, expectedHit) = reference(scene)
    guard got.t.count == expectedT.count, got.hit == expectedHit else { return (false, .infinity) }
    var maxError: Float = 0
    for i in expectedT.indices where expectedHit[i] {
        let error = abs(got.t[i] - expectedT[i]); maxError = max(maxError, error)
        if error >= 0.02 { return (false, maxError) }
    }
    return (true, maxError)
}

@main struct BVHRunner {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            fputs("usage: ane_bvh <model.aimodel> <depth> [ane|gpu] [warmup=10] [repeats=100] [single|dual] [verify=1|0]\n", stderr)
            exit(2)
        }
        let path = URL(fileURLWithPath: args[1]), depth = Int(args[2])!
        let unit = args.count > 3 ? args[3] : "ane"
        let warmup = args.count > 4 ? Int(args[4])! : 10
        let repeats = args.count > 5 ? Int(args[5])! : 100
        let mode = args.count > 6 ? args[6] : "single"
        let verify = args.count <= 7 || args[7] != "0"
        guard mode == "single" || mode == "dual" else { fatalError("mode must be single or dual") }
        let compute: ComputeUnitKind
        switch unit { case "ane": compute = .neuralEngine; case "gpu": compute = .gpu; default: fatalError("unit must be ane or gpu; CPU baseline is the native Swift reference") }
        guard mode != "dual" || unit == "ane" else { fatalError("dual mode is for two independent ANE-preferred tasks; use unit=ane") }
        let model = try await AIModel(contentsOf: path, options: SpecializationOptions(preferredComputeUnitKind: compute))
        guard let fn = try model.loadFunction(named: "main") else { fatalError("model has no main function: \(model.functionNames)") }
        let modelB: AIModel?
        let fnB: InferenceFunction?
        if mode == "dual" {
            let secondModel = try await AIModel(contentsOf: path, options: SpecializationOptions(preferredComputeUnitKind: compute))
            guard let secondFunction = try secondModel.loadFunction(named: "main") else { fatalError("second model has no main function") }
            modelB = secondModel; fnB = secondFunction
        } else {
            modelB = nil; fnB = nil
        }
        _ = modelB
        let desc = fn.descriptor
        guard let rayInput = ndDesc(desc.inputDescriptor(of: "ray_o"), "ray_o").shape.first else { fatalError("ray batch dimension missing") }
        let scene = try makeScene(depth: depth, rayCount: rayInput * (mode == "dual" ? 2 : 1))
        let inputA: [String: NDArray], inputB: [String: NDArray]?
        let sceneA: BVHScene, sceneB: BVHScene?
        if mode == "dual" {
            sceneA = rayShard(scene, start: 0, count: rayInput)
            sceneB = rayShard(scene, start: rayInput, count: rayInput)
            inputA = makeInputs(sceneA, desc); inputB = makeInputs(sceneB!, desc)
        } else {
            sceneA = scene; sceneB = nil; inputA = makeInputs(scene, desc); inputB = nil
        }
        print("CoreAI outputs: \(Array(desc.outputNames)); requested=\(unit); mode=\(mode); batchPerTask=\(rayInput)")
        let outputsA = OutputBuffers(desc), outputsB = OutputBuffers(desc)
        if mode == "single" {
            for _ in 0..<warmup { try await runInto(fn, inputA, outputsA) }
        } else {
            for _ in 0..<warmup { try await runPair(fn, fnB!, inputA, inputB!, outputsA, outputsB) }
        }
        let checkA = verify ? parity(decode(outputsA), scene: sceneA) : (true, Float(0))
        var checkB = (true, Float(0))
        if verify && mode == "dual" { checkB = parity(decode(outputsB), scene: sceneB!) }
        guard checkA.0 && checkB.0 else { fputs("Swift oracle parity failed\n", stderr); exit(1) }

        if mode == "single" {
            var times = [Double](); times.reserveCapacity(repeats)
            for _ in 0..<repeats { let t = clockMs(); try await runInto(fn, inputA, outputsA); times.append(clockMs() - t) }
            print(String(format: "mode=single unit=%@ rays=%d leaves=%d parity=%@ max_abs_t=%.5g median_ms=%.4f p10_ms=%.4f p90_ms=%.4f",
                         unit, scene.rayCount, scene.triangleCount, verify ? "true" : "skipped", checkA.1,
                         median(times), percentile(times, 0.10), percentile(times, 0.90)))
        } else {
            var serial = [Double](), parallel = [Double]()
            for _ in 0..<repeats {
                var t = clockMs(); try await runInto(fn, inputA, outputsA); try await runInto(fnB!, inputB!, outputsB); serial.append(clockMs() - t)
                t = clockMs(); try await runPair(fn, fnB!, inputA, inputB!, outputsA, outputsB); parallel.append(clockMs() - t)
            }
            let rays = scene.rayCount
            print(String(format: "mode=dual unit=%@ tasks=2 scheduling=system_managed rays=%d leaves=%d parity=%@ serial_pair_median_ms=%.4f concurrent_pair_median_ms=%.4f throughput_speedup=%.3f",
                         unit, rays, scene.triangleCount, verify ? "true" : "skipped", median(serial), median(parallel), median(serial) / median(parallel)))
        }
    }
    static func percentile(_ values: [Double], _ p: Double) -> Double {
        let s = values.sorted(); guard !s.isEmpty else { return 0 }
        return s[min(s.count - 1, Int((Double(s.count - 1) * p).rounded()))]
    }
}
