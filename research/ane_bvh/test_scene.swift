import Foundation

@main struct BVHReferenceTests {
    static func main() throws {
        var caseCount = 0
        for depth in [1, 3, 5, 9] {
            for rays in [1, 2, 3, 4, 5, 7, 8, 9, 17] {
                let scene = try makeScene(depth: depth, rayCount: rays)
                try assertParity(scene, label: "depth=\(depth),rays=\(rays)")
                caseCount += 1
            }
        }

        let boundaryBase = try makeScene(depth: 3, rayCount: 8)
        let boundaryOrigins: [Float16] = [
            -1, 0, 0,  1, 0, 0,  0, -1, 0,  0, 1, 0,
            -1, -1, 0,  1, 1, 0,  -1, 1, 0,  1, -1, 0
        ]
        let boundaryDirections = Array(repeating: [Float16(0), Float16(0), Float16(-1)], count: 8).flatMap { $0 }
        let boundaryScene = BVHScene(depth: boundaryBase.depth, side: boundaryBase.side,
                                     bounds: boundaryBase.bounds, triangles: boundaryBase.triangles,
                                     origins: boundaryOrigins, directions: boundaryDirections)
        try assertParity(boundaryScene, label: "parallel-rays-on-AABB-boundaries")
        caseCount += 1

        let base = try makeScene(depth: 5, rayCount: 1)
        let rayCount = 257
        var origins = [Float16](), directions = [Float16]()
        var state: UInt64 = 0x9e37_79b9_7f4a_7c15
        func randomUnit() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) / Float(1 << 24)
        }
        for ray in 0..<rayCount {
            let x = -2 + 4 * randomUnit()
            let y = -2 + 4 * randomUnit()
            let slopeX = -0.45 + 0.9 * randomUnit()
            let slopeY = -0.45 + 0.9 * randomUnit()
            let miss: Float = ray % 11 == 10 ? 6 : 0
            origins.append(contentsOf: [x + miss, y, 1].map(Float16.init))
            directions.append(contentsOf: [slopeX, slopeY, -1].map(Float16.init))
        }
        // Keep a guaranteed hit and mix in oblique rays from the randomized batch.
        origins.replaceSubrange(0..<3, with: base.origins)
        let variedScene = BVHScene(depth: base.depth, side: base.side, bounds: base.bounds,
                                   triangles: base.triangles, origins: origins, directions: directions)
        let varied = try assertParity(variedScene, label: "randomized-oblique,rays=\(rayCount)")
        guard varied.hits > 0, varied.misses > 0 else {
            throw TestFailure("randomized case did not exercise both hits and misses")
        }
        caseCount += 1
        print("NEON reference parity passed: \(caseCount) cases, packet tails, parallel boundary rays, hit/miss rays, and oblique directions")
    }

    @discardableResult
    static func assertParity(_ scene: BVHScene, label: String) throws -> (hits: Int, misses: Int) {
        let scalar = referenceScalar(scene)
        try assertEquivalent(scalar, referenceNEONBruteForce(scene), label: "\(label)/neon-brute-force")
        try assertEquivalent(scalar, referenceNEONBVH(scene), label: "\(label)/neon-bvh")
        return (scalar.1.filter { $0 }.count, scalar.1.filter { !$0 }.count)
    }

    static func assertEquivalent(_ scalar: ([Float], [Bool]), _ candidate: ([Float], [Bool]),
                                 label: String) throws {
        guard scalar.0.count == candidate.0.count, scalar.1 == candidate.1 else {
            let commonCount = min(scalar.1.count, candidate.1.count)
            let mismatches = (0..<commonCount).filter { scalar.1[$0] != candidate.1[$0] }.prefix(8)
            throw TestFailure("\(label): count scalar=\(scalar.0.count) candidate=\(candidate.0.count), hit mismatch indices=\(Array(mismatches))")
        }
        for ray in scalar.0.indices where scalar.1[ray] {
            let error = abs(scalar.0[ray] - candidate.0[ray])
            guard error.isFinite, error <= 1.0e-5 else {
                throw TestFailure("\(label): ray \(ray) distance mismatch scalar=\(scalar.0[ray]) candidate=\(candidate.0[ray])")
            }
        }
    }
}

struct TestFailure: Error, CustomStringConvertible {
    let message: String
    init(_ message: String) { self.message = message }
    var description: String { message }
}
