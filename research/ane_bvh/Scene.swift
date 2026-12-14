import Foundation

struct BVHScene {
    let depth: Int
    let side: Int
    let bounds: [Float16]
    let triangles: [Float16]
    let origins: [Float16]
    let directions: [Float16]
    var triangleCount: Int { triangles.count / 9 }
    var rayCount: Int { origins.count / 3 }
}

enum SceneError: Error, CustomStringConvertible {
    case badDepth(Int)
    case badRayCount(Int)
    var description: String {
        switch self {
        case .badDepth(let d): return "depth must be an odd number in 1...9 (got \(d))"
        case .badRayCount(let n): return "ray count must be positive (got \(n))"
        }
    }
}

/// Generates the demo scene and breadth-first balanced BVH entirely in Swift.
func makeScene(depth: Int, rayCount requestedRayCount: Int? = nil) throws -> BVHScene {
    guard depth >= 1, depth <= 9, depth % 2 == 1 else { throw SceneError.badDepth(depth) }
    let side = 1 << ((depth - 1) / 2)
    let leafCount = 1 << depth
    var tris = [[Float]]()
    tris.reserveCapacity(leafCount)
    for y in 0..<side {
        for x in 0..<side {
            let x0 = -1 + 2 * Float(x) / Float(side), x1 = -1 + 2 * Float(x + 1) / Float(side)
            let y0 = -1 + 2 * Float(y) / Float(side), y1 = -1 + 2 * Float(y + 1) / Float(side)
            let z = -2 - 0.015 * Float(x + y)
            let a: [Float] = [x0, y0, z], b: [Float] = [x1, y0, z]
            let c: [Float] = [x1, y1, z], d: [Float] = [x0, y1, z]
            tris.append(a + c + b)
            tris.append(a + d + c)
        }
    }
    var triLo = [[Float]](), triHi = [[Float]](), centers = [[Float]]()
    for t in tris {
        var lo = [Float](repeating: .infinity, count: 3), hi = [Float](repeating: -.infinity, count: 3)
        for v in 0..<3 { for axis in 0..<3 { lo[axis] = min(lo[axis], t[v * 3 + axis]); hi[axis] = max(hi[axis], t[v * 3 + axis]) } }
        triLo.append(lo); triHi.append(hi); centers.append(zip(lo, hi).map { ($0 + $1) * 0.5 })
    }

    struct Node { var lo: [Float]; var hi: [Float]; var leaf: Int? }
    var nodes: [[Int]: Node] = [:]
    func split(_ indices: [Int], _ path: [Int]) {
        var lo = [Float](repeating: .infinity, count: 3), hi = [Float](repeating: -.infinity, count: 3)
        for i in indices { for axis in 0..<3 { lo[axis] = min(lo[axis], triLo[i][axis]); hi[axis] = max(hi[axis], triHi[i][axis]) } }
        if indices.count == 1 { nodes[path] = Node(lo: lo, hi: hi, leaf: indices[0]); return }
        var axis = 0
        for a in 1..<3 where (hi[a] - lo[a]) > (hi[axis] - lo[axis]) { axis = a }
        let sorted = indices.sorted {
            if centers[$0][axis] == centers[$1][axis] { return $0 < $1 }
            return centers[$0][axis] < centers[$1][axis]
        }
        let middle = sorted.count / 2
        nodes[path] = Node(lo: lo, hi: hi, leaf: nil)
        split(Array(sorted[..<middle]), path + [0]); split(Array(sorted[middle...]), path + [1])
    }
    split(Array(0..<leafCount), [])

    var levels: [[[Int]]] = [[]]
    levels[0] = [[]]
    for _ in 0..<depth { levels.append(levels[levels.count - 1].map { $0 + [0] } + levels[levels.count - 1].map { $0 + [1] }) }
    var bounds = [Float16]()
    for level in levels { for path in level { let n = nodes[path]!; bounds.append(contentsOf: (n.lo + n.hi).map(Float16.init)) } }
    var orderedTriangles = [Float16]()
    for path in levels[depth] { orderedTriangles.append(contentsOf: tris[nodes[path]!.leaf!].map(Float16.init)) }

    let rayCount = requestedRayCount ?? side * side
    guard rayCount > 0 else { throw SceneError.badRayCount(rayCount) }
    let samplesPerCell = max(1, Int(ceil(sqrt(Double(rayCount) / Double(side * side)))))
    var origins = [Float16](), directions = [Float16]()
    for i in 0..<rayCount {
        let cell = i % (side * side), sample = i / (side * side)
        let x = cell % side, y = cell / side
        let sx = sample % samplesPerCell, sy = sample / samplesPerCell
        let px = -1 + 2 * (Float(x) + (Float(sx) + 0.37) / Float(samplesPerCell)) / Float(side)
        let py = -1 + 2 * (Float(y) + (Float(sy) + 0.61) / Float(samplesPerCell)) / Float(side)
        var d: [Float] = [px * 0.04 + 1.0e-4, py * 0.04 + 2.0e-4, -1]
        let norm = sqrt(d.reduce(Float(0)) { $0 + $1 * $1 }); d = d.map { $0 / norm }
        // Keep a deterministic miss path in dual batches so the leaf gate and oracle
        // cover both rays that hit the mesh and rays whose root AABB is missed.
        let missOffset: Float = i % 8 == 7 ? 4 : 0
        origins.append(contentsOf: [px * 2 + missOffset, py * 2, 0].map(Float16.init))
        directions.append(contentsOf: d.map(Float16.init))
    }
    return BVHScene(depth: depth, side: side, bounds: bounds, triangles: orderedTriangles,
                    origins: origins, directions: directions)
}

func reference(_ scene: BVHScene) -> ([Float], [Bool]) {
    var nearest = [Float](repeating: 1.0e4, count: scene.rayCount)
    for r in 0..<scene.rayCount {
        let o = (0..<3).map { Float(scene.origins[r * 3 + $0]) }
        let d = (0..<3).map { Float(scene.directions[r * 3 + $0]) }
        for i in 0..<scene.triangleCount {
            let q = i * 9
            let v0 = (0..<3).map { Float(scene.triangles[q + $0]) }
            let v1 = (0..<3).map { Float(scene.triangles[q + 3 + $0]) }
            let v2 = (0..<3).map { Float(scene.triangles[q + 6 + $0]) }
            let e1 = zip(v1, v0).map(-), e2 = zip(v2, v0).map(-)
            let p = cross(d, e2), det = dot(e1, p)
            if abs(det) <= 1.0e-5 { continue }
            let inv = 1 / det, tv = zip(o, v0).map(-), u = dot(tv, p) * inv
            if u < 0 || u > 1 { continue }
            let qv = cross(tv, e1), v = dot(d, qv) * inv
            if v < 0 || u + v > 1 { continue }
            let t = dot(e2, qv) * inv
            if t > 1.0e-5 { nearest[r] = min(nearest[r], t) }
        }
    }
    return (nearest, nearest.map { $0 < 1.0e4 })
}

private func dot(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).reduce(Float(0)) { $0 + $1.0 * $1.1 } }
private func cross(_ a: [Float], _ b: [Float]) -> [Float] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
