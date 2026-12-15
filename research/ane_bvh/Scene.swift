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
    case badRayPattern(String)
    var description: String {
        switch self {
        case .badDepth(let d): return "depth must be an odd number in 1...9 (got \(d))"
        case .badRayCount(let n): return "ray count must be positive (got \(n))"
        case .badRayPattern(let pattern): return "unknown ray pattern: \(pattern)"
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
    var origins = [Float16](), directions = [Float16]()
    let triangleCount = orderedTriangles.count / 9
    for i in 0..<rayCount {
        let leaf = i % triangleCount, sample = i / triangleCount, q = leaf * 9
        let u = 0.25 + Float(sample % 4) * 0.05
        let v = 0.25 + Float((sample / 4) % 4) * 0.05
        let w = 1 - u - v
        let px = w * Float(orderedTriangles[q]) + u * Float(orderedTriangles[q + 3]) + v * Float(orderedTriangles[q + 6])
        let py = w * Float(orderedTriangles[q + 1]) + u * Float(orderedTriangles[q + 4]) + v * Float(orderedTriangles[q + 7])
        // Targets stay well inside each triangle. Vertical rays avoid edge-sensitive
        // grazing hits; an occasional offset ray exercises the root-miss path.
        let missOffset: Float = i % 8 == 7 ? 4 : 0
        origins.append(contentsOf: [px + missOffset, py, 0].map(Float16.init))
        directions.append(contentsOf: [0, 0, -1].map(Float16.init))
    }
    return BVHScene(depth: depth, side: side, bounds: bounds, triangles: orderedTriangles,
                    origins: origins, directions: directions)
}

/// Deterministic runtime-input variants for Core AI correctness checks. The model
/// graph and fixed tensor shapes stay unchanged; only ray origins/directions vary.
func makeRayPattern(_ scene: BVHScene, _ pattern: String) throws -> BVHScene {
    guard pattern == "vertical" || pattern == "oblique" || pattern == "root-miss" else {
        throw SceneError.badRayPattern(pattern)
    }
    guard pattern != "vertical" else { return scene }
    var origins = scene.origins
    var directions = scene.directions
    for ray in 0..<scene.rayCount {
        let q = ray * 3
        if pattern == "root-miss" || ray % 8 == 7 {
            origins[q] = Float16(Float(origins[q]) + 4)
            continue
        }
        let triangle = ray % scene.triangleCount
        let t = triangle * 9
        let v0 = SIMD3<Float>(Float(scene.triangles[t]), Float(scene.triangles[t + 1]), Float(scene.triangles[t + 2]))
        let v1 = SIMD3<Float>(Float(scene.triangles[t + 3]), Float(scene.triangles[t + 4]), Float(scene.triangles[t + 5]))
        let v2 = SIMD3<Float>(Float(scene.triangles[t + 6]), Float(scene.triangles[t + 7]), Float(scene.triangles[t + 8]))
        let target = v0 * 0.25 + v1 * 0.35 + v2 * 0.40
        let direction: SIMD3<Float>
        switch ray % 4 {
        case 0: direction = SIMD3<Float>(0.25, 0.125, -1)
        case 1: direction = SIMD3<Float>(-0.25, 0.125, -1)
        case 2: direction = SIMD3<Float>(0.125, -0.25, -1)
        default: direction = SIMD3<Float>(-0.125, -0.25, -1)
        }
        let origin = target - direction * 2.5
        origins.replaceSubrange(q..<(q + 3), with: [Float16(origin.x), Float16(origin.y), Float16(origin.z)])
        directions.replaceSubrange(q..<(q + 3), with: [Float16(direction.x), Float16(direction.y), Float16(direction.z)])
    }
    return BVHScene(depth: scene.depth, side: scene.side, bounds: scene.bounds, triangles: scene.triangles,
                    origins: origins, directions: directions)
}

func referenceScalar(_ scene: BVHScene) -> ([Float], [Bool]) {
    var nearest = [Float](repeating: 1.0e4, count: scene.rayCount)
    for r in 0..<scene.rayCount {
        let ro = r * 3
        let ox = Float(scene.origins[ro]), oy = Float(scene.origins[ro + 1]), oz = Float(scene.origins[ro + 2])
        let dx = Float(scene.directions[ro]), dy = Float(scene.directions[ro + 1]), dz = Float(scene.directions[ro + 2])
        for i in 0..<scene.triangleCount {
            let q = i * 9
            let v0x = Float(scene.triangles[q]), v0y = Float(scene.triangles[q + 1]), v0z = Float(scene.triangles[q + 2])
            let e1x = Float(scene.triangles[q + 3]) - v0x
            let e1y = Float(scene.triangles[q + 4]) - v0y
            let e1z = Float(scene.triangles[q + 5]) - v0z
            let e2x = Float(scene.triangles[q + 6]) - v0x
            let e2y = Float(scene.triangles[q + 7]) - v0y
            let e2z = Float(scene.triangles[q + 8]) - v0z
            let px = dy * e2z - dz * e2y
            let py = dz * e2x - dx * e2z
            let pz = dx * e2y - dy * e2x
            let det = e1x * px + e1y * py + e1z * pz
            if abs(det) <= 1.0e-5 { continue }
            let inv = 1 / det, tvx = ox - v0x, tvy = oy - v0y, tvz = oz - v0z
            let u = (tvx * px + tvy * py + tvz * pz) * inv
            if u < 0 || u > 1 { continue }
            let qx = tvy * e1z - tvz * e1y
            let qy = tvz * e1x - tvx * e1z
            let qz = tvx * e1y - tvy * e1x
            let v = (dx * qx + dy * qy + dz * qz) * inv
            if v < 0 || u + v > 1 { continue }
            let t = (e2x * qx + e2y * qy + e2z * qz) * inv
            if t > 1.0e-5 { nearest[r] = min(nearest[r], t) }
        }
    }
    return (nearest, nearest.map { $0 < 1.0e4 })
}

/// Four-ray packet reference. SIMD4 arithmetic lowers to the native AdvSIMD/NEON
/// vector instructions on Apple Silicon; the scalar oracle above stays independent.
func referenceNEONBruteForce(_ scene: BVHScene) -> ([Float], [Bool]) {
    let packetWidth = 4
    let packetCount = (scene.rayCount + packetWidth - 1) / packetWidth
    var nearest = [Float](repeating: 1.0e4, count: scene.rayCount)

    for packet in 0..<packetCount {
        let firstRay = packet * packetWidth
        let validLanes = min(packetWidth, scene.rayCount - firstRay)
        let rays = makeRayPacket(scene, firstRay: firstRay)
        let ox = rays.ox, oy = rays.oy, oz = rays.oz
        let dx = rays.dx, dy = rays.dy, dz = rays.dz

        var packetNearest = SIMD4<Float>(repeating: 1.0e4)
        for triangle in 0..<scene.triangleCount {
            let q = triangle * 9
            let v0x = Float(scene.triangles[q]), v0y = Float(scene.triangles[q + 1]), v0z = Float(scene.triangles[q + 2])
            let e1x = Float(scene.triangles[q + 3]) - v0x
            let e1y = Float(scene.triangles[q + 4]) - v0y
            let e1z = Float(scene.triangles[q + 5]) - v0z
            let e2x = Float(scene.triangles[q + 6]) - v0x
            let e2y = Float(scene.triangles[q + 7]) - v0y
            let e2z = Float(scene.triangles[q + 8]) - v0z

            let pX = dy * e2z - dz * e2y
            let pY = dz * e2x - dx * e2z
            let pZ = dx * e2y - dy * e2x
            let determinant = pX * e1x + pY * e1y + pZ * e1z
            let inverse = SIMD4<Float>(repeating: 1) / determinant
            let tX = ox - v0x, tY = oy - v0y, tZ = oz - v0z
            let u = (tX * pX + tY * pY + tZ * pZ) * inverse
            let qX = tY * e1z - tZ * e1y
            let qY = tZ * e1x - tX * e1z
            let qZ = tX * e1y - tY * e1x
            let v = (dx * qX + dy * qY + dz * qZ) * inverse
            let distance = (qX * e2x + qY * e2y + qZ * e2z) * inverse

            // Keep validity and nearest-distance selection in SIMD masks. Extracting
            // individual lanes here makes the optimizer scalarize the packet math.
            let absoluteDeterminant = simdMaximum(determinant, -determinant)
            let zero = SIMD4<Float>(repeating: 0)
            let one = SIMD4<Float>(repeating: 1)
            var valid = SIMD4<Float>(repeating: 1)
            valid = valid.replacing(with: zero, where: absoluteDeterminant .<= SIMD4<Float>(repeating: 1.0e-5))
            valid = valid.replacing(with: zero, where: u .< zero)
            valid = valid.replacing(with: zero, where: u .> one)
            valid = valid.replacing(with: zero, where: v .< zero)
            valid = valid.replacing(with: zero, where: (u + v) .> one)
            valid = valid.replacing(with: zero, where: distance .<= SIMD4<Float>(repeating: 1.0e-5))
            let hitMask = valid .> zero
            let candidate = simdMinimum(packetNearest, distance)
            packetNearest = packetNearest.replacing(with: candidate, where: hitMask)
        }

        for lane in 0..<validLanes { nearest[firstRay + lane] = packetNearest[lane] }
    }
    return (nearest, nearest.map { $0 < 1.0e4 })
}

/// Four-ray packet BVH traversal. Each node's AABB is tested against all lanes;
/// subtrees missed by every active lane are skipped before triangle work.
func referenceNEONBVH(_ scene: BVHScene) -> ([Float], [Bool]) {
    let packetWidth = 4
    let packetCount = (scene.rayCount + packetWidth - 1) / packetWidth
    let firstLeaf = (1 << scene.depth) - 1
    var nearest = [Float](repeating: 1.0e4, count: scene.rayCount)

    for packetIndex in 0..<packetCount {
        let packet = makeRayPacket(scene, firstRay: packetIndex * packetWidth)
        let validLanes = min(packetWidth, scene.rayCount - packetIndex * packetWidth)
        var packetNearest = SIMD4<Float>(repeating: 1.0e4)
        var stack: [(node: Int, level: Int)] = [(0, 0)]
        stack.reserveCapacity(scene.depth + 1)

        while let entry = stack.popLast() {
            let node = entry.node
            let active = rayPacketAABBMask(scene, node: node, packet: packet, nearest: packetNearest)
            guard active[0] > 0 || active[1] > 0 || active[2] > 0 || active[3] > 0 else { continue }
            if entry.level == scene.depth {
                intersectPacketTriangle(scene, triangle: node - firstLeaf, packet: packet,
                                        active: active, nearest: &packetNearest)
            } else {
                let levelBase = (1 << entry.level) - 1
                let nextLevelBase = (1 << (entry.level + 1)) - 1
                let localNode = node - levelBase
                let leftChild = nextLevelBase + localNode
                let rightChild = nextLevelBase + (1 << entry.level) + localNode
                stack.append((rightChild, entry.level + 1))
                stack.append((leftChild, entry.level + 1))
            }
        }

        let firstRay = packetIndex * packetWidth
        for lane in 0..<validLanes { nearest[firstRay + lane] = packetNearest[lane] }
    }
    return (nearest, nearest.map { $0 < 1.0e4 })
}

private struct RayPacket4 {
    let ox: SIMD4<Float>
    let oy: SIMD4<Float>
    let oz: SIMD4<Float>
    let dx: SIMD4<Float>
    let dy: SIMD4<Float>
    let dz: SIMD4<Float>
}

private func makeRayPacket(_ scene: BVHScene, firstRay: Int) -> RayPacket4 {
    var ox = SIMD4<Float>(repeating: 4) // padded lanes miss the scene root
    var oy = SIMD4<Float>(repeating: 0)
    var oz = SIMD4<Float>(repeating: 0)
    var dx = SIMD4<Float>(repeating: 0)
    var dy = SIMD4<Float>(repeating: 0)
    var dz = SIMD4<Float>(repeating: -1)
    let validLanes = min(4, scene.rayCount - firstRay)
    for lane in 0..<validLanes {
        let q = (firstRay + lane) * 3
        ox[lane] = Float(scene.origins[q])
        oy[lane] = Float(scene.origins[q + 1])
        oz[lane] = Float(scene.origins[q + 2])
        dx[lane] = Float(scene.directions[q])
        dy[lane] = Float(scene.directions[q + 1])
        dz[lane] = Float(scene.directions[q + 2])
    }
    return RayPacket4(ox: ox, oy: oy, oz: oz, dx: dx, dy: dy, dz: dz)
}

private func rayPacketAABBMask(_ scene: BVHScene, node: Int, packet: RayPacket4,
                              nearest: SIMD4<Float>) -> SIMD4<Float> {
    let q = node * 6
    let zero = SIMD4<Float>(repeating: 0)
    var tNear = SIMD4<Float>(repeating: -.infinity)
    var tFar = SIMD4<Float>(repeating: .infinity)
    var valid = SIMD4<Float>(repeating: 1)
    clipRayPacketAxis(packet.ox, packet.dx, Float(scene.bounds[q]), Float(scene.bounds[q + 3]),
                      &tNear, &tFar, &valid)
    clipRayPacketAxis(packet.oy, packet.dy, Float(scene.bounds[q + 1]), Float(scene.bounds[q + 4]),
                      &tNear, &tFar, &valid)
    clipRayPacketAxis(packet.oz, packet.dz, Float(scene.bounds[q + 2]), Float(scene.bounds[q + 5]),
                      &tNear, &tFar, &valid)

    tNear = simdMaximum(tNear, zero)
    valid = valid.replacing(with: zero, where: tFar .< tNear)
    valid = valid.replacing(with: zero, where: tNear .> nearest)
    return valid
}

@inline(__always) private func clipRayPacketAxis(_ origin: SIMD4<Float>, _ direction: SIMD4<Float>,
                                                 _ lower: Float, _ upper: Float,
                                                 _ tNear: inout SIMD4<Float>, _ tFar: inout SIMD4<Float>,
                                                 _ valid: inout SIMD4<Float>) {
    let zero = SIMD4<Float>(repeating: 0)
    let one = SIMD4<Float>(repeating: 1)
    let lo = SIMD4<Float>(repeating: lower)
    let hi = SIMD4<Float>(repeating: upper)
    let parallel = direction .== zero
    var inside = one
    inside = inside.replacing(with: zero, where: origin .< lo)
    inside = inside.replacing(with: zero, where: origin .> hi)
    let parallelLanes = one.replacing(with: zero, where: direction .!= zero)
    valid *= one - parallelLanes + parallelLanes * inside

    let safeDirection = direction.replacing(with: one, where: parallel)
    let first = (lo - origin) / safeDirection
    let second = (hi - origin) / safeDirection
    var axisNear = simdMinimum(first, second)
    var axisFar = simdMaximum(first, second)
    axisNear = axisNear.replacing(with: SIMD4<Float>(repeating: -.infinity), where: parallel)
    axisFar = axisFar.replacing(with: SIMD4<Float>(repeating: .infinity), where: parallel)
    tNear = simdMaximum(tNear, axisNear)
    tFar = simdMinimum(tFar, axisFar)
}

private func intersectPacketTriangle(_ scene: BVHScene, triangle: Int, packet: RayPacket4,
                                     active: SIMD4<Float>, nearest: inout SIMD4<Float>) {
    let q = triangle * 9
    let v0x = Float(scene.triangles[q]), v0y = Float(scene.triangles[q + 1]), v0z = Float(scene.triangles[q + 2])
    let e1x = Float(scene.triangles[q + 3]) - v0x
    let e1y = Float(scene.triangles[q + 4]) - v0y
    let e1z = Float(scene.triangles[q + 5]) - v0z
    let e2x = Float(scene.triangles[q + 6]) - v0x
    let e2y = Float(scene.triangles[q + 7]) - v0y
    let e2z = Float(scene.triangles[q + 8]) - v0z
    let pX = packet.dy * e2z - packet.dz * e2y
    let pY = packet.dz * e2x - packet.dx * e2z
    let pZ = packet.dx * e2y - packet.dy * e2x
    let determinant = pX * e1x + pY * e1y + pZ * e1z
    let inverse = SIMD4<Float>(repeating: 1) / determinant
    let tX = packet.ox - v0x, tY = packet.oy - v0y, tZ = packet.oz - v0z
    let u = (tX * pX + tY * pY + tZ * pZ) * inverse
    let qX = tY * e1z - tZ * e1y
    let qY = tZ * e1x - tX * e1z
    let qZ = tX * e1y - tY * e1x
    let v = (packet.dx * qX + packet.dy * qY + packet.dz * qZ) * inverse
    let distance = (qX * e2x + qY * e2y + qZ * e2z) * inverse
    let zero = SIMD4<Float>(repeating: 0)
    let one = SIMD4<Float>(repeating: 1)
    var valid = active
    let absoluteDeterminant = simdMaximum(determinant, -determinant)
    valid = valid.replacing(with: zero, where: absoluteDeterminant .<= SIMD4<Float>(repeating: 1.0e-5))
    valid = valid.replacing(with: zero, where: u .< zero)
    valid = valid.replacing(with: zero, where: u .> one)
    valid = valid.replacing(with: zero, where: v .< zero)
    valid = valid.replacing(with: zero, where: (u + v) .> one)
    valid = valid.replacing(with: zero, where: distance .<= SIMD4<Float>(repeating: 1.0e-5))
    valid = valid.replacing(with: zero, where: distance .> nearest)
    let candidate = simdMinimum(nearest, distance)
    nearest = nearest.replacing(with: candidate, where: valid .> zero)
}

@inline(__always) private func simdMinimum(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> SIMD4<Float> {
    a.replacing(with: b, where: a .> b)
}

@inline(__always) private func simdMaximum(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> SIMD4<Float> {
    a.replacing(with: b, where: a .< b)
}
