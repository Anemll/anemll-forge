// The target emits one token in addition to the accepted draft prefix.
struct MTPDraftBudget {
    // One pending input plus up to eleven drafts occupy at most two T6 calls.
    static let splitMax = 11
    static let splitModes = 6...splitMax
    let limit: Int
    private let remaining: Int

    init(remaining: Int, context: Int, maxDrafts: Int, splitANE: Bool = false, gpuMaxDrafts: Int = 5) {
        self.remaining = remaining
        let cap = splitANE ? Self.splitMax : max(5, gpuMaxDrafts)
        limit = max(0, min(cap, maxDrafts, max(1, remaining) - 1, max(1, context) - 1))
    }

    // After two full batches' worth of accepted proposals without a miss,
    // allow one more proposal if it could save a single-token verification.
    // A context limit or a shorter MTP mode alone must never trigger this.
    func canFinish(step: Int, drafted: Int, accepted: Int) -> Bool {
        step > 0 && step == limit - 1 && limit + 1 == remaining &&
            drafted >= 10 && accepted == drafted
    }
}

// The full first ANE block and the exact tail are already committed into
// different buffers. Only a rejected prefix inside a block needs replay.
enum SplitGdnCommit: Equatable {
    case firstPrefix(Int), firstBlock, tailPrefix(Int), full

    init(rows: Int, keep: Int) {
        precondition((7...(MTPDraftBudget.splitMax + 1)).contains(rows) && (1...rows).contains(keep))
        if keep == rows { self = .full }
        else if keep > 6 { self = .tailPrefix(keep - 6) }
        else if keep == 6 { self = .firstBlock }
        else { self = .firstPrefix(keep) }
    }
}
