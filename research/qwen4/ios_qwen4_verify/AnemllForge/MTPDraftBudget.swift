// The target emits one token in addition to the accepted draft prefix.
struct MTPDraftBudget {
    let limit: Int
    private let remaining: Int

    init(remaining: Int, context: Int, maxDrafts: Int) {
        self.remaining = remaining
        limit = max(0, min(5, maxDrafts, max(1, remaining) - 1, max(1, context) - 1))
    }

    // After two full batches' worth of accepted proposals without a miss,
    // allow one more proposal if it could save a single-token verification.
    // A context limit or a shorter MTP mode alone must never trigger this.
    func canFinish(step: Int, drafted: Int, accepted: Int) -> Bool {
        step > 0 && step == limit - 1 && limit + 1 == remaining &&
            drafted >= 10 && accepted == drafted
    }
}
