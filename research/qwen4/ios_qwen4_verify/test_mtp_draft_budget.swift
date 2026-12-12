// xcrun swiftc -O AnemllForge/MTPDraftBudget.swift test_mtp_draft_budget.swift -o /tmp/test_mtp_budget && /tmp/test_mtp_budget
@main
struct MTPDraftBudgetTests {
    static func main() {
        for left in 0...128 {
            for space in 0...32 {
                for mode in 0...13 {
                    let b = MTPDraftBudget(remaining: left, context: space, maxDrafts: mode)
                    precondition(b.limit == max(0, min(5, mode, left - 1, space - 1)))
                    let wide = MTPDraftBudget(remaining: left, context: space, maxDrafts: mode, splitANE: true)
                    precondition(wide.limit == max(0, min(11, mode, left - 1, space - 1)))
                    for step in 0...10 {
                        let final = step > 0 && step + 2 == left && space >= left &&
                            step < min(5, mode)
                        precondition(b.canFinish(step: step, drafted: 10, accepted: 10) == final)
                        precondition(!b.canFinish(step: step, drafted: 9, accepted: 9))
                        precondition(!b.canFinish(step: step, drafted: 35, accepted: 34))
                    }
                }
            }
        }
        for rows in 7...12 {
            for keep in 1...rows {
                let outcome = SplitGdnCommit(rows: rows, keep: keep)
                switch outcome {
                case .full: precondition(keep == rows)
                case .firstPrefix(let n): precondition(keep == n && n < 6)
                case .firstBlock: precondition(keep == 6)
                case .tailPrefix(let n): precondition(keep > 6 && keep < rows && n == keep - 6)
                }
            }
        }
        print("PASS MTP draft limits, final proposal eligibility and rejection history")
    }
}
