#import <Foundation/Foundation.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (^Qwen4PhoneLogBlock)(NSString * _Nonnull line);
void qwen4_run_phone_verify(Qwen4PhoneLogBlock _Nonnull logger);

// Fast Interactive Chat Engine (Metal 4 + DS4 Grouped MoE + 4.8 GB ClassLRU + Dec 7 MTP5 + 98K Vocab Pruning)
typedef void (^Qwen4FastProgressBlock)(NSString * _Nonnull status);
typedef BOOL (^Qwen4FastShouldStopBlock)(void);
typedef void (^Qwen4FastPrefillProgressBlock)(int doneToks, int totalToks, double tpsSoFar);
typedef void (^Qwen4FastPrefillDoneBlock)(double prefillTps, double prefillMs, int nPromptToks);
typedef void (^Qwen4FastTokenBlock)(NSString * _Nonnull piece, double decodeTps, double cacheHitPct, double mtpTokPerCyc);

void * _Nullable qwen4_fast_chat_init(
    int moe_cache_mib,
    int n_ctx,
    int mtp_n_max,
    Qwen4FastProgressBlock _Nullable on_progress,
    NSString * _Nullable * _Nullable out_error);

void qwen4_fast_chat_reset(void * _Nullable handle);

NSString * _Nonnull qwen4_fast_chat_generate_turn(
    void * _Nonnull handle,
    NSString * _Nonnull prompt_text,
    int max_new_tokens,
    Qwen4FastShouldStopBlock _Nullable should_stop,
    Qwen4FastPrefillProgressBlock _Nullable on_prefill_progress,
    Qwen4FastPrefillDoneBlock _Nullable on_prefill_done,
    Qwen4FastTokenBlock _Nullable on_token);

void qwen4_fast_chat_free(void * _Nullable handle);

#ifdef __cplusplus
}
#endif
