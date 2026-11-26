// Arch 3A Optimization Suite (m6b):
//   1. --verify-p64 : L3 multi-tile INT8 KV attention parity at p0=64 (72 tokens total) vs FP32 ref
//   2. --verify-t16 : L0..L3 T=16 Metal 4.1 GPU TP0+TP1 parity vs FP32 ref
//   3. --bench-opt  :
//        (a) Shared-weight T=8 + T=16 Core AI mode 2 bonded half-FFN (wired delta + speed)
//        (b) Rank 0 (8192ch) vs Rank 1 (9216ch) vs 6144ch 4L-rotating cold-SLC FFN latency
//        (c) Simultaneous ANE || GPU FFN co-execution bandwidth probe on M6 fabric (ANE_6K || GPU_11MiB/22MiB)
//        (d) Full 4-layer T=16 Arch 3A alternating loop across 8K, 32K, 64K, 96K (KA + 2x26us sim RDMA)
//
// Build on m6b:
//   xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework Metal -framework IOSurface -lm -o tp2_arch3a_opt tp2_arch3a_opt.m
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <math.h>
#import <pthread.h>
#import <stdatomic.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <unistd.h>

static mach_timebase_info_data_t tb;
static double us(uint64_t t) { return (double)t * tb.numer / tb.denom / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double wiredMiB(void) {
	mach_port_t host = mach_host_self();
	vm_size_t ps = 0; host_page_size(host, &ps);
	vm_statistics64_data_t vm; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
	if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &cnt) != KERN_SUCCESS) return -1;
	return (double)vm.wire_count * (double)ps / (1024.0 * 1024.0);
}

static const uint32_t HID = 5120;
static const uint32_t LMAX_KV = 98304 + 256;
static const uint32_t ATTN_CK = 2048;
typedef struct { uint32_t n, p0, ck, nc, Lmax; } AttnPrm;

// ---- Core AI C bridge ----
typedef void *(*cai_model_load_fn)(const char *, int32_t, int32_t, char *, int32_t);
typedef void *(*cai_function_load_fn)(void *, const char *, char *, int32_t);
typedef int32_t (*cai_function_describe_fn)(void *, char *, int32_t);
typedef void *(*cai_buffer_create_fn)(int32_t, int32_t, const int64_t *, const int64_t *, char *, int32_t);
typedef void *(*cai_buffer_address_fn)(void *);
typedef void *(*cai_binding_create_fn)(void *, int32_t, const char **, void **, int32_t, const char **, void **,
                                       int32_t, const char **, void **, char *, int32_t);
typedef int32_t (*cai_run_fn)(int32_t, void **, double *, char *, int32_t);
typedef void (*cai_release_fn)(void *);

typedef struct {
	void *dl;
	cai_model_load_fn model_load;
	cai_function_load_fn fn_load;
	cai_function_describe_fn fn_desc;
	cai_buffer_create_fn buf_create;
	cai_buffer_address_fn buf_addr;
	cai_binding_create_fn bind_create;
	cai_run_fn run;
	cai_release_fn release;
} CoreAI;

static int loadCoreAI(CoreAI *c, const char *dylib) {
	c->dl = dlopen(dylib, RTLD_NOW);
	if (!c->dl) { fprintf(stderr, "dlopen(%s) failed: %s\n", dylib, dlerror()); return 1; }
	c->model_load = dlsym(c->dl, "cai_model_load");
	c->fn_load = dlsym(c->dl, "cai_function_load");
	c->fn_desc = dlsym(c->dl, "cai_function_describe");
	c->buf_create = dlsym(c->dl, "cai_buffer_create");
	c->buf_addr = dlsym(c->dl, "cai_buffer_address");
	c->bind_create = dlsym(c->dl, "cai_binding_create");
	c->run = dlsym(c->dl, "cai_run");
	c->release = dlsym(c->dl, "cai_release");
	return (!c->model_load || !c->fn_load || !c->buf_create || !c->bind_create || !c->run);
}

typedef struct {
	void *model;
	void *fn[4];
	void *inBuf, *outBuf;
	void *binding[4];
	__fp16 *inPtr, *outPtr;
	int64_t inStrideC, outStrideC;
} AneSet;

static int loadAneSet(CoreAI *c, AneSet *a, void *existingModel, const char *aimodelPath, const char *fnFmt, double *outLoadMs, double *outWiredDelta) {
	memset(a, 0, sizeof *a);
	char err[4096] = {0};
	double w0 = wiredMiB();
	uint64_t t0 = mach_absolute_time();
	a->model = existingModel ? existingModel : c->model_load(aimodelPath, 0, 1, err, sizeof err);
	if (!a->model) { fprintf(stderr, "cai_model_load(%s) failed: %s\n", aimodelPath, err); return 1; }
	for (int i = 0; i < 4; i++) {
		char nm[64];
		snprintf(nm, sizeof nm, fnFmt, i);
		a->fn[i] = c->fn_load(a->model, nm, err, sizeof err);
		if (!a->fn[i]) { fprintf(stderr, "cai_function_load(%s) failed: %s\n", nm, err); return 1; }
	}
	int32_t dlen = c->fn_desc(a->fn[0], NULL, 0);
	char *dj = calloc(dlen + 1, 1);
	c->fn_desc(a->fn[0], dj, dlen + 1);
	NSDictionary *desc = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:dj length:strlen(dj)] options:0 error:nil];
	free(dj);
	NSDictionary *inSpec = desc[@"inputs"][0], *outSpec = desc[@"outputs"][0];
	int64_t inShape[4], inStrides[4], outShape[4], outStrides[4];
	for (int k = 0; k < 4; k++) {
		inShape[k] = [inSpec[@"shape"][k] longLongValue];
		inStrides[k] = [inSpec[@"strides"][k] longLongValue];
		outShape[k] = [outSpec[@"shape"][k] longLongValue];
		outStrides[k] = [outSpec[@"strides"][k] longLongValue];
	}
	a->inStrideC = inStrides[1];
	a->outStrideC = outStrides[1];
	a->inBuf = c->buf_create(0, 4, inShape, inStrides, err, sizeof err);
	a->outBuf = c->buf_create(0, 4, outShape, outStrides, err, sizeof err);
	a->inPtr = (__fp16 *)c->buf_addr(a->inBuf);
	a->outPtr = (__fp16 *)c->buf_addr(a->outBuf);
	// Fill non-zero fp16 input (0.5)
	for (int64_t k = 0; k < HID * a->inStrideC; k++) a->inPtr[k] = (__fp16)0.5f;
	const char *inNm = "x", *outNm = "y";
	for (int i = 0; i < 4; i++) {
		a->binding[i] = c->bind_create(a->fn[i], 1, &inNm, &a->inBuf, 1, &outNm, &a->outBuf, 0, NULL, NULL, err, sizeof err);
		if (!a->binding[i]) { fprintf(stderr, "cai_binding_create(%d) failed: %s\n", i, err); return 1; }
	}
	if (outLoadMs) *outLoadMs = us(mach_absolute_time() - t0) / 1e3;
	if (outWiredDelta) *outWiredDelta = wiredMiB() - w0;
	return 0;
}

static void releaseAneSet(CoreAI *c, AneSet *a, BOOL releaseModel) {
	for (int i = 0; i < 4; i++) { if (a->binding[i]) c->release(a->binding[i]); if (a->fn[i]) c->release(a->fn[i]); }
	if (a->inBuf) c->release(a->inBuf);
	if (a->outBuf) c->release(a->outBuf);
	if (releaseModel && a->model) c->release(a->model);
}

// ---- Parameterized Metal 4.1 GPU Engine (T = 8 or 16) ----
typedef struct { id<MTLBuffer> idx, lut, scale, lra, lrb; uint32_t cout, cin, rank; } VQMat;
typedef struct { id<MTLBuffer> w8, scale, lra, lrb; uint32_t cout, cin, rank; } I8Mat;
typedef struct {
	int idx; BOOL isGDN;
	id<MTLBuffer> ln1, rot_in, rot_out;
	VQMat qkv, z, out_m;
	id<MTLBuffer> ab, conv_w, neg_a, dt, normw, S, CS;
	VQMat q, o; I8Mat k, v;
	id<MTLBuffer> qn, kn, K8, KS, V8, VS;
	id<MTLBuffer> lrb_in; uint32_t lrb_in_rows;
} GPULayer;

typedef struct {
	uint32_t T;
	id<MTLDevice> dev;
	id<MTLCommandQueue> q, kaQ;
	id<MTLComputePipelineState> p_rms, p_fwht, p_vqlr, p_i8lr, p_dsk, p_skr;
	id<MTLComputePipelineState> p_gconv, p_gqkv, p_ggates, p_grec, p_gnorm;
	id<MTLComputePipelineState> p_aprep, p_adec, p_acomb, p_bw, p_ka;
	float eps; double ropeInv[32];
	GPULayer layers[4];
	id<MTLBuffer> X, H32, H16, HQ16, Y32, Y16, R0, R1;
	id<MTLBuffer> BIG, Z, AB, CONV, QH, KH, VH, BETA, DEC, O, ON, ON16;
	id<MTLBuffer> KP, VP, Q8, QS, OP, MP, LP, CS_ROPE;
	id<MTLBuffer> PART[2], TR32[2], TR16[2];
	id<MTLBuffer> kaBuf;
	_Atomic int kaRunning;
	pthread_t kaThread;
} GPUEngine;

static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *dir, NSString *rel) {
	NSData *d = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:rel]];
	if (!d) { fprintf(stderr, "missing %s/%s\n", dir.UTF8String, rel.UTF8String); exit(1); }
	return [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
}

static VQMat loadVQ(id<MTLDevice> dev, NSString *dir, NSDictionary *d) {
	VQMat m;
	m.cout = [d[@"cout"] unsignedIntValue]; m.cin = [d[@"cin"] unsignedIntValue]; m.rank = [d[@"rank"] unsignedIntValue];
	NSData *raw = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:d[@"idx"]]];
	const uint8_t *src = (const uint8_t *)raw.bytes;
	uint32_t ntg = m.cout / 64, nK = m.cin / 64, kb = m.cin / 2;
	m.idx = [dev newBufferWithLength:raw.length options:MTLResourceStorageModeShared];
	uint8_t *dst = (uint8_t *)m.idx.contents;
	for (uint32_t tg = 0; tg < ntg; tg++)
		for (uint32_t ks = 0; ks < nK; ks++)
			for (uint32_t tid = 0; tid < 128; tid++) {
				uint32_t lr = tid & 31u, lq = tid >> 5, rp = tg * 32u + lr;
				memcpy(dst + (((size_t)tg * nK + ks) * 128u + tid) * 8u, src + (size_t)rp * kb + ks * 32u + lq * 8u, 8u);
			}
	m.lut = loadBuf(dev, dir, d[@"lut"]); m.scale = loadBuf(dev, dir, d[@"scale"]);
	m.lra = loadBuf(dev, dir, d[@"lra"]); m.lrb = loadBuf(dev, dir, d[@"lrb"]);
	return m;
}

static I8Mat loadI8(id<MTLDevice> dev, NSString *dir, NSDictionary *d) {
	I8Mat m;
	m.w8 = loadBuf(dev, dir, d[@"w8"]); m.scale = loadBuf(dev, dir, d[@"scale"]);
	m.lra = loadBuf(dev, dir, d[@"lra"]); m.lrb = loadBuf(dev, dir, d[@"lrb"]);
	m.cout = [d[@"cout"] unsignedIntValue]; m.cin = [d[@"cin"] unsignedIntValue]; m.rank = [d[@"rank"] unsignedIntValue];
	return m;
}

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
	NSError *err = nil;
	id<MTLFunction> f = [lib newFunctionWithName:name];
	if (!f) { fprintf(stderr, "missing Metal fn %s\n", name.UTF8String); exit(1); }
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
	if (!p) { fprintf(stderr, "PSO %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String); exit(1); }
	return p;
}

static void initGPU(GPUEngine *G, NSString *gpuDir, NSString *metalPath, uint32_t Tval) {
	*G = (GPUEngine){0};
	G->T = Tval;
	G->dev = MTLCreateSystemDefaultDevice();
	G->q = [G->dev newCommandQueue];
	G->kaQ = [G->dev newCommandQueue];
	NSError *err = nil;
	NSString *rawSrc = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&err];
	NSString *src = [NSString stringWithFormat:@"#define T_VAL %u\n%@", Tval, rawSrc];
	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	opts.languageVersion = MTLLanguageVersion4_1;
	id<MTLLibrary> lib = [G->dev newLibraryWithSource:src options:opts error:&err];
	if (!lib) { fprintf(stderr, "Metal 4.1 compile error (T=%u): %s\n", Tval, err.localizedDescription.UTF8String); exit(1); }

	G->p_rms   = makePSO(G->dev, lib, @"rmsnormT");
	G->p_fwht  = makePSO(G->dev, lib, @"fwht1024_T");
	G->p_vqlr  = makePSO(G->dev, lib, @"vq2x16_mmT_lr");
	G->p_i8lr  = makePSO(G->dev, lib, @"i8_mmT_lr");
	G->p_dsk   = makePSO(G->dev, lib, @"dense_splitkT");
	G->p_skr   = makePSO(G->dev, lib, @"splitk_reduceT");
	G->p_gconv = makePSO(G->dev, lib, @"gdn_convT");
	G->p_gqkv  = makePSO(G->dev, lib, @"gdn_qkvT");
	G->p_ggates= makePSO(G->dev, lib, @"gdn_gatesT");
	G->p_grec  = makePSO(G->dev, lib, @"gdn_recT");
	G->p_gnorm = makePSO(G->dev, lib, @"gdn_normT");
	G->p_aprep = makePSO(G->dev, lib, @"attn_prepT_i8");
	G->p_adec  = makePSO(G->dev, lib, @"dec_attn_r4_tp2_T");
	G->p_acomb = makePSO(G->dev, lib, @"attn_combine_gateT");
	G->p_bw    = makePSO(G->dev, lib, @"gpu_bw_stream");
	G->p_ka    = makePSO(G->dev, lib, @"ka_spin");

	NSData *md = [NSData dataWithContentsOfFile:[gpuDir stringByAppendingPathComponent:@"manifest.json"]];
	NSDictionary *man = [NSJSONSerialization JSONObjectWithData:md options:0 error:&err];
	G->eps = [man[@"eps"] floatValue];
	double theta = [man[@"rope_theta"] doubleValue];
	for (int i = 0; i < 32; i++) G->ropeInv[i] = 1.0 / pow(theta, (2.0 * i) / 64.0);

	NSArray *ls = man[@"layers"];
	for (int i = 0; i < 4; i++) {
		NSDictionary *ld = ls[i];
		GPULayer *L = &G->layers[i];
		L->idx = [ld[@"i"] intValue];
		L->isGDN = [ld[@"kind"] isEqualToString:@"gdn"];
		L->ln1 = loadBuf(G->dev, gpuDir, ld[@"ln1"]);
		L->rot_in = loadBuf(G->dev, gpuDir, ld[@"rot_in"]);
		L->rot_out = loadBuf(G->dev, gpuDir, ld[@"rot_out"]);
		NSDictionary *vq = ld[@"vq"];
		if (L->isGDN) {
			L->qkv = loadVQ(G->dev, gpuDir, vq[@"qkv"]);
			L->z = loadVQ(G->dev, gpuDir, vq[@"z"]);
			L->out_m = loadVQ(G->dev, gpuDir, vq[@"out"]);
			L->ab = loadBuf(G->dev, gpuDir, ld[@"ab"]);
			L->conv_w = loadBuf(G->dev, gpuDir, ld[@"conv_w"]);
			L->neg_a = loadBuf(G->dev, gpuDir, ld[@"neg_a"]);
			L->dt = loadBuf(G->dev, gpuDir, ld[@"dt"]);
			L->normw = loadBuf(G->dev, gpuDir, ld[@"normw"]);
			L->S = [G->dev newBufferWithLength:24 * 128 * 128 * sizeof(float) options:MTLResourceStorageModeShared];
			L->CS = [G->dev newBufferWithLength:3 * 5120 * sizeof(float) options:MTLResourceStorageModeShared];
			memset(L->S.contents, 0, L->S.length); memset(L->CS.contents, 0, L->CS.length);
			size_t bsz = L->qkv.lrb.length;
			L->lrb_in = [G->dev newBufferWithLength:2 * bsz options:MTLResourceStorageModeShared];
			memcpy(L->lrb_in.contents, L->qkv.lrb.contents, bsz);
			memcpy((char *)L->lrb_in.contents + bsz, L->z.lrb.contents, bsz);
			L->lrb_in_rows = 128;
		} else {
			L->q = loadVQ(G->dev, gpuDir, vq[@"q"]);
			L->o = loadVQ(G->dev, gpuDir, vq[@"o"]);
			NSDictionary *i8 = ld[@"i8"];
			L->k = loadI8(G->dev, gpuDir, i8[@"k"]);
			L->v = loadI8(G->dev, gpuDir, i8[@"v"]);
			L->qn = loadBuf(G->dev, gpuDir, ld[@"qn"]);
			L->kn = loadBuf(G->dev, gpuDir, ld[@"kn"]);
			L->K8 = [G->dev newBufferWithLength:(size_t)2 * 256 * LMAX_KV options:MTLResourceStorageModeShared];
			L->KS = [G->dev newBufferWithLength:(size_t)2 * LMAX_KV * 2 options:MTLResourceStorageModeShared];
			L->V8 = [G->dev newBufferWithLength:(size_t)2 * LMAX_KV * 256 options:MTLResourceStorageModeShared];
			L->VS = [G->dev newBufferWithLength:(size_t)2 * LMAX_KV * 2 options:MTLResourceStorageModeShared];
			memset(L->K8.contents, 0, L->K8.length); memset(L->KS.contents, 0, L->KS.length);
			memset(L->V8.contents, 0, L->V8.length); memset(L->VS.contents, 0, L->VS.length);
			size_t bsz = L->q.lrb.length;
			L->lrb_in = [G->dev newBufferWithLength:3 * bsz options:MTLResourceStorageModeShared];
			memcpy(L->lrb_in.contents, L->q.lrb.contents, bsz);
			memcpy((char *)L->lrb_in.contents + bsz, L->k.lrb.contents, bsz);
			memcpy((char *)L->lrb_in.contents + 2 * bsz, L->v.lrb.contents, bsz);
			L->lrb_in_rows = 192;
		}
	}

	uint32_t T = Tval;
	uint32_t qsp = (6 * T) / 16;
	G->X    = [G->dev newBufferWithLength:HID * T * 2 options:MTLResourceStorageModeShared];
	G->R0   = [G->dev newBufferWithLength:HID * T * 2 options:MTLResourceStorageModeShared];
	G->R1   = [G->dev newBufferWithLength:HID * T * 2 options:MTLResourceStorageModeShared];
	G->H32  = [G->dev newBufferWithLength:HID * T * 4 options:MTLResourceStorageModeShared];
	G->H16  = [G->dev newBufferWithLength:HID * T * 2 options:MTLResourceStorageModeShared];
	G->HQ16 = [G->dev newBufferWithLength:HID * T * 2 options:MTLResourceStorageModeShared];
	G->Y32  = [G->dev newBufferWithLength:HID * T * 4 options:MTLResourceStorageModeShared];
	G->Y16  = [G->dev newBufferWithLength:HID * T * 2 options:MTLResourceStorageModeShared];
	G->BIG  = [G->dev newBufferWithLength:6144 * T * 4 options:MTLResourceStorageModeShared];
	G->Z    = [G->dev newBufferWithLength:3072 * T * 4 options:MTLResourceStorageModeShared];
	G->AB   = [G->dev newBufferWithLength:64 * T * 4 options:MTLResourceStorageModeShared];
	G->CONV = [G->dev newBufferWithLength:5120 * T * 4 options:MTLResourceStorageModeShared];
	G->QH   = [G->dev newBufferWithLength:8 * T * 128 * 4 options:MTLResourceStorageModeShared];
	G->KH   = [G->dev newBufferWithLength:8 * T * 128 * 4 options:MTLResourceStorageModeShared];
	G->VH   = [G->dev newBufferWithLength:24 * T * 128 * 4 options:MTLResourceStorageModeShared];
	G->BETA = [G->dev newBufferWithLength:24 * T * 4 options:MTLResourceStorageModeShared];
	G->DEC  = [G->dev newBufferWithLength:24 * T * 4 options:MTLResourceStorageModeShared];
	G->O    = [G->dev newBufferWithLength:24 * T * 128 * 4 options:MTLResourceStorageModeShared];
	G->ON   = [G->dev newBufferWithLength:3072 * T * 4 options:MTLResourceStorageModeShared];
	G->ON16 = [G->dev newBufferWithLength:3072 * T * 2 options:MTLResourceStorageModeShared];
	G->KP   = [G->dev newBufferWithLength:512 * T * 4 options:MTLResourceStorageModeShared];
	G->VP   = [G->dev newBufferWithLength:512 * T * 4 options:MTLResourceStorageModeShared];
	G->Q8   = [G->dev newBufferWithLength:12 * T * 256 options:MTLResourceStorageModePrivate];
	G->QS   = [G->dev newBufferWithLength:12 * T * 4 options:MTLResourceStorageModePrivate];
	uint32_t maxNc = (LMAX_KV + ATTN_CK - 1) / ATTN_CK;
	G->OP   = [G->dev newBufferWithLength:(size_t)2 * maxNc * qsp * 16 * 256 * 4 options:MTLResourceStorageModePrivate];
	G->MP   = [G->dev newBufferWithLength:(size_t)2 * maxNc * qsp * 16 * 4 options:MTLResourceStorageModePrivate];
	G->LP   = [G->dev newBufferWithLength:(size_t)2 * maxNc * qsp * 16 * 4 options:MTLResourceStorageModePrivate];
	G->CS_ROPE = [G->dev newBufferWithLength:T * 64 * 2 * 4 options:MTLResourceStorageModeShared];
	for (int s = 0; s < 2; s++) {
		G->PART[s] = [G->dev newBufferWithLength:32 * 192 * T * 4 options:MTLResourceStorageModeShared];
		G->TR32[s] = [G->dev newBufferWithLength:192 * T * 4 options:MTLResourceStorageModeShared];
		G->TR16[s] = [G->dev newBufferWithLength:192 * T * 2 options:MTLResourceStorageModeShared];
	}
	G->kaBuf = [G->dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
	atomic_store(&G->kaRunning, 0);
}

static void setRope(GPUEngine *G, uint32_t p0) {
	float *p = (float *)G->CS_ROPE.contents;
	for (uint32_t t = 0; t < G->T; t++)
		for (uint32_t d = 0; d < 64; d++) {
			double a = (double)(p0 + t) * G->ropeInv[d % 32];
			p[(t * 64 + d) * 2] = (float)cos(a);
			p[(t * 64 + d) * 2 + 1] = (float)sin(a);
		}
}

static void encDSK1(GPUEngine *G, id<MTLComputeCommandEncoder> e, int slot, id<MTLBuffer> W, id<MTLBuffer> x, uint32_t O, uint32_t K, uint32_t *outSp) {
	uint32_t sp = (K >= 3072) ? 16 : 8;
	while (sp > 1 && (K % (sp * 64) != 0)) sp--;
	uint32_t KS = K / sp;
	[e setComputePipelineState:G->p_dsk];
	[e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:G->PART[slot] offset:0 atIndex:2];
	[e setBytes:&O length:4 atIndex:3]; [e setBytes:&K length:4 atIndex:4]; [e setBytes:&KS length:4 atIndex:5];
	[e dispatchThreadgroups:MTLSizeMake((O + 31) / 32, sp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
	*outSp = sp;
}
static void encDSK2(GPUEngine *G, id<MTLComputeCommandEncoder> e, int slot, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t O, uint32_t sp, uint32_t wf16) {
	uint32_t n = O * G->T;
	[e setComputePipelineState:G->p_skr];
	[e setBuffer:G->PART[slot] offset:0 atIndex:0]; [e setBuffer:y32 offset:0 atIndex:1]; [e setBuffer:y16 ? y16 : y32 offset:0 atIndex:2];
	[e setBytes:&n length:4 atIndex:3]; [e setBytes:&sp length:4 atIndex:4]; [e setBytes:&wf16 length:4 atIndex:5];
	[e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static void encVQLR(GPUEngine *G, id<MTLComputeCommandEncoder> e, VQMat *m, id<MTLBuffer> x, id<MTLBuffer> tr16, NSUInteger trOff, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
	[e setComputePipelineState:G->p_vqlr];
	[e setBuffer:m->idx offset:0 atIndex:0]; [e setBuffer:m->lut offset:0 atIndex:1]; [e setBuffer:m->scale offset:0 atIndex:2];
	[e setBuffer:x offset:0 atIndex:3]; [e setBuffer:m->lra offset:0 atIndex:4]; [e setBuffer:tr16 offset:trOff atIndex:5];
	[e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
	[e setBytes:&m->cout length:4 atIndex:8]; [e setBytes:&m->cin length:4 atIndex:9]; [e setBytes:&wf16 length:4 atIndex:10];
	[e dispatchThreadgroups:MTLSizeMake((m->cout + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encI8LR(GPUEngine *G, id<MTLComputeCommandEncoder> e, I8Mat *m, id<MTLBuffer> x, id<MTLBuffer> tr16, NSUInteger trOff, id<MTLBuffer> y32) {
	[e setComputePipelineState:G->p_i8lr];
	[e setBuffer:m->w8 offset:0 atIndex:0]; [e setBuffer:m->scale offset:0 atIndex:1]; [e setBuffer:x offset:0 atIndex:2];
	[e setBuffer:m->lra offset:0 atIndex:3]; [e setBuffer:tr16 offset:trOff atIndex:4]; [e setBuffer:y32 offset:0 atIndex:5];
	[e setBytes:&m->cout length:4 atIndex:6]; [e setBytes:&m->cin length:4 atIndex:7];
	[e dispatchThreadgroups:MTLSizeMake((m->cout + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static double runGPULayer(GPUEngine *G, int li, uint32_t p0, uint32_t upd, uint32_t addRes, double *gpuUs) {
	GPULayer *L = &G->layers[li];
	uint32_t T = G->T, qsp = (6 * T) / 16;
	if (!L->isGDN) setRope(G, p0);

	uint64_t t0 = mach_absolute_time();
	id<MTLCommandBuffer> cb = [G->q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

	[e setComputePipelineState:G->p_rms];
	[e setBuffer:G->X offset:0 atIndex:0]; [e setBuffer:G->R0 offset:0 atIndex:1]; [e setBuffer:G->R1 offset:0 atIndex:2];
	[e setBuffer:L->ln1 offset:0 atIndex:3]; [e setBuffer:G->H32 offset:0 atIndex:4]; [e setBuffer:G->H16 offset:0 atIndex:5];
	[e setBytes:&addRes length:4 atIndex:6]; [e setBytes:&G->eps length:4 atIndex:7];
	[e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
	[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

	if (L->isGDN) {
		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->H32 offset:0 atIndex:0]; [e setBuffer:L->rot_in offset:0 atIndex:1]; [e setBuffer:G->HQ16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(5, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		uint32_t sp_ab = 0, sp_lrb = 0, sp_out = 0;
		encDSK1(G, e, 1, L->ab, G->H16, 64, HID, &sp_ab);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encDSK1(G, e, 0, L->lrb_in, G->HQ16, L->lrb_in_rows, HID, &sp_lrb);
		encDSK2(G, e, 1, G->AB, nil, 64, sp_ab, 0);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encDSK2(G, e, 0, G->TR32[0], G->TR16[0], L->lrb_in_rows, sp_lrb, 1);
		[e setComputePipelineState:G->p_ggates];
		[e setBuffer:G->AB offset:0 atIndex:0]; [e setBuffer:L->dt offset:0 atIndex:1]; [e setBuffer:L->neg_a offset:0 atIndex:2];
		[e setBuffer:G->BETA offset:0 atIndex:3]; [e setBuffer:G->DEC offset:0 atIndex:4];
		[e dispatchThreads:MTLSizeMake(24, T, 1) threadsPerThreadgroup:MTLSizeMake(24, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encVQLR(G, e, &L->qkv, G->HQ16, G->TR16[0], 0, G->BIG, G->Y16, 0);
		encVQLR(G, e, &L->z, G->HQ16, G->TR16[0], 64 * T * 2, G->Z, G->Y16, 0);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_gconv];
		[e setBuffer:G->BIG offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1]; [e setBuffer:L->conv_w offset:0 atIndex:2];
		[e setBuffer:G->CONV offset:0 atIndex:3]; [e setBytes:&upd length:4 atIndex:4];
		[e dispatchThreads:MTLSizeMake(5120, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_gqkv];
		[e setBuffer:G->CONV offset:0 atIndex:0]; [e setBuffer:G->QH offset:0 atIndex:1]; [e setBuffer:G->KH offset:0 atIndex:2]; [e setBuffer:G->VH offset:0 atIndex:3];
		[e dispatchThreadgroups:MTLSizeMake(40, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_grec];
		[e setBuffer:G->QH offset:0 atIndex:0]; [e setBuffer:G->KH offset:0 atIndex:1]; [e setBuffer:G->VH offset:0 atIndex:2];
		[e setBuffer:G->DEC offset:0 atIndex:3]; [e setBuffer:G->BETA offset:0 atIndex:4]; [e setBuffer:L->S offset:0 atIndex:5];
		[e setBuffer:G->O offset:0 atIndex:6]; [e setBytes:&upd length:4 atIndex:7];
		[e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_gnorm];
		[e setBuffer:G->O offset:0 atIndex:0]; [e setBuffer:G->Z offset:0 atIndex:1]; [e setBuffer:L->normw offset:0 atIndex:2];
		[e setBuffer:G->ON offset:0 atIndex:3]; [e setBytes:&G->eps length:4 atIndex:4];
		[e dispatchThreadgroups:MTLSizeMake(24, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->ON offset:0 atIndex:0]; [e setBuffer:L->rot_out offset:0 atIndex:1]; [e setBuffer:G->ON16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encDSK1(G, e, 0, L->out_m.lrb, G->ON16, L->out_m.rank, L->out_m.cin, &sp_out);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encDSK2(G, e, 0, G->TR32[0], G->TR16[0], L->out_m.rank, sp_out, 1);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encVQLR(G, e, &L->out_m, G->ON16, G->TR16[0], 0, G->Y32, G->Y16, 1);
	} else {
		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->H32 offset:0 atIndex:0]; [e setBuffer:L->rot_in offset:0 atIndex:1]; [e setBuffer:G->HQ16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(5, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		uint32_t sp_lrb = 0, sp_o = 0;
		encDSK1(G, e, 0, L->lrb_in, G->HQ16, L->lrb_in_rows, HID, &sp_lrb);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encDSK2(G, e, 0, G->TR32[0], G->TR16[0], L->lrb_in_rows, sp_lrb, 1);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encVQLR(G, e, &L->q, G->HQ16, G->TR16[0], 0, G->BIG, G->Y16, 0);
		encI8LR(G, e, &L->k, G->HQ16, G->TR16[0], 64 * T * 2, G->KP);
		encI8LR(G, e, &L->v, G->HQ16, G->TR16[0], 128 * T * 2, G->VP);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		uint32_t lmax = LMAX_KV;
		[e setComputePipelineState:G->p_aprep];
		[e setBuffer:G->BIG offset:0 atIndex:0]; [e setBuffer:G->KP offset:0 atIndex:1]; [e setBuffer:G->VP offset:0 atIndex:2];
		[e setBuffer:L->qn offset:0 atIndex:3]; [e setBuffer:L->kn offset:0 atIndex:4]; [e setBuffer:G->CS_ROPE offset:0 atIndex:5];
		[e setBuffer:G->Q8 offset:0 atIndex:6]; [e setBuffer:G->QS offset:0 atIndex:7];
		[e setBuffer:L->K8 offset:0 atIndex:8]; [e setBuffer:L->KS offset:0 atIndex:9];
		[e setBuffer:L->V8 offset:0 atIndex:10]; [e setBuffer:L->VS offset:0 atIndex:11];
		[e setBytes:&p0 length:4 atIndex:12]; [e setBytes:&lmax length:4 atIndex:13]; [e setBytes:&G->eps length:4 atIndex:14];
		[e dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		uint32_t n = p0 + T, nc = (n + ATTN_CK - 1) / ATTN_CK;
		AttnPrm prm = {n, p0, ATTN_CK, nc, LMAX_KV};
		[e setComputePipelineState:G->p_adec];
		[e setBuffer:G->Q8 offset:0 atIndex:0]; [e setBuffer:G->QS offset:0 atIndex:1];
		[e setBuffer:L->K8 offset:0 atIndex:2]; [e setBuffer:L->KS offset:0 atIndex:3];
		[e setBuffer:L->V8 offset:0 atIndex:4]; [e setBuffer:L->VS offset:0 atIndex:5];
		[e setBuffer:G->OP offset:0 atIndex:6]; [e setBuffer:G->MP offset:0 atIndex:7]; [e setBuffer:G->LP offset:0 atIndex:8];
		[e setBytes:&prm length:sizeof prm atIndex:9];
		[e dispatchThreadgroups:MTLSizeMake(nc, qsp, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_acomb];
		[e setBuffer:G->OP offset:0 atIndex:0]; [e setBuffer:G->MP offset:0 atIndex:1]; [e setBuffer:G->LP offset:0 atIndex:2];
		[e setBuffer:G->BIG offset:0 atIndex:3]; [e setBuffer:G->ON offset:0 atIndex:4]; [e setBytes:&prm length:sizeof prm atIndex:5];
		[e dispatchThreads:MTLSizeMake(256, 6 * T, 2) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->ON offset:0 atIndex:0]; [e setBuffer:L->rot_out offset:0 atIndex:1]; [e setBuffer:G->ON16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encDSK1(G, e, 0, L->o.lrb, G->ON16, L->o.rank, L->o.cin, &sp_o);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encDSK2(G, e, 0, G->TR32[0], G->TR16[0], L->o.rank, sp_o, 1);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encVQLR(G, e, &L->o, G->ON16, G->TR16[0], 0, G->Y32, G->Y16, 1);
	}

	[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
	if (cb.error) { fprintf(stderr, "Metal CB err L%d: %s\n", li, cb.error.localizedDescription.UTF8String); exit(1); }
	double wall = us(mach_absolute_time() - t0);
	if (gpuUs) *gpuUs = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
	return wall;
}

static void *kaThreadFn(void *arg) {
	GPUEngine *G = (GPUEngine *)arg;
	@autoreleasepool {
		id<MTLCommandBuffer> prev = nil;
		uint32_t iters = 1820;
		while (atomic_load(&G->kaRunning)) {
			id<MTLCommandBuffer> cb = [G->kaQ commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:G->p_ka];
			[e setBuffer:G->kaBuf offset:0 atIndex:0]; [e setBytes:&iters length:4 atIndex:1];
			for (int k = 0; k < 250; k++) [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			[e endEncoding]; [cb commit];
			if (prev) [prev waitUntilCompleted];
			prev = cb;
		}
		if (prev) [prev waitUntilCompleted];
	}
	return NULL;
}
static void startKA(GPUEngine *G) { atomic_store(&G->kaRunning, 1); pthread_create(&G->kaThread, NULL, kaThreadFn, G); usleep(20000); }
static void stopKA(GPUEngine *G)  { atomic_store(&G->kaRunning, 0); pthread_join(G->kaThread, NULL); }

static void compareF32(const char *tag, const float *got, const float *ref, size_t n, double *outCos) {
	double num = 0, den = 0, dot = 0, ng = 0, nr = 0, mx = 0;
	for (size_t i = 0; i < n; i++) {
		double g = got[i], r = ref[i], d = g - r;
		num += d * d; den += r * r; dot += g * r; ng += g * g; nr += r * r;
		if (fabs(d) > mx) mx = fabs(d);
	}
	double rel = sqrt(num / (den + 1e-30)), cos = dot / (sqrt(ng * nr) + 1e-30);
	printf("  CHECK %-24s rel=%.5f  cos=%.6f  max_abs=%.4f\n", tag, rel, cos, mx);
	fflush(stdout);
	if (outCos) *outCos = cos;
}

static inline void busyWaitUs(double targetUs) {
	uint64_t s = mach_absolute_time();
	while (us(mach_absolute_time() - s) < targetUs) {}
}

// ---- 1. Verify L3 multi-tile INT8 KV at p0=64 (72 tokens total) ----
static int verifyP64(NSString *baseDir, NSString *optDir, NSString *metalPath) {
	printf("=== VERIFY_P64: L3 Full Attention Multi-Tile INT8 KV (64 history + 8 verify = 72 tokens) ===\n");
	GPUEngine g0, g1;
	initGPU(&g0, [baseDir stringByAppendingPathComponent:@"gpu_tp0"], metalPath, 8);
	initGPU(&g1, [baseDir stringByAppendingPathComponent:@"gpu_tp1"], metalPath, 8);
	NSString *r64 = [optDir stringByAppendingPathComponent:@"ref_p64"];
	size_t N = (size_t)HID * 8;
	for (int blk = 0; blk < 9; blk++) {
		NSData *xd = [NSData dataWithContentsOfFile:[r64 stringByAppendingPathComponent:[NSString stringWithFormat:@"x_blk%d.f16", blk]]];
		memcpy(g0.X.contents, xd.bytes, N * 2);
		memcpy(g1.X.contents, xd.bytes, N * 2);
		runGPULayer(&g0, 3, (uint32_t)(blk * 8), 1, 0, NULL);
		runGPULayer(&g1, 3, (uint32_t)(blk * 8), 1, 0, NULL);
	}
	float *got = malloc(N * sizeof(float));
	const __fp16 *m0 = (const __fp16 *)g0.Y16.contents, *m1 = (const __fp16 *)g1.Y16.contents;
	for (size_t k = 0; k < N; k++) got[k] = (float)m0[k] + (float)m1[k];
	NSData *ref = [NSData dataWithContentsOfFile:[r64 stringByAppendingPathComponent:@"mix_delta_L3_p64.f32"]];
	double cos = 0;
	compareF32("L3 p0=64 mix_delta", got, (const float *)ref.bytes, N, &cos);
	free(got);
	printf("VERIFY_P64: %s\n", cos >= 0.995 ? "PASS" : "FAIL");
	fflush(stdout);
	return cos >= 0.995 ? 0 : 1;
}

// ---- 2. Verify T=16 L0..L3 GPU TP0+TP1 vs FP32 ref ----
static int verifyT16(NSString *baseDir, NSString *optDir, NSString *metalPath) {
	printf("\n=== VERIFY_T16: L0..L3 Metal 4.1 T=16 GPU Half-Mixers (TP0+TP1 vs FP32 Ref) ===\n");
	GPUEngine g0, g1;
	initGPU(&g0, [baseDir stringByAppendingPathComponent:@"gpu_tp0"], metalPath, 16);
	initGPU(&g1, [baseDir stringByAppendingPathComponent:@"gpu_tp1"], metalPath, 16);
	NSString *r16 = [optDir stringByAppendingPathComponent:@"ref_T16"];
	size_t N = (size_t)HID * 16;
	__fp16 *x_cur = malloc(N * 2);
	float *got = malloc(N * sizeof(float));
	NSData *x0d = [NSData dataWithContentsOfFile:[r16 stringByAppendingPathComponent:@"x0.f16"]];
	memcpy(x_cur, x0d.bytes, N * 2);
	int fail = 0;
	for (int i = 0; i < 4; i++) {
		memcpy(g0.X.contents, x_cur, N * 2);
		memcpy(g1.X.contents, x_cur, N * 2);
		runGPULayer(&g0, i, 0, 1, 0, NULL);
		runGPULayer(&g1, i, 0, 1, 0, NULL);
		const __fp16 *m0 = (const __fp16 *)g0.Y16.contents, *m1 = (const __fp16 *)g1.Y16.contents;
		for (size_t k = 0; k < N; k++) got[k] = (float)m0[k] + (float)m1[k];
		NSData *rmix = [NSData dataWithContentsOfFile:[r16 stringByAppendingPathComponent:[NSString stringWithFormat:@"mix_delta_L%d.f32", i]]];
		double cos = 0;
		char tag[48]; snprintf(tag, sizeof tag, "L%d T=16 mix_delta", i);
		compareF32(tag, got, (const float *)rmix.bytes, N, &cos);
		if (cos < 0.995) fail = 1;
		// Advance x_cur to exact ref after_layer so we isolate each mixer cleanly
		NSData *rlay = [NSData dataWithContentsOfFile:[r16 stringByAppendingPathComponent:[NSString stringWithFormat:@"after_layer_L%d.f32", i]]];
		const float *rf = (const float *)rlay.bytes;
		for (size_t k = 0; k < N; k++) x_cur[k] = (__fp16)rf[k];
	}
	free(x_cur); free(got);
	printf("VERIFY_T16: %s\n", fail ? "FAIL" : "PASS");
	fflush(stdout);
	return fail;
}

// ---- Helper for parallel ANE thread in ANE||GPU co-execution probe ----
typedef struct {
	CoreAI *cai;
	void *binding;
	double aneUs;
} AneThreadArg;

static void *aneOneShotThread(void *arg) {
	AneThreadArg *a = (AneThreadArg *)arg;
	char err[512] = {0}; double el = 0;
	uint64_t t0 = mach_absolute_time();
	a->cai->run(1, &a->binding, &el, err, sizeof err);
	a->aneUs = us(mach_absolute_time() - t0);
	return NULL;
}

static void benchRot4Ane(const char *tag, CoreAI *cai, AneSet *s, int iters) {
	char err[512] = {0}; double el = 0;
	for (int w = 0; w < 10; w++) for (int i = 0; i < 4; i++) cai->run(1, &s->binding[i], &el, err, sizeof err);
	double *v = malloc(sizeof(double) * iters);
	for (int it = 0; it < iters; it++) {
		uint64_t t0 = mach_absolute_time();
		for (int i = 0; i < 4; i++) cai->run(1, &s->binding[i], &el, err, sizeof err);
		v[it] = us(mach_absolute_time() - t0) / 4.0;
	}
	qsort(v, iters, sizeof(double), cmpd);
	printf("ANE_ROT4 %-26s med %6.1f us/L (p10 %5.1f p90 %5.1f) | 64L=%5.2f ms\n",
	       tag, v[iters / 2], v[iters / 10], v[iters * 9 / 10], v[iters / 2] * 64.0 / 1e3);
	fflush(stdout);
	free(v);
}

static int runBenchOpt(NSString *baseDir, NSString *optDir, NSString *metalPath, const char *dylib, int iters) {
	printf("\n=== BENCH_OPT: Rank0 vs Rank1, Shared T8+T16, ANE||GPU Co-Exec, and Full T=16 Arch 3A (iters=%d) ===\n", iters);
	CoreAI cai;
	if (loadCoreAI(&cai, dylib)) return 1;

	// 1. Load shared T=8 + T=16 (8192ch), Rank 1 (9216ch T=8), and 6144ch (T=8)
	AneSet tp0_t8, tp0_t16, tp1_t8, tp0_6k;
	double lm = 0, wd = 0;
	NSString *pShared = [optDir stringByAppendingPathComponent:@"tp0_ffn_L00-03_T8_T16.aimodel"];
	NSString *pTp1    = [baseDir stringByAppendingPathComponent:@"tp1_ffn_L00-03.aimodel"];
	NSString *p6k     = [optDir stringByAppendingPathComponent:@"tp0_ffn6k_L00-03_T8.aimodel"];

	if (loadAneSet(&cai, &tp0_t8,  NULL, pShared.UTF8String, "ffn_L%d_T8",  &lm, &wd)) return 1;
	printf("LOADED shared T8+T16 (T8 entries):  load %.0f ms | wired_delta %+6.1f MiB | strideC=%lld\n", lm, wd, tp0_t8.inStrideC);
	if (loadAneSet(&cai, &tp0_t16, tp0_t8.model, pShared.UTF8String, "ffn_L%d_T16", &lm, &wd)) return 1;
	printf("LOADED shared T8+T16 (T16 entries): load %.0f ms | wired_delta %+6.1f MiB | strideC=%lld\n", lm, wd, tp0_t16.inStrideC);
	if (loadAneSet(&cai, &tp1_t8,  NULL, pTp1.UTF8String,    "ffn_L%d",     &lm, &wd)) return 1;
	printf("LOADED Rank1 9216ch (T8):           load %.0f ms | wired_delta %+6.1f MiB | strideC=%lld\n", lm, wd, tp1_t8.inStrideC);
	if (loadAneSet(&cai, &tp0_6k,  NULL, p6k.UTF8String,     "ffn_L%d",     &lm, &wd)) return 1;
	printf("LOADED Rank0 6144ch (T8):           load %.0f ms | wired_delta %+6.1f MiB | strideC=%lld\n", lm, wd, tp0_6k.inStrideC);
	fflush(stdout);

	benchRot4Ane("Rank0_8192ch_T8 (shared)",  &cai, &tp0_t8,  iters);
	benchRot4Ane("Rank0_8192ch_T16 (shared)", &cai, &tp0_t16, iters);
	benchRot4Ane("Rank1_9216ch_T8",           &cai, &tp1_t8,  iters);
	benchRot4Ane("Rank0_6144ch_T8",           &cai, &tp0_6k,  iters);

	// 2. Simultaneous ANE || GPU FFN co-execution bandwidth test on M6 fabric
	printf("\n--- Simultaneous ANE || GPU Co-Execution Probe (4 distinct rotating buffers, KA active) ---\n");
	GPUEngine g16;
	initGPU(&g16, [baseDir stringByAppendingPathComponent:@"gpu_tp0"], metalPath, 16);
	// Allocate 4 distinct 22.6 MiB GPU buffers (to prevent SLC reuse across 4L)
	const size_t SZ_2K = 11300000; // ~11.3 MB = 2048ch VQ3 FFN slice
	const size_t SZ_4K = 22600000; // ~22.6 MB = 4096ch VQ3 FFN slice
	id<MTLBuffer> gBuf[4];
	for (int i = 0; i < 4; i++) {
		gBuf[i] = [g16.dev newBufferWithLength:SZ_4K options:MTLResourceStorageModeShared];
		uint32_t *p = (uint32_t *)gBuf[i].contents;
		for (size_t k = 0; k < SZ_4K / 4; k += 16) p[k] = (uint32_t)(k + i);
	}
	id<MTLBuffer> gOut = [g16.dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];

	startKA(&g16);
	size_t sizes[] = {SZ_2K, SZ_4K};
	const char *sNames[] = {"GPU_11.3MB(2Kch)", "GPU_22.6MB(4Kch)"};
	for (int si = 0; si < 2; si++) {
		uint32_t nvec = (uint32_t)(sizes[si] / 16);
		double *vG = malloc(sizeof(double) * iters), *vH = malloc(sizeof(double) * iters);
		// GPU alone (4 rotating buffers)
		for (int it = 0; it < iters; it++) {
			double hw = 0;
			uint64_t t0 = mach_absolute_time();
			for (int i = 0; i < 4; i++) {
				id<MTLCommandBuffer> cb = [g16.q commandBuffer];
				id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
				[e setComputePipelineState:g16.p_bw];
				[e setBuffer:gBuf[i] offset:0 atIndex:0]; [e setBuffer:gOut offset:0 atIndex:1]; [e setBytes:&nvec length:4 atIndex:2];
				[e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
				[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
				hw += (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
			}
			vG[it] = us(mach_absolute_time() - t0) / 4.0;
			vH[it] = hw / 4.0;
		}
		qsort(vG, iters, sizeof(double), cmpd); qsort(vH, iters, sizeof(double), cmpd);
		printf("COEXEC %-22s ALONE: wall %5.1f us/L (hw %5.1f us, %.1f GB/s)\n",
		       sNames[si], vG[iters / 2], vH[iters / 2], (double)sizes[si] / (vH[iters / 2] * 1e3));

		// ANE_6K || GPU simultaneously!
		double *vMax = malloc(sizeof(double) * iters), *vA = malloc(sizeof(double) * iters);
		for (int it = 0; it < iters; it++) {
			double wSum = 0, aSum = 0, gSum = 0;
			for (int i = 0; i < 4; i++) {
				AneThreadArg ta = {&cai, tp0_6k.binding[i], 0};
				pthread_t th;
				uint64_t t0 = mach_absolute_time();
				pthread_create(&th, NULL, aneOneShotThread, &ta);
				uint64_t tg0 = mach_absolute_time();
				id<MTLCommandBuffer> cb = [g16.q commandBuffer];
				id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
				[e setComputePipelineState:g16.p_bw];
				[e setBuffer:gBuf[i] offset:0 atIndex:0]; [e setBuffer:gOut offset:0 atIndex:1]; [e setBytes:&nvec length:4 atIndex:2];
				[e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
				[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
				gSum += us(mach_absolute_time() - tg0);
				pthread_join(th, NULL);
				wSum += us(mach_absolute_time() - t0);
				aSum += ta.aneUs;
			}
			vMax[it] = wSum / 4.0; vA[it] = aSum / 4.0; vG[it] = gSum / 4.0;
		}
		qsort(vMax, iters, sizeof(double), cmpd); qsort(vA, iters, sizeof(double), cmpd); qsort(vG, iters, sizeof(double), cmpd);
		printf("COEXEC ANE_6K || %-16s: wall %5.1f us/L (ANE %5.1f us, GPU %5.1f us)\n",
		       sNames[si], vMax[iters / 2], vA[iters / 2], vG[iters / 2]);
		fflush(stdout);
		free(vG); free(vH); free(vMax); free(vA);
	}

	// 3. Full 4-layer T=16 Arch 3A alternating loop across 8K, 32K, 64K, 96K!
	printf("\n--- Full 4-Layer Real-Weight T=16 Arch 3A (Metal 4.1 T=16 + Shared Core AI T=16 + KA + 2x26us sim RDMA) ---\n");
	// Pre-fill L3 INT8 KV cache
	GPULayer *LA = &g16.layers[3];
	int8_t *k8 = (int8_t *)LA->K8.contents, *v8 = (int8_t *)LA->V8.contents;
	__fp16 *ks = (__fp16 *)LA->KS.contents, *vs = (__fp16 *)LA->VS.contents;
	for (size_t i = 0; i < (size_t)2 * LMAX_KV * 256; i++) {
		k8[i] = (int8_t)((i * 37 + 11) % 121 - 60);
		v8[i] = (int8_t)((i * 53 + 7) % 121 - 60);
	}
	for (size_t i = 0; i < (size_t)2 * LMAX_KV; i++) { ks[i] = (__fp16)0.02f; vs[i] = (__fp16)0.02f; }
	NSData *x16d = [NSData dataWithContentsOfFile:[optDir stringByAppendingPathComponent:@"ref_T16/x0.f16"]];
	memcpy(g16.X.contents, x16d.bytes, (size_t)HID * 16 * 2);

	double *vW = malloc(sizeof(double) * iters), *vH = malloc(sizeof(double) * iters);
	for (int i = 0; i < 3; i++) {
		for (int it = 0; it < iters; it++) { double hw = 0; vW[it] = runGPULayer(&g16, i, 0, 0, 0, &hw); vH[it] = hw; }
		qsort(vW, iters, sizeof(double), cmpd); qsort(vH, iters, sizeof(double), cmpd);
		printf("STANDALONE_T16 GPU_GDN_L%d (KA):            wall %6.1f us | hw %6.1f us\n", i, vW[iters / 2], vH[iters / 2]);
	}
	uint32_t ctxs[] = {8192, 32768, 65536, 98304};
	for (int ci = 0; ci < 4; ci++) {
		uint32_t p0 = ctxs[ci];
		for (int it = 0; it < iters; it++) { double hw = 0; vW[it] = runGPULayer(&g16, 3, p0, 0, 0, &hw); vH[it] = hw; }
		qsort(vW, iters, sizeof(double), cmpd); qsort(vH, iters, sizeof(double), cmpd);
		printf("STANDALONE_T16 GPU_ATTN_L3 (KA, ctx=%5u): wall %6.1f us | hw %6.1f us\n", p0, vW[iters / 2], vH[iters / 2]);
	}
	fflush(stdout);

	double *vGpu4 = malloc(sizeof(double) * iters), *vHw4 = malloc(sizeof(double) * iters), *vAne4 = malloc(sizeof(double) * iters);
	char err[512] = {0}; double el = 0;
	for (int ci = 0; ci < 4; ci++) {
		uint32_t p0 = ctxs[ci];
		for (int w = 0; w < 8; w++)
			for (int i = 0; i < 4; i++) { runGPULayer(&g16, i, p0, 0, 1, NULL); cai.run(1, &tp0_t16.binding[i], &el, err, sizeof err); }
		for (int it = 0; it < iters; it++) {
			double gsum = 0, hwsum = 0, asum = 0;
			uint64_t t0 = mach_absolute_time();
			for (int i = 0; i < 4; i++) {
				double hw = 0;
				gsum += runGPULayer(&g16, i, p0, 0, 1, &hw);
				hwsum += hw;
				busyWaitUs(26.0); // simulated 160 KB RDMA AllReduce (T=16)
				uint64_t ta = mach_absolute_time();
				cai.run(1, &tp0_t16.binding[i], &el, err, sizeof err);
				asum += us(mach_absolute_time() - ta);
				busyWaitUs(26.0);
			}
			vW[it] = us(mach_absolute_time() - t0);
			vGpu4[it] = gsum; vHw4[it] = hwsum; vAne4[it] = asum;
		}
		qsort(vW, iters, sizeof(double), cmpd); qsort(vGpu4, iters, sizeof(double), cmpd);
		qsort(vHw4, iters, sizeof(double), cmpd); qsort(vAne4, iters, sizeof(double), cmpd);
		printf("ARCH3A_T16_4L KA+2x26usRDMA ctx=%5u: 4L=%6.1fus (p10 %6.1f p90 %6.1f) | "
		       "GPU4=%6.1f(hw %5.1f) ANE4=%6.1f | 64L_PROJ=%5.2f ms\n",
		       p0, vW[iters / 2], vW[iters / 10], vW[iters * 9 / 10],
		       vGpu4[iters / 2], vHw4[iters / 2], vAne4[iters / 2], vW[iters / 2] * 16.0 / 1e3);
		fflush(stdout);
	}
	stopKA(&g16);

	free(vW); free(vH); free(vGpu4); free(vHw4); free(vAne4);
	releaseAneSet(&cai, &tp0_t16, NO);
	releaseAneSet(&cai, &tp0_t8, YES);
	releaseAneSet(&cai, &tp1_t8, YES);
	releaseAneSet(&cai, &tp0_6k, YES);
	return 0;
}

int main(int argc, char **argv) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		if (argc >= 4 && !strcmp(argv[1], "--delete-cache")) {
			void *dl = dlopen(argv[2], RTLD_NOW);
			if (!dl) { fprintf(stderr, "dlopen(%s): %s\n", argv[2], dlerror()); return 1; }
			int32_t (*del_fn)(const char *, char *, long) = dlsym(dl, "coreai_delete_entries");
			char err[1024] = {0};
			int32_t rc = del_fn(argv[3], err, sizeof err);
			printf("DELETE_CACHE %s -> rc=%d %s\n", argv[3], rc, rc ? err : "ok");
			return rc;
		}
		if (argc < 5) {
			fprintf(stderr, "usage: %s --verify-p64|--verify-t16|--bench-opt <base_dir> <opt_dir> <tp2_mix_t.metal> [dylib] [iters]\n", argv[0]);
			return 1;
		}
		if (!strcmp(argv[1], "--verify-p64")) return verifyP64(@(argv[2]), @(argv[3]), @(argv[4]));
		if (!strcmp(argv[1], "--verify-t16")) return verifyT16(@(argv[2]), @(argv[3]), @(argv[4]));
		if (!strcmp(argv[1], "--bench-opt") && argc >= 6) {
			int iters = argc >= 7 ? atoi(argv[6]) : 80;
			return runBenchOpt(@(argv[2]), @(argv[3]), @(argv[4]), argv[5], iters);
		}
		return 1;
	}
}
