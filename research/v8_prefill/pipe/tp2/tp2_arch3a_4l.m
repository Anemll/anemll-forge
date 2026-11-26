// Arch 3A TP2 4-Layer Real-Weight Prototype v2 (Qwen3.8-27B V8 L0..L3: 3 GDN + 1 Full Attention).
// Metal 4 INT8 dec_attn_r4 (2 KV heads) + 256-entry byte-pair vq2x16_mm8_lr (fused low-rank A) + Core AI mode 2 bonded half-FFNs.
//
// Build on m6b:
//   xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework Metal -framework IOSurface -lm -o tp2_arch3a_4l tp2_arch3a_4l.m
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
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

static const uint32_t T_TOK = 8;
static const uint32_t HID = 5120;
static const uint32_t LMAX_KV = 98304 + 256; // aligned for SUB=256 tiles at 96K
static const uint32_t ATTN_CK = 2048;

typedef struct { uint32_t n, p0, ck, nc, Lmax; } AttnPrm;

// ---- Core AI C bridge types ----
typedef void *(*cai_model_load_fn)(const char *, int32_t, int32_t, char *, int32_t);
typedef void *(*cai_function_load_fn)(void *, const char *, char *, int32_t);
typedef int32_t (*cai_function_describe_fn)(void *, char *, int32_t);
typedef void *(*cai_buffer_create_fn)(int32_t, int32_t, const int64_t *, const int64_t *, char *, int32_t);
typedef void *(*cai_buffer_address_fn)(void *);
typedef int64_t (*cai_buffer_nbytes_fn)(void *);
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
	cai_buffer_nbytes_fn buf_nbytes;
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
	c->buf_nbytes = dlsym(c->dl, "cai_buffer_nbytes");
	c->bind_create = dlsym(c->dl, "cai_binding_create");
	c->run = dlsym(c->dl, "cai_run");
	c->release = dlsym(c->dl, "cai_release");
	if (!c->model_load || !c->fn_load || !c->buf_create || !c->bind_create || !c->run) {
		fprintf(stderr, "missing Core AI symbols\n"); return 1;
	}
	return 0;
}

typedef struct {
	void *model;
	void *fn[4];
	void *inBuf, *outBuf;
	void *binding[4];
	__fp16 *inPtr, *outPtr;
	int64_t inStrideC, outStrideC;
} AneFFN;

static int loadAneFFN(CoreAI *c, AneFFN *a, const char *aimodelPath) {
	memset(a, 0, sizeof *a);
	char err[4096] = {0};
	uint64_t t0 = mach_absolute_time();
	a->model = c->model_load(aimodelPath, 0 /* ane */, 1, err, sizeof err);
	if (!a->model) { fprintf(stderr, "cai_model_load(%s) failed: %s\n", aimodelPath, err); return 1; }
	for (int i = 0; i < 4; i++) {
		char nm[32];
		snprintf(nm, sizeof nm, "ffn_L%d", i);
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
	if (!a->inBuf || !a->outBuf) { fprintf(stderr, "cai_buffer_create failed: %s\n", err); return 1; }
	a->inPtr = (__fp16 *)c->buf_addr(a->inBuf);
	a->outPtr = (__fp16 *)c->buf_addr(a->outBuf);
	const char *inNm = "x", *outNm = "y";
	for (int i = 0; i < 4; i++) {
		a->binding[i] = c->bind_create(a->fn[i], 1, &inNm, &a->inBuf, 1, &outNm, &a->outBuf, 0, NULL, NULL, err, sizeof err);
		if (!a->binding[i]) { fprintf(stderr, "cai_binding_create(L%d) failed: %s\n", i, err); return 1; }
	}
	printf("Loaded Core AI %s in %.0f ms (inStrideC=%lld outStrideC=%lld)\n",
	       aimodelPath, us(mach_absolute_time() - t0) / 1e3, a->inStrideC, a->outStrideC);
	fflush(stdout);
	return 0;
}

static void writeAneInput(AneFFN *a, const __fp16 *src) {
	if (a->inStrideC == T_TOK) memcpy(a->inPtr, src, (size_t)HID * T_TOK * sizeof(__fp16));
	else for (uint32_t c = 0; c < HID; c++) memcpy(a->inPtr + c * a->inStrideC, src + c * T_TOK, T_TOK * sizeof(__fp16));
}

static void readAneOutput(AneFFN *a, __fp16 *dst) {
	if (a->outStrideC == T_TOK) memcpy(dst, a->outPtr, (size_t)HID * T_TOK * sizeof(__fp16));
	else for (uint32_t c = 0; c < HID; c++) memcpy(dst + c * T_TOK, a->outPtr + c * a->outStrideC, T_TOK * sizeof(__fp16));
}

// ---- Metal 4 GPU Half-Mixer Engine ----
typedef struct {
	id<MTLBuffer> idx, lut, scale, lra, lrb;
	uint32_t cout, cin, rank;
} VQMat;

typedef struct {
	id<MTLBuffer> w8, scale, lra, lrb;
	uint32_t cout, cin, rank;
} I8Mat;

typedef struct {
	int idx;
	BOOL isGDN;
	id<MTLBuffer> ln1, rot_in, rot_out;
	VQMat qkv, z, out_m;
	id<MTLBuffer> ab, conv_w, neg_a, dt, normw;
	id<MTLBuffer> S, CS;
	VQMat q, o;
	I8Mat k, v;
	id<MTLBuffer> qn, kn;
	id<MTLBuffer> K8, KS, V8, VS;
	// Merged low-rank B buffers (GDN: qkv+z = 128x5120; Attn: q+k+v = 192x5120)
	id<MTLBuffer> lrb_in;
	uint32_t lrb_in_rows;
} GPULayer;

typedef struct {
	id<MTLDevice> dev;
	id<MTLCommandQueue> q;
	id<MTLCommandQueue> kaQ;
	id<MTLComputePipelineState> p_rms, p_fwht, p_vqlr, p_i8lr, p_dsk, p_skr;
	id<MTLComputePipelineState> p_gconv, p_gqkv, p_ggates, p_grec, p_gnorm;
	id<MTLComputePipelineState> p_aprep, p_adec, p_acomb, p_ka;
	float eps;
	double ropeTheta;
	double ropeInv[32];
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
	if (!d) { fprintf(stderr, "missing file %s/%s\n", dir.UTF8String, rel.UTF8String); exit(1); }
	return [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
}

static VQMat loadVQ(id<MTLDevice> dev, NSString *dir, NSDictionary *d) {
	VQMat m;
	m.cout = [d[@"cout"] unsignedIntValue];
	m.cin = [d[@"cin"] unsignedIntValue];
	m.rank = [d[@"rank"] unsignedIntValue];
	// Repack idx4 [cout/2, cin/2] -> tiled [cout/64][cin/64][128] of uint2 (8B) for 100% coalesced GPU loads
	NSData *raw = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:d[@"idx"]]];
	if (!raw) { fprintf(stderr, "missing %s\n", [d[@"idx"] UTF8String]); exit(1); }
	const uint8_t *src = (const uint8_t *)raw.bytes;
	uint32_t ntg = m.cout / 64, nK = m.cin / 64, kb = m.cin / 2;
	m.idx = [dev newBufferWithLength:raw.length options:MTLResourceStorageModeShared];
	uint8_t *dst = (uint8_t *)m.idx.contents;
	for (uint32_t tg = 0; tg < ntg; tg++) {
		for (uint32_t ks = 0; ks < nK; ks++) {
			for (uint32_t tid = 0; tid < 128; tid++) {
				uint32_t lr = tid & 31u, lq = tid >> 5;
				uint32_t rp = tg * 32u + lr;
				memcpy(dst + (((size_t)tg * nK + ks) * 128u + tid) * 8u,
				       src + (size_t)rp * kb + ks * 32u + lq * 8u, 8u);
			}
		}
	}
	m.lut = loadBuf(dev, dir, d[@"lut"]);
	m.scale = loadBuf(dev, dir, d[@"scale"]);
	m.lra = loadBuf(dev, dir, d[@"lra"]);
	m.lrb = loadBuf(dev, dir, d[@"lrb"]);
	return m;
}

static I8Mat loadI8(id<MTLDevice> dev, NSString *dir, NSDictionary *d) {
	I8Mat m;
	m.w8 = loadBuf(dev, dir, d[@"w8"]);
	m.scale = loadBuf(dev, dir, d[@"scale"]);
	m.lra = loadBuf(dev, dir, d[@"lra"]);
	m.lrb = loadBuf(dev, dir, d[@"lrb"]);
	m.cout = [d[@"cout"] unsignedIntValue];
	m.cin = [d[@"cin"] unsignedIntValue];
	m.rank = [d[@"rank"] unsignedIntValue];
	return m;
}

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
	NSError *err = nil;
	id<MTLFunction> f = [lib newFunctionWithName:name];
	if (!f) { fprintf(stderr, "missing Metal fn %s\n", name.UTF8String); exit(1); }
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
	if (!p) { fprintf(stderr, "PSO %s failed: %s\n", name.UTF8String, err.localizedDescription.UTF8String); exit(1); }
	return p;
}

static void initGPU(GPUEngine *G, NSString *gpuDir, NSString *metalPath) {
	*G = (GPUEngine){0};
	G->dev = MTLCreateSystemDefaultDevice();
	G->q = [G->dev newCommandQueue];
	G->kaQ = [G->dev newCommandQueue];
	NSError *err = nil;
	NSString *src = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&err];
	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	opts.languageVersion = MTLLanguageVersion4_1;
	id<MTLLibrary> lib = [G->dev newLibraryWithSource:src options:opts error:&err];
	if (!lib) { fprintf(stderr, "Metal 4.1 compile error: %s\n", err.localizedDescription.UTF8String); exit(1); }

	G->p_rms   = makePSO(G->dev, lib, @"rmsnorm8");
	G->p_fwht  = makePSO(G->dev, lib, @"fwht1024_8");
	G->p_vqlr  = makePSO(G->dev, lib, @"vq2x16_mm8_lr");
	G->p_i8lr  = makePSO(G->dev, lib, @"i8_mm8_lr");
	G->p_dsk   = makePSO(G->dev, lib, @"dense_splitk8");
	G->p_skr   = makePSO(G->dev, lib, @"splitk_reduce8");
	G->p_gconv = makePSO(G->dev, lib, @"gdn_conv8");
	G->p_gqkv  = makePSO(G->dev, lib, @"gdn_qkv8");
	G->p_ggates= makePSO(G->dev, lib, @"gdn_gates8");
	G->p_grec  = makePSO(G->dev, lib, @"gdn_rec8");
	G->p_gnorm = makePSO(G->dev, lib, @"gdn_norm8");
	G->p_aprep = makePSO(G->dev, lib, @"attn_prep8_i8");
	G->p_adec  = makePSO(G->dev, lib, @"dec_attn_r4_tp2");
	G->p_acomb = makePSO(G->dev, lib, @"attn_combine_gate8");
	G->p_ka    = makePSO(G->dev, lib, @"ka_spin");

	NSData *md = [NSData dataWithContentsOfFile:[gpuDir stringByAppendingPathComponent:@"manifest.json"]];
	NSDictionary *man = [NSJSONSerialization JSONObjectWithData:md options:0 error:&err];
	G->eps = [man[@"eps"] floatValue];
	G->ropeTheta = [man[@"rope_theta"] doubleValue];
	for (int i = 0; i < 32; i++) G->ropeInv[i] = 1.0 / pow(G->ropeTheta, (2.0 * i) / 64.0);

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
			memset(L->S.contents, 0, L->S.length);
			memset(L->CS.contents, 0, L->CS.length);
			// Merge lrb_qkv (64x5120) + lrb_z (64x5120) into one 128x5120 buffer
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
			memset(L->K8.contents, 0, L->K8.length);
			memset(L->KS.contents, 0, L->KS.length);
			memset(L->V8.contents, 0, L->V8.length);
			memset(L->VS.contents, 0, L->VS.length);
			// Merge lrb_q + lrb_k + lrb_v = 192x5120
			size_t bsz = L->q.lrb.length;
			L->lrb_in = [G->dev newBufferWithLength:3 * bsz options:MTLResourceStorageModeShared];
			memcpy(L->lrb_in.contents, L->q.lrb.contents, bsz);
			memcpy((char *)L->lrb_in.contents + bsz, L->k.lrb.contents, bsz);
			memcpy((char *)L->lrb_in.contents + 2 * bsz, L->v.lrb.contents, bsz);
			L->lrb_in_rows = 192;
		}
	}

	G->X    = [G->dev newBufferWithLength:HID * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->R0   = [G->dev newBufferWithLength:HID * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->R1   = [G->dev newBufferWithLength:HID * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->H32  = [G->dev newBufferWithLength:HID * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->H16  = [G->dev newBufferWithLength:HID * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->HQ16 = [G->dev newBufferWithLength:HID * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->Y32  = [G->dev newBufferWithLength:HID * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->Y16  = [G->dev newBufferWithLength:HID * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->BIG  = [G->dev newBufferWithLength:6144 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->Z    = [G->dev newBufferWithLength:3072 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->AB   = [G->dev newBufferWithLength:64 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->CONV = [G->dev newBufferWithLength:5120 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->QH   = [G->dev newBufferWithLength:8 * T_TOK * 128 * 4 options:MTLResourceStorageModeShared];
	G->KH   = [G->dev newBufferWithLength:8 * T_TOK * 128 * 4 options:MTLResourceStorageModeShared];
	G->VH   = [G->dev newBufferWithLength:24 * T_TOK * 128 * 4 options:MTLResourceStorageModeShared];
	G->BETA = [G->dev newBufferWithLength:24 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->DEC  = [G->dev newBufferWithLength:24 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->O    = [G->dev newBufferWithLength:24 * T_TOK * 128 * 4 options:MTLResourceStorageModeShared];
	G->ON   = [G->dev newBufferWithLength:3072 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->ON16 = [G->dev newBufferWithLength:3072 * T_TOK * 2 options:MTLResourceStorageModeShared];
	G->KP   = [G->dev newBufferWithLength:512 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->VP   = [G->dev newBufferWithLength:512 * T_TOK * 4 options:MTLResourceStorageModeShared];
	G->Q8   = [G->dev newBufferWithLength:12 * T_TOK * 256 options:MTLResourceStorageModePrivate];
	G->QS   = [G->dev newBufferWithLength:12 * T_TOK * 4 options:MTLResourceStorageModePrivate];
	uint32_t maxNc = (LMAX_KV + ATTN_CK - 1) / ATTN_CK;
	G->OP   = [G->dev newBufferWithLength:(size_t)2 * maxNc * 3 * 16 * 256 * 4 options:MTLResourceStorageModePrivate];
	G->MP   = [G->dev newBufferWithLength:(size_t)2 * maxNc * 3 * 16 * 4 options:MTLResourceStorageModePrivate];
	G->LP   = [G->dev newBufferWithLength:(size_t)2 * maxNc * 3 * 16 * 4 options:MTLResourceStorageModePrivate];
	G->CS_ROPE = [G->dev newBufferWithLength:T_TOK * 64 * 2 * 4 options:MTLResourceStorageModeShared];
	for (int s = 0; s < 2; s++) {
		G->PART[s] = [G->dev newBufferWithLength:32 * 192 * T_TOK * 4 options:MTLResourceStorageModeShared];
		G->TR32[s] = [G->dev newBufferWithLength:192 * T_TOK * 4 options:MTLResourceStorageModeShared];
		G->TR16[s] = [G->dev newBufferWithLength:192 * T_TOK * 2 options:MTLResourceStorageModeShared];
	}
	G->kaBuf = [G->dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
	atomic_store(&G->kaRunning, 0);
}

static void setRope(GPUEngine *G, uint32_t p0) {
	float *p = (float *)G->CS_ROPE.contents;
	for (uint32_t t = 0; t < T_TOK; t++) {
		for (uint32_t d = 0; d < 64; d++) {
			double a = (double)(p0 + t) * G->ropeInv[d % 32];
			p[(t * 64 + d) * 2] = (float)cos(a);
			p[(t * 64 + d) * 2 + 1] = (float)sin(a);
		}
	}
}

static void encDenseSplitK_p1(GPUEngine *G, id<MTLComputeCommandEncoder> e, int slot, id<MTLBuffer> W, id<MTLBuffer> x,
                              uint32_t O, uint32_t K, uint32_t *outSplits) {
	uint32_t splits = (K >= 3072) ? 16 : 8;
	while (splits > 1 && (K % (splits * 64) != 0)) splits--;
	uint32_t KS = K / splits;
	[e setComputePipelineState:G->p_dsk];
	[e setBuffer:W offset:0 atIndex:0];
	[e setBuffer:x offset:0 atIndex:1];
	[e setBuffer:G->PART[slot] offset:0 atIndex:2];
	[e setBytes:&O length:4 atIndex:3];
	[e setBytes:&K length:4 atIndex:4];
	[e setBytes:&KS length:4 atIndex:5];
	[e dispatchThreadgroups:MTLSizeMake((O + 31) / 32, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
	*outSplits = splits;
}

static void encDenseSplitK_p2(GPUEngine *G, id<MTLComputeCommandEncoder> e, int slot, id<MTLBuffer> y32, id<MTLBuffer> y16,
                              uint32_t O, uint32_t splits, uint32_t writeF16) {
	uint32_t n = O * T_TOK;
	[e setComputePipelineState:G->p_skr];
	[e setBuffer:G->PART[slot] offset:0 atIndex:0];
	[e setBuffer:y32 offset:0 atIndex:1];
	[e setBuffer:y16 ? y16 : y32 offset:0 atIndex:2];
	[e setBytes:&n length:4 atIndex:3];
	[e setBytes:&splits length:4 atIndex:4];
	[e setBytes:&writeF16 length:4 atIndex:5];
	[e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encVQLR(GPUEngine *G, id<MTLComputeCommandEncoder> e, VQMat *m, id<MTLBuffer> x,
                    id<MTLBuffer> tr16, NSUInteger trOff, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t writeF16) {
	[e setComputePipelineState:G->p_vqlr];
	[e setBuffer:m->idx offset:0 atIndex:0];
	[e setBuffer:m->lut offset:0 atIndex:1];
	[e setBuffer:m->scale offset:0 atIndex:2];
	[e setBuffer:x offset:0 atIndex:3];
	[e setBuffer:m->lra offset:0 atIndex:4];
	[e setBuffer:tr16 offset:trOff atIndex:5];
	[e setBuffer:y32 offset:0 atIndex:6];
	[e setBuffer:y16 offset:0 atIndex:7];
	[e setBytes:&m->cout length:4 atIndex:8];
	[e setBytes:&m->cin length:4 atIndex:9];
	[e setBytes:&writeF16 length:4 atIndex:10];
	[e dispatchThreadgroups:MTLSizeMake((m->cout + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encI8LR(GPUEngine *G, id<MTLComputeCommandEncoder> e, I8Mat *m, id<MTLBuffer> x,
                    id<MTLBuffer> tr16, NSUInteger trOff, id<MTLBuffer> y32) {
	[e setComputePipelineState:G->p_i8lr];
	[e setBuffer:m->w8 offset:0 atIndex:0];
	[e setBuffer:m->scale offset:0 atIndex:1];
	[e setBuffer:x offset:0 atIndex:2];
	[e setBuffer:m->lra offset:0 atIndex:3];
	[e setBuffer:tr16 offset:trOff atIndex:4];
	[e setBuffer:y32 offset:0 atIndex:5];
	[e setBytes:&m->cout length:4 atIndex:6];
	[e setBytes:&m->cin length:4 atIndex:7];
	[e dispatchThreadgroups:MTLSizeMake((m->cout + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static double runGPULayer(GPUEngine *G, int li, uint32_t p0, uint32_t updateState, uint32_t addRes, double *gpuUs) {
	GPULayer *L = &G->layers[li];
	if (!L->isGDN) setRope(G, p0);

	uint64_t t0 = mach_absolute_time();
	id<MTLCommandBuffer> cb = [G->q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

	// Stage 1: RMSNorm (+ optional fused 3-way residual add)
	[e setComputePipelineState:G->p_rms];
	[e setBuffer:G->X offset:0 atIndex:0];
	[e setBuffer:G->R0 offset:0 atIndex:1];
	[e setBuffer:G->R1 offset:0 atIndex:2];
	[e setBuffer:L->ln1 offset:0 atIndex:3];
	[e setBuffer:G->H32 offset:0 atIndex:4];
	[e setBuffer:G->H16 offset:0 atIndex:5];
	[e setBytes:&addRes length:4 atIndex:6];
	[e setBytes:&G->eps length:4 atIndex:7];
	[e dispatchThreadgroups:MTLSizeMake(T_TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
	[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

	if (L->isGDN) {
		// Stage 2: fwht_in + ab_splitk concurrently
		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->H32 offset:0 atIndex:0];
		[e setBuffer:L->rot_in offset:0 atIndex:1];
		[e setBuffer:G->HQ16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(5, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

		uint32_t sp_ab = 0, sp_lrb = 0, sp_out = 0;
		encDenseSplitK_p1(G, e, 1, L->ab, G->H16, 64, HID, &sp_ab);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// Stage 3: merged lrb_qkv+z (128x5120) + ab_reduce concurrently
		encDenseSplitK_p1(G, e, 0, L->lrb_in, G->HQ16, L->lrb_in_rows, HID, &sp_lrb);
		encDenseSplitK_p2(G, e, 1, G->AB, nil, 64, sp_ab, 0);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// Stage 4: reduce lrb_qkv+z -> TR16[0] + gdn_gates concurrently
		encDenseSplitK_p2(G, e, 0, G->TR32[0], G->TR16[0], L->lrb_in_rows, sp_lrb, 1);
		[e setComputePipelineState:G->p_ggates];
		[e setBuffer:G->AB offset:0 atIndex:0];
		[e setBuffer:L->dt offset:0 atIndex:1];
		[e setBuffer:L->neg_a offset:0 atIndex:2];
		[e setBuffer:G->BETA offset:0 atIndex:3];
		[e setBuffer:G->DEC offset:0 atIndex:4];
		[e dispatchThreads:MTLSizeMake(24, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(24, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// Stage 5: qkv (fused lr_a) + z (fused lr_a) concurrently!
		encVQLR(G, e, &L->qkv, G->HQ16, G->TR16[0], 0, G->BIG, G->Y16, 0);
		encVQLR(G, e, &L->z, G->HQ16, G->TR16[0], 64 * T_TOK * 2, G->Z, G->Y16, 0);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// Stage 6: GDN core (conv -> qkv -> rec -> norm -> fwht_out)
		[e setComputePipelineState:G->p_gconv];
		[e setBuffer:G->BIG offset:0 atIndex:0];
		[e setBuffer:L->CS offset:0 atIndex:1];
		[e setBuffer:L->conv_w offset:0 atIndex:2];
		[e setBuffer:G->CONV offset:0 atIndex:3];
		[e setBytes:&updateState length:4 atIndex:4];
		[e dispatchThreads:MTLSizeMake(5120, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_gqkv];
		[e setBuffer:G->CONV offset:0 atIndex:0];
		[e setBuffer:G->QH offset:0 atIndex:1];
		[e setBuffer:G->KH offset:0 atIndex:2];
		[e setBuffer:G->VH offset:0 atIndex:3];
		[e dispatchThreadgroups:MTLSizeMake(40, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_grec];
		[e setBuffer:G->QH offset:0 atIndex:0];
		[e setBuffer:G->KH offset:0 atIndex:1];
		[e setBuffer:G->VH offset:0 atIndex:2];
		[e setBuffer:G->DEC offset:0 atIndex:3];
		[e setBuffer:G->BETA offset:0 atIndex:4];
		[e setBuffer:L->S offset:0 atIndex:5];
		[e setBuffer:G->O offset:0 atIndex:6];
		[e setBytes:&updateState length:4 atIndex:7];
		[e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_gnorm];
		[e setBuffer:G->O offset:0 atIndex:0];
		[e setBuffer:G->Z offset:0 atIndex:1];
		[e setBuffer:L->normw offset:0 atIndex:2];
		[e setBuffer:G->ON offset:0 atIndex:3];
		[e setBytes:&G->eps length:4 atIndex:4];
		[e dispatchThreadgroups:MTLSizeMake(24, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->ON offset:0 atIndex:0];
		[e setBuffer:L->rot_out offset:0 atIndex:1];
		[e setBuffer:G->ON16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(3, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// Stage 7: lrb_out -> vq2x16_mm8_lr(out) writing Y16 directly!
		encDenseSplitK_p1(G, e, 0, L->out_m.lrb, G->ON16, L->out_m.rank, L->out_m.cin, &sp_out);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encDenseSplitK_p2(G, e, 0, G->TR32[0], G->TR16[0], L->out_m.rank, sp_out, 1);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encVQLR(G, e, &L->out_m, G->ON16, G->TR16[0], 0, G->Y32, G->Y16, 1);
	} else {
		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->H32 offset:0 atIndex:0];
		[e setBuffer:L->rot_in offset:0 atIndex:1];
		[e setBuffer:G->HQ16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(5, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// Merged lrb_q + lrb_k + lrb_v (192x5120)
		uint32_t sp_lrb = 0, sp_o = 0;
		encDenseSplitK_p1(G, e, 0, L->lrb_in, G->HQ16, L->lrb_in_rows, HID, &sp_lrb);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encDenseSplitK_p2(G, e, 0, G->TR32[0], G->TR16[0], L->lrb_in_rows, sp_lrb, 1);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		// q + k + v (all with fused lr_a) concurrently!
		encVQLR(G, e, &L->q, G->HQ16, G->TR16[0], 0, G->BIG, G->Y16, 0);
		encI8LR(G, e, &L->k, G->HQ16, G->TR16[0], 64 * T_TOK * 2, G->KP);
		encI8LR(G, e, &L->v, G->HQ16, G->TR16[0], 128 * T_TOK * 2, G->VP);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		uint32_t lmax = LMAX_KV;
		[e setComputePipelineState:G->p_aprep];
		[e setBuffer:G->BIG offset:0 atIndex:0];
		[e setBuffer:G->KP offset:0 atIndex:1];
		[e setBuffer:G->VP offset:0 atIndex:2];
		[e setBuffer:L->qn offset:0 atIndex:3];
		[e setBuffer:L->kn offset:0 atIndex:4];
		[e setBuffer:G->CS_ROPE offset:0 atIndex:5];
		[e setBuffer:G->Q8 offset:0 atIndex:6];
		[e setBuffer:G->QS offset:0 atIndex:7];
		[e setBuffer:L->K8 offset:0 atIndex:8];
		[e setBuffer:L->KS offset:0 atIndex:9];
		[e setBuffer:L->V8 offset:0 atIndex:10];
		[e setBuffer:L->VS offset:0 atIndex:11];
		[e setBytes:&p0 length:4 atIndex:12];
		[e setBytes:&lmax length:4 atIndex:13];
		[e setBytes:&G->eps length:4 atIndex:14];
		[e dispatchThreadgroups:MTLSizeMake(16, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		uint32_t n = p0 + T_TOK;
		uint32_t nc = (n + ATTN_CK - 1) / ATTN_CK;
		AttnPrm prm = {n, p0, ATTN_CK, nc, LMAX_KV};
		[e setComputePipelineState:G->p_adec];
		[e setBuffer:G->Q8 offset:0 atIndex:0];
		[e setBuffer:G->QS offset:0 atIndex:1];
		[e setBuffer:L->K8 offset:0 atIndex:2];
		[e setBuffer:L->KS offset:0 atIndex:3];
		[e setBuffer:L->V8 offset:0 atIndex:4];
		[e setBuffer:L->VS offset:0 atIndex:5];
		[e setBuffer:G->OP offset:0 atIndex:6];
		[e setBuffer:G->MP offset:0 atIndex:7];
		[e setBuffer:G->LP offset:0 atIndex:8];
		[e setBytes:&prm length:sizeof prm atIndex:9];
		[e dispatchThreadgroups:MTLSizeMake(nc, 3, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_acomb];
		[e setBuffer:G->OP offset:0 atIndex:0];
		[e setBuffer:G->MP offset:0 atIndex:1];
		[e setBuffer:G->LP offset:0 atIndex:2];
		[e setBuffer:G->BIG offset:0 atIndex:3];
		[e setBuffer:G->ON offset:0 atIndex:4];
		[e setBytes:&prm length:sizeof prm atIndex:5];
		[e dispatchThreads:MTLSizeMake(256, 48, 2) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		[e setComputePipelineState:G->p_fwht];
		[e setBuffer:G->ON offset:0 atIndex:0];
		[e setBuffer:L->rot_out offset:0 atIndex:1];
		[e setBuffer:G->ON16 offset:0 atIndex:2];
		[e dispatchThreadgroups:MTLSizeMake(3, T_TOK, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];

		encDenseSplitK_p1(G, e, 0, L->o.lrb, G->ON16, L->o.rank, L->o.cin, &sp_o);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encDenseSplitK_p2(G, e, 0, G->TR32[0], G->TR16[0], L->o.rank, sp_o, 1);
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		encVQLR(G, e, &L->o, G->ON16, G->TR16[0], 0, G->Y32, G->Y16, 1);
	}

	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.error) { fprintf(stderr, "Metal CB error L%d: %s\n", li, cb.error.localizedDescription.UTF8String); exit(1); }
	double wall = us(mach_absolute_time() - t0);
	if (gpuUs) *gpuUs = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
	return wall;
}

static void *kaThreadFn(void *arg) {
	GPUEngine *G = (GPUEngine *)arg;
	@autoreleasepool {
		id<MTLCommandBuffer> prev = nil;
		uint32_t iters = 1820; // ~20 us at 1735 MHz
		while (atomic_load(&G->kaRunning)) {
			id<MTLCommandBuffer> cb = [G->kaQ commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:G->p_ka];
			[e setBuffer:G->kaBuf offset:0 atIndex:0];
			[e setBytes:&iters length:4 atIndex:1];
			for (int k = 0; k < 250; k++) {
				[e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			}
			[e endEncoding];
			[cb commit];
			if (prev) [prev waitUntilCompleted];
			prev = cb;
		}
		if (prev) [prev waitUntilCompleted];
	}
	return NULL;
}

static void startKeepAlive(GPUEngine *G) {
	atomic_store(&G->kaRunning, 1);
	pthread_create(&G->kaThread, NULL, kaThreadFn, G);
	usleep(20000);
}

static void stopKeepAlive(GPUEngine *G) {
	atomic_store(&G->kaRunning, 0);
	pthread_join(G->kaThread, NULL);
}

static void compareF32(const char *tag, const float *got, const float *ref, size_t n, double *outRel, double *outCos) {
	double num = 0, den = 0, dot = 0, ng = 0, nr = 0, mx = 0;
	for (size_t i = 0; i < n; i++) {
		double g = got[i], r = ref[i], d = g - r;
		num += d * d; den += r * r;
		dot += g * r; ng += g * g; nr += r * r;
		if (fabs(d) > mx) mx = fabs(d);
	}
	double rel = sqrt(num / (den + 1e-30));
	double cos = dot / (sqrt(ng * nr) + 1e-30);
	printf("  CHECK %-20s rel=%.5f  cos=%.6f  max_abs=%.4f\n", tag, rel, cos, mx);
	fflush(stdout);
	if (outRel) *outRel = rel;
	if (outCos) *outCos = cos;
}

static int runVerify(NSString *expDir, NSString *metalPath, const char *dylib) {
	printf("=== VERIFY v2 4-Layer Real-Weight Arch 3A TP2 (Rank 0 + Rank 1 vs FP32 Ref) ===\n");
	CoreAI cai;
	if (loadCoreAI(&cai, dylib)) return 1;
	AneFFN ffn0, ffn1;
	if (loadAneFFN(&cai, &ffn0, [expDir stringByAppendingPathComponent:@"tp0_ffn_L00-03.aimodel"].UTF8String)) return 1;
	if (loadAneFFN(&cai, &ffn1, [expDir stringByAppendingPathComponent:@"tp1_ffn_L00-03.aimodel"].UTF8String)) return 1;

	GPUEngine g0, g1;
	initGPU(&g0, [expDir stringByAppendingPathComponent:@"gpu_tp0"], metalPath);
	initGPU(&g1, [expDir stringByAppendingPathComponent:@"gpu_tp1"], metalPath);

	NSString *refDir = [expDir stringByAppendingPathComponent:@"ref"];
	NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0.f16"]];
	size_t N = (size_t)HID * T_TOK;
	__fp16 *x_cur = malloc(N * sizeof(__fp16));
	__fp16 *y0_h = malloc(N * sizeof(__fp16)), *y1_h = malloc(N * sizeof(__fp16));
	float *mix_got = malloc(N * sizeof(float)), *mid_got = malloc(N * sizeof(float));
	float *ffn_got = malloc(N * sizeof(float)), *out_got = malloc(N * sizeof(float));
	memcpy(x_cur, x0d.bytes, N * sizeof(__fp16));

	int failed = 0;
	for (int i = 0; i < 4; i++) {
		printf("--- Layer %d (%s) ---\n", i, g0.layers[i].isGDN ? "GDN" : "Full Attention");
		memcpy(g0.X.contents, x_cur, N * sizeof(__fp16));
		memcpy(g1.X.contents, x_cur, N * sizeof(__fp16));
		double hw0 = 0, hw1 = 0;
		double w0 = runGPULayer(&g0, i, 0, 1, 0, &hw0);
		double w1 = runGPULayer(&g1, i, 0, 1, 0, &hw1);

		const __fp16 *m0 = (const __fp16 *)g0.Y16.contents;
		const __fp16 *m1 = (const __fp16 *)g1.Y16.contents;
		for (size_t k = 0; k < N; k++) {
			float d = (float)m0[k] + (float)m1[k];
			mix_got[k] = d;
			float xm = (float)x_cur[k] + d;
			mid_got[k] = xm;
			x_cur[k] = (__fp16)xm;
		}
		NSData *rmix = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:[NSString stringWithFormat:@"mix_delta_L%d.f32", i]]];
		NSData *ramid = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:[NSString stringWithFormat:@"after_mix_L%d.f32", i]]];
		double rel = 0, cos = 0;
		compareF32("mix_delta (TP0+TP1)", mix_got, (const float *)rmix.bytes, N, &rel, &cos);
		if (cos < 0.995) failed = 1;
		compareF32("after_mix", mid_got, (const float *)ramid.bytes, N, &rel, &cos);
		if (cos < 0.995) failed = 1;

		writeAneInput(&ffn0, x_cur);
		writeAneInput(&ffn1, x_cur);
		char err[1024] = {0};
		double el0 = 0, el1 = 0;
		if (cai.run(1, &ffn0.binding[i], &el0, err, sizeof err) != 0) { fprintf(stderr, "ffn0 L%d err: %s\n", i, err); return 1; }
		if (cai.run(1, &ffn1.binding[i], &el1, err, sizeof err) != 0) { fprintf(stderr, "ffn1 L%d err: %s\n", i, err); return 1; }
		readAneOutput(&ffn0, y0_h);
		readAneOutput(&ffn1, y1_h);

		for (size_t k = 0; k < N; k++) {
			float fd = (float)y0_h[k] + (float)y1_h[k];
			ffn_got[k] = fd;
			float xn = (float)x_cur[k] + fd;
			out_got[k] = xn;
			x_cur[k] = (__fp16)xn;
		}
		NSData *rffn = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:[NSString stringWithFormat:@"ffn_delta_L%d.f32", i]]];
		NSData *rout = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:[NSString stringWithFormat:@"after_layer_L%d.f32", i]]];
		compareF32("ffn_delta (TP0+TP1)", ffn_got, (const float *)rffn.bytes, N, &rel, &cos);
		if (cos < 0.995) failed = 1;
		compareF32("after_layer", out_got, (const float *)rout.bytes, N, &rel, &cos);
		if (cos < 0.995) failed = 1;
		printf("  [cold timing: GPU0 %.0fus(hw %.0f) GPU1 %.0fus(hw %.0f) ANE0 %.0fus ANE1 %.0fus]\n",
		       w0, hw0, w1, hw1, el0 * 1e6, el1 * 1e6);
		fflush(stdout);
	}
	printf("VERIFY RESULT: %s\n", failed ? "FAIL" : "PASS");
	fflush(stdout);
	free(x_cur); free(y0_h); free(y1_h); free(mix_got); free(mid_got); free(ffn_got); free(out_got);
	return failed;
}

static inline void busyWaitUs(double targetUs) {
	uint64_t s = mach_absolute_time();
	while (us(mach_absolute_time() - s) < targetUs) {}
}

// Per-stage GPU HW time profiler on L0 (GDN) and L3 (Attn)
static void profileGPUStages(GPUEngine *G) {
	printf("--- GPU Stage HW Breakdown (KA active, median of 40 runs) ---\n");
	double v[40];
	GPULayer *LG = &G->layers[0];
	// 1. qkv+z vq2x16_mm8_lr
	for (int it = 0; it < 40; it++) {
		id<MTLCommandBuffer> cb = [G->q commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
		encVQLR(G, e, &LG->qkv, G->HQ16, G->TR16[0], 0, G->BIG, G->Y16, 0);
		encVQLR(G, e, &LG->z, G->HQ16, G->TR16[0], 64 * T_TOK * 2, G->Z, G->Y16, 0);
		[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
		v[it] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
	}
	qsort(v, 40, sizeof(double), cmpd);
	printf("  GDN_L0 qkv+z (vq2x16_mm8_lr, 11.5 MB): %5.1f us hw (%.1f GB/s)\n", v[20], 11.5 / (v[20] * 1e-3));

	// 2. out_proj vq2x16_mm8_lr
	for (int it = 0; it < 40; it++) {
		id<MTLCommandBuffer> cb = [G->q commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		encVQLR(G, e, &LG->out_m, G->ON16, G->TR16[0], 0, G->Y32, G->Y16, 1);
		[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
		v[it] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
	}
	qsort(v, 40, sizeof(double), cmpd);
	printf("  GDN_L0 out   (vq2x16_mm8_lr,  4.6 MB): %5.1f us hw (%.1f GB/s)\n", v[20], 4.6 / (v[20] * 1e-3));

	// 3. gdn_rec8 alone
	uint32_t upd = 0;
	for (int it = 0; it < 40; it++) {
		id<MTLCommandBuffer> cb = [G->q commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:G->p_grec];
		[e setBuffer:G->QH offset:0 atIndex:0]; [e setBuffer:G->KH offset:0 atIndex:1];
		[e setBuffer:G->VH offset:0 atIndex:2]; [e setBuffer:G->DEC offset:0 atIndex:3];
		[e setBuffer:G->BETA offset:0 atIndex:4]; [e setBuffer:LG->S offset:0 atIndex:5];
		[e setBuffer:G->O offset:0 atIndex:6]; [e setBytes:&upd length:4 atIndex:7];
		[e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
		v[it] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
	}
	qsort(v, 40, sizeof(double), cmpd);
	printf("  GDN_L0 gdn_rec8 (24 heads, 1.5 MB S):  %5.1f us hw\n", v[20]);

	// 4. dec_attn_r4_tp2 alone at 8K, 32K, 64K, 96K
	GPULayer *LA = &G->layers[3];
	uint32_t ctxs[] = {8192, 32768, 65536, 98304};
	for (int ci = 0; ci < 4; ci++) {
		uint32_t p0 = ctxs[ci], n = p0 + T_TOK, nc = (n + ATTN_CK - 1) / ATTN_CK;
		AttnPrm prm = {n, p0, ATTN_CK, nc, LMAX_KV};
		for (int it = 0; it < 40; it++) {
			id<MTLCommandBuffer> cb = [G->q commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:G->p_adec];
			[e setBuffer:G->Q8 offset:0 atIndex:0]; [e setBuffer:G->QS offset:0 atIndex:1];
			[e setBuffer:LA->K8 offset:0 atIndex:2]; [e setBuffer:LA->KS offset:0 atIndex:3];
			[e setBuffer:LA->V8 offset:0 atIndex:4]; [e setBuffer:LA->VS offset:0 atIndex:5];
			[e setBuffer:G->OP offset:0 atIndex:6]; [e setBuffer:G->MP offset:0 atIndex:7];
			[e setBuffer:G->LP offset:0 atIndex:8]; [e setBytes:&prm length:sizeof prm atIndex:9];
			[e dispatchThreadgroups:MTLSizeMake(nc, 3, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
			[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
			v[it] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
		}
		qsort(v, 40, sizeof(double), cmpd);
		printf("  ATTN_L3 dec_attn_r4_tp2 (ctx=%5u):   %5.1f us hw (%.1f us/1K keys)\n", p0, v[20], v[20] / (p0 / 1024.0));
	}
	fflush(stdout);
}

static int runBench(NSString *expDir, NSString *metalPath, const char *dylib, int iters) {
	printf("\n=== BENCH v2 4-Layer Real-Weight Arch 3A TP2 Rank 0 (iters=%d) ===\n", iters);
	CoreAI cai;
	if (loadCoreAI(&cai, dylib)) return 1;
	AneFFN ffn0;
	if (loadAneFFN(&cai, &ffn0, [expDir stringByAppendingPathComponent:@"tp0_ffn_L00-03.aimodel"].UTF8String)) return 1;
	GPUEngine g0;
	initGPU(&g0, [expDir stringByAppendingPathComponent:@"gpu_tp0"], metalPath);

	NSData *x0d = [NSData dataWithContentsOfFile:[expDir stringByAppendingPathComponent:@"ref/x0.f16"]];
	size_t N = (size_t)HID * T_TOK;
	memcpy(g0.X.contents, x0d.bytes, N * sizeof(__fp16));
	writeAneInput(&ffn0, (const __fp16 *)x0d.bytes);

	GPULayer *LA = &g0.layers[3];
	int8_t *k8 = (int8_t *)LA->K8.contents, *v8 = (int8_t *)LA->V8.contents;
	__fp16 *ks = (__fp16 *)LA->KS.contents, *vs = (__fp16 *)LA->VS.contents;
	for (size_t i = 0; i < (size_t)2 * LMAX_KV * 256; i++) {
		k8[i] = (int8_t)((i * 37 + 11) % 121 - 60);
		v8[i] = (int8_t)((i * 53 + 7) % 121 - 60);
	}
	for (size_t i = 0; i < (size_t)2 * LMAX_KV; i++) {
		ks[i] = (__fp16)0.02f;
		vs[i] = (__fp16)0.02f;
	}

	char err[1024] = {0};
	double el = 0;
	for (int w = 0; w < 15; w++) {
		for (int i = 0; i < 4; i++) {
			runGPULayer(&g0, i, 8192, 0, 0, NULL);
			cai.run(1, &ffn0.binding[i], &el, err, sizeof err);
		}
	}

	double *vWall = malloc(sizeof(double) * iters);
	double *vHw = malloc(sizeof(double) * iters);

	for (int i = 0; i < 4; i++) {
		for (int it = 0; it < iters; it++) {
			uint64_t t0 = mach_absolute_time();
			cai.run(1, &ffn0.binding[i], &el, err, sizeof err);
			vWall[it] = us(mach_absolute_time() - t0);
		}
		qsort(vWall, iters, sizeof(double), cmpd);
		printf("STANDALONE ANE_FFN_L%d (8192ch bonded): med %6.1f us (p10 %6.1f p90 %6.1f)\n",
		       i, vWall[iters / 2], vWall[iters / 10], vWall[iters * 9 / 10]);
		fflush(stdout);
	}

	startKeepAlive(&g0);
	profileGPUStages(&g0);
	for (int i = 0; i < 3; i++) {
		for (int it = 0; it < iters; it++) {
			double hw = 0;
			vWall[it] = runGPULayer(&g0, i, 0, 0, 0, &hw);
			vHw[it] = hw;
		}
		qsort(vWall, iters, sizeof(double), cmpd);
		qsort(vHw, iters, sizeof(double), cmpd);
		printf("STANDALONE GPU_GDN_L%d (KA):            wall %6.1f us (p10 %5.1f p90 %5.1f) | hw %6.1f us\n",
		       i, vWall[iters / 2], vWall[iters / 10], vWall[iters * 9 / 10], vHw[iters / 2]);
		fflush(stdout);
	}
	uint32_t ctxs[] = {0, 8192, 32768, 65536, 98304};
	for (int ci = 0; ci < 5; ci++) {
		uint32_t p0 = ctxs[ci];
		for (int it = 0; it < iters; it++) {
			double hw = 0;
			vWall[it] = runGPULayer(&g0, 3, p0, 0, 0, &hw);
			vHw[it] = hw;
		}
		qsort(vWall, iters, sizeof(double), cmpd);
		qsort(vHw, iters, sizeof(double), cmpd);
		printf("STANDALONE GPU_ATTN_L3 (KA, ctx=%5u): wall %6.1f us (p10 %5.1f p90 %5.1f) | hw %6.1f us\n",
		       p0, vWall[iters / 2], vWall[iters / 10], vWall[iters * 9 / 10], vHw[iters / 2]);
		fflush(stdout);
	}
	stopKeepAlive(&g0);

	double *vGpu4 = malloc(sizeof(double) * iters);
	double *vHw4  = malloc(sizeof(double) * iters);
	double *vAne4 = malloc(sizeof(double) * iters);
	for (int useKA = 0; useKA <= 1; useKA++) {
		for (int ci = 1; ci < 5; ci++) {
			if (!useKA && ci != 1) continue;
			uint32_t p0 = ctxs[ci];
			if (useKA) startKeepAlive(&g0);
			for (int w = 0; w < 10; w++) {
				for (int i = 0; i < 4; i++) {
					runGPULayer(&g0, i, p0, 0, 1, NULL);
					cai.run(1, &ffn0.binding[i], &el, err, sizeof err);
				}
			}
			for (int it = 0; it < iters; it++) {
				double gsum = 0, hwsum = 0, asum = 0;
				uint64_t t0 = mach_absolute_time();
				for (int i = 0; i < 4; i++) {
					double hw = 0;
					gsum += runGPULayer(&g0, i, p0, 0, 1, &hw);
					hwsum += hw;
					if (useKA) busyWaitUs(23.0);
					uint64_t ta = mach_absolute_time();
					cai.run(1, &ffn0.binding[i], &el, err, sizeof err);
					asum += us(mach_absolute_time() - ta);
					if (useKA) busyWaitUs(23.0);
				}
				vWall[it] = us(mach_absolute_time() - t0);
				vGpu4[it] = gsum;
				vHw4[it] = hwsum;
				vAne4[it] = asum;
			}
			if (useKA) stopKeepAlive(&g0);
			qsort(vWall, iters, sizeof(double), cmpd);
			qsort(vGpu4, iters, sizeof(double), cmpd);
			qsort(vHw4, iters, sizeof(double), cmpd);
			qsort(vAne4, iters, sizeof(double), cmpd);
			double tot4 = vWall[iters / 2];
			double proj64 = tot4 * 16.0 / 1e3;
			printf("ARCH3A_4L %-16s ctx=%5u: 4L=%6.1fus (p10 %6.1f p90 %6.1f) | "
			       "GPU4=%6.1f(hw %5.1f) ANE4=%6.1f | 64L_PROJ=%5.2f ms\n",
			       useKA ? "KA+2x23usRDMA" : "NO_KA_NORDMA", p0,
			       tot4, vWall[iters / 10], vWall[iters * 9 / 10],
			       vGpu4[iters / 2], vHw4[iters / 2], vAne4[iters / 2], proj64);
			fflush(stdout);
		}
	}
	free(vWall); free(vHw); free(vGpu4); free(vHw4); free(vAne4);
	return 0;
}

int main(int argc, char **argv) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		if (argc >= 4 && !strcmp(argv[1], "--delete-cache")) {
			void *dl = dlopen(argv[2], RTLD_NOW);
			if (!dl) { fprintf(stderr, "dlopen(%s): %s\n", argv[2], dlerror()); return 1; }
			int32_t (*del_fn)(const char *, char *, long) = dlsym(dl, "coreai_delete_entries");
			if (!del_fn) { fprintf(stderr, "missing coreai_delete_entries\n"); return 1; }
			char err[1024] = {0};
			int32_t rc = del_fn(argv[3], err, sizeof err);
			printf("DELETE_CACHE %s -> rc=%d %s\n", argv[3], rc, rc ? err : "ok");
			return rc;
		}
		if (argc < 5) {
			fprintf(stderr, "usage: %s --verify|--bench <export_dir> <tp2_mix.metal> <libcoreai_bridge.dylib> [iters]\n"
			                "       %s --delete-cache <libcoreai_del.dylib> <pkg.aimodel>\n", argv[0], argv[0]);
			return 1;
		}
		NSString *expDir = @(argv[2]), *metalPath = @(argv[3]);
		const char *dylib = argv[4];
		if (!strcmp(argv[1], "--verify")) return runVerify(expDir, metalPath, dylib);
		if (!strcmp(argv[1], "--bench")) {
			int iters = argc >= 6 ? atoi(argv[5]) : 100;
			return runBench(expDir, metalPath, dylib, iters);
		}
		return 1;
	}
}
