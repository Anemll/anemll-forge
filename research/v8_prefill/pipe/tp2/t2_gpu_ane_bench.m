// Gate T2 + T3b: Measure Metal GPU <-> Bonded ANE alternating round-trip latency on M6 (for Arch 3A go/no-go),
// plus test _ANESharedEvents (IOSurfaceSharedEvent) on _ANERequest.
//
// Models a 4-layer TP2 decode step in Arch 3A (GPU half-mixers + ANE half-FFNs):
//   1. Metal 21 MiB streaming compute kernel (half-DeltaNet weight footprint) standalone back-to-back (warm clock)
//   2. 4x distinct bonded ANE half-FFNs (mlp_tp0_L0..L3) standalone back-to-back
//   3. Alternating 4-layer loop: [Metal 21 MiB -> ANE half-FFN] x 4 (cold-between-calls, no keep-alive)
//   4. Same alternating loop with a tiny GPU keep-alive kernel overlapping or pacing GPU clock
//   5. Same alternating loop with 23 us simulated RDMA gap between each stage (x8 gaps per 4 layers)
//   6. Gate T3b probe: _ANERequest with _ANESharedEvents (IOSurfaceSharedEvent wait + signal)
//
// Build on m6b:
//   xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework IOSurface -framework Metal -o t2_bench t2_bench.m
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>

static mach_timebase_info_data_t tb;
static double us(uint64_t t) { return (double)t * tb.numer / tb.denom / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static void spinUs(double targetUs) {
	uint64_t end = mach_absolute_time() + (uint64_t)(targetUs * 1e3 * tb.denom / tb.numer);
	while (mach_absolute_time() < end) { __asm__ volatile("" ::: "memory"); }
}

static IOSurfaceRef makeSurface(NSUInteger bytes) {
	NSUInteger alloc = (bytes * 4 + (1 << 20) + 16383) & ~(NSUInteger)16383;
	return IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceWidth : @(alloc), (id)kIOSurfaceHeight : @1, (id)kIOSurfaceBytesPerElement : @1,
		(id)kIOSurfaceBytesPerRow : @(alloc), (id)kIOSurfaceAllocSize : @(alloc), (id)kIOSurfacePixelFormat : @0});
}

static void fillSurfaceF16(IOSurfaceRef s, uint16_t v) {
	IOSurfaceLock(s, 0, NULL);
	uint16_t *p = IOSurfaceGetBaseAddress(s);
	for (size_t i = 0, n = IOSurfaceGetAllocSize(s) / 2; i < n; i++) p[i] = v;
	IOSurfaceUnlock(s, 0, NULL);
}

typedef struct {
	id imModel, aneModel, req;
	IOSurfaceRef in0, out0;
} AneM;

static BOOL loadAne(NSString *dir, IOSurfaceRef sharedIn, AneM *L) {
	*L = (AneM){0};
	NSError *e = nil;
	NSString *mil = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"] encoding:NSUTF8StringEncoding error:&e];
	NSData *wb = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
	if (!mil) { fprintf(stderr, "missing %s/model.mil\n", dir.UTF8String); return NO; }
	Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor"), IM = NSClassFromString(@"_ANEInMemoryModel");
	Class AR = NSClassFromString(@"_ANERequest"), AIO = NSClassFromString(@"_ANEIOSurfaceObject");
	Class QM = NSClassFromString(@"_ANEQoSMapper");
	unsigned qDef = MSG(unsigned, Class, SEL)(QM, @selector(aneDefaultTaskQoS));
	NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
	NSDictionary *weights = wb ? @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wb}} : @{};
	id desc = MSG(id, Class, SEL, id, id, id)(D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
	id mdl = MSG(id, Class, SEL, id)(IM, @selector(inMemoryModelWithDescriptor:), desc);
	NSString *hx = MSG(id, id, SEL)(mdl, @selector(hexStringIdentifier));
	NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
	[NSFileManager.defaultManager createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
	[milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
	if (wb) [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
	// Default compile (bonded) — proven fastest for VQ3 in Gate T1
	if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(compileWithQoS:options:error:), qDef, @{}, &e)) {
		fprintf(stderr, "compile failed: %s\n", e.description.UTF8String); return NO;
	}
	if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), qDef, @{}, &e)) {
		fprintf(stderr, "load failed: %s\n", e.description.UTF8String); return NO;
	}
	L->in0 = sharedIn ? (IOSurfaceRef)CFRetain(sharedIn) : makeSurface(81920);
	if (!sharedIn) fillSurfaceF16(L->in0, 0x3C00);
	L->out0 = makeSurface(81920);
	id inO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), L->in0);
	id outO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), L->out0);
	L->req = MSG(id, Class, SEL, id, id, id, id, id, id, id)(AR,
		@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
		@[ inO ], @[ @0 ], @[ outO ], @[ @0 ], nil, nil, @0);
	L->imModel = mdl;
	L->aneModel = MSG(id, id, SEL)(mdl, @selector(model));
	if (!MSG(BOOL, id, SEL, id, BOOL, NSError **)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), L->req, YES, &e)) {
		fprintf(stderr, "map failed: %s\n", e.description.UTF8String); return NO;
	}
	return YES;
}

static void unloadAne(AneM *L) {
	NSError *e = nil;
	unsigned qDef = MSG(unsigned, Class, SEL)(NSClassFromString(@"_ANEQoSMapper"), @selector(aneDefaultTaskQoS));
	if (L->imModel) {
		MSG(void, id, SEL, id)(L->imModel, @selector(unmapIOSurfacesWithRequest:), L->req);
		MSG(BOOL, id, SEL, unsigned, NSError **)(L->imModel, @selector(unloadWithQoS:error:), qDef, &e);
	}
	if (L->in0) CFRelease(L->in0);
	if (L->out0) CFRelease(L->out0);
}

static void stats(const char *name, double *v, int n) {
	double sum = 0;
	for (int i = 0; i < n; i++) sum += v[i];
	qsort(v, n, sizeof(double), cmpd);
	printf("RESULT %-40s median %8.1f us  p10 %8.1f  p90 %8.1f  mean %8.1f\n",
	       name, v[n / 2], v[n / 10], v[n * 9 / 10], sum / n);
	fflush(stdout);
}

static NSString *const kMetalSrc = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void stream_mix(device const uint4 *w [[buffer(0)]], device const half *x [[buffer(1)]],\n"
"                       device half *y [[buffer(2)]], constant uint &nvec [[buffer(3)]],\n"
"                       uint tid [[thread_position_in_grid]], uint nthr [[threads_per_grid]]) {\n"
"    float acc = 0.0f;\n"
"    for (uint i = tid; i < nvec; i += nthr) {\n"
"        uint4 v = w[i];\n"
"        acc += float(v.x ^ v.y ^ v.z ^ v.w) * 1e-12f;\n"
"    }\n"
"    if (tid < 40960) y[tid] = half(float(x[tid]) + acc);\n"
"}\n"
"kernel void keep_alive(device atomic_uint *stop [[buffer(0)]], device uint *sink [[buffer(1)]], uint tid [[thread_position_in_grid]]) {\n"
"    uint acc = 0;\n"
"    for (uint it = 0; it < 200000000u && atomic_load_explicit(stop, memory_order_relaxed) == 0; it++) { acc += tid + 1; }\n"
"    if (tid == 0) sink[0] = acc;\n"
"}\n";

int main(int argc, char **argv) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
		if (argc < 5) {
			fprintf(stderr, "usage: %s M0.mlmodelc M1.mlmodelc M2.mlmodelc M3.mlmodelc [iters]\n", argv[0]);
			return 1;
		}
		int iters = argc > 5 ? atoi(argv[5]) : 400;

		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> q = [dev newCommandQueue];
		id<MTLCommandQueue> qKA = [dev newCommandQueue];
		NSError *e = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSrc options:nil error:&e];
		if (!lib) { fprintf(stderr, "metal compile failed: %s\n", e.description.UTF8String); return 1; }
		id<MTLComputePipelineState> psoMix = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_mix"] error:&e];
		id<MTLComputePipelineState> psoKA = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"keep_alive"] error:&e];

		// 4 distinct 21 MiB weight buffers (half-DeltaNet mixer footprint per layer) so weights stream from DRAM
		const NSUInteger wBytes = 21 * 1024 * 1024;
		const uint32_t nvec = (uint32_t)(wBytes / 16);
		id<MTLBuffer> wBuf[4];
		for (int k = 0; k < 4; k++) {
			wBuf[k] = [dev newBufferWithLength:wBytes options:MTLResourceStorageModeShared];
			memset(wBuf[k].contents, 0x3C + k, wBytes);
		}
		id<MTLBuffer> xBuf = [dev newBufferWithLength:81920 options:MTLResourceStorageModeShared];
		id<MTLBuffer> yBuf = [dev newBufferWithLength:81920 options:MTLResourceStorageModeShared];
		id<MTLBuffer> kaStop = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
		id<MTLBuffer> kaSink = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

		AneM A[4];
		for (int k = 0; k < 4; k++) {
			if (!loadAne(@(argv[1 + k]), k > 0 ? A[k - 1].out0 : NULL, &A[k])) return 1;
		}
		id client = MSG(id, Class, SEL)(NSClassFromString(@"_ANEClient"), @selector(sharedConnection));
		unsigned qUI = MSG(unsigned, Class, SEL)(NSClassFromString(@"_ANEQoSMapper"), @selector(aneUserInteractiveTaskQoS));

		printf("GPU: %s, 4x 21 MiB buffers, iters=%d\n", dev.name.UTF8String, iters);
		double *tWall = malloc(sizeof(double) * iters);
		double *tGpuWall = malloc(sizeof(double) * iters);
		double *tGpuHw = malloc(sizeof(double) * iters);
		double *tAneWall = malloc(sizeof(double) * iters);

		void (^runGpuOne)(id<MTLBuffer>, double *, double *) = ^(id<MTLBuffer> wb, double *wallOut, double *hwOut) {
			uint64_t s = mach_absolute_time();
			id<MTLCommandBuffer> cb = [q commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:psoMix];
			[enc setBuffer:wb offset:0 atIndex:0];
			[enc setBuffer:xBuf offset:0 atIndex:1];
			[enc setBuffer:yBuf offset:0 atIndex:2];
			[enc setBytes:&nvec length:sizeof(nvec) atIndex:3];
			[enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			*wallOut = us(mach_absolute_time() - s);
			*hwOut = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
		};

		// 1. Standalone GPU 4x21 MiB (back-to-back, warm clock)
		for (int i = 0; i < 30; i++) for (int k = 0; k < 4; k++) { double w, h; runGpuOne(wBuf[k], &w, &h); }
		for (int i = 0; i < iters; i++) {
			double sw = 0, sh = 0;
			for (int k = 0; k < 4; k++) { double w, h; runGpuOne(wBuf[k], &w, &h); sw += w; sh += h; }
			tGpuWall[i] = sw / 4.0;
			tGpuHw[i] = sh / 4.0;
		}
		stats("1a. GPU standalone 21MB wall (per call)", tGpuWall, iters);
		stats("1b. GPU standalone 21MB hw   (per call)", tGpuHw, iters);

		// 2. Standalone ANE 4x bonded half-FFN
		for (int i = 0; i < 30; i++) for (int k = 0; k < 4; k++)
			MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
		for (int i = 0; i < iters; i++) {
			uint64_t s = mach_absolute_time();
			for (int k = 0; k < 4; k++)
				MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
			tAneWall[i] = us(mach_absolute_time() - s) / 4.0;
		}
		stats("2.  ANE standalone bonded FFN (per call)", tAneWall, iters);

		// 3. Alternating 4-layer loop (NO keep-alive, NO RDMA spin)
		for (int i = 0; i < 20; i++) for (int k = 0; k < 4; k++) {
			double w, h; runGpuOne(wBuf[k], &w, &h);
			MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
		}
		for (int i = 0; i < iters; i++) {
			double gw = 0, gh = 0, aw = 0;
			uint64_t sAll = mach_absolute_time();
			for (int k = 0; k < 4; k++) {
				double w, h; runGpuOne(wBuf[k], &w, &h); gw += w; gh += h;
				uint64_t sA = mach_absolute_time();
				MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
				aw += us(mach_absolute_time() - sA);
			}
			tWall[i] = us(mach_absolute_time() - sAll) / 4.0;
			tGpuWall[i] = gw / 4.0;
			tGpuHw[i] = gh / 4.0;
			tAneWall[i] = aw / 4.0;
		}
		stats("3a. ALT (no KA) total/layer", tWall, iters);
		stats("3b. ALT (no KA) GPU wall/layer", tGpuWall, iters);
		stats("3c. ALT (no KA) GPU hw/layer", tGpuHw, iters);
		stats("3d. ALT (no KA) ANE wall/layer", tAneWall, iters);

		// 4. Alternating 4-layer loop WITH GPU clock keep-alive (1 SIMD group spinning on second queue)
		*(uint32_t *)kaStop.contents = 0;
		id<MTLCommandBuffer> cbKA = [qKA commandBuffer];
		id<MTLComputeCommandEncoder> encKA = [cbKA computeCommandEncoder];
		[encKA setComputePipelineState:psoKA];
		[encKA setBuffer:kaStop offset:0 atIndex:0];
		[encKA setBuffer:kaSink offset:0 atIndex:1];
		[encKA dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		[encKA endEncoding];
		[cbKA commit];
		usleep(2000); // let KA start and boost clock

		for (int i = 0; i < 20; i++) for (int k = 0; k < 4; k++) {
			double w, h; runGpuOne(wBuf[k], &w, &h);
			MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
		}
		for (int i = 0; i < iters; i++) {
			double gw = 0, gh = 0, aw = 0;
			uint64_t sAll = mach_absolute_time();
			for (int k = 0; k < 4; k++) {
				double w, h; runGpuOne(wBuf[k], &w, &h); gw += w; gh += h;
				uint64_t sA = mach_absolute_time();
				MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
				aw += us(mach_absolute_time() - sA);
			}
			tWall[i] = us(mach_absolute_time() - sAll) / 4.0;
			tGpuWall[i] = gw / 4.0;
			tGpuHw[i] = gh / 4.0;
			tAneWall[i] = aw / 4.0;
		}
		*(uint32_t *)kaStop.contents = 1;
		[cbKA waitUntilCompleted];
		stats("4a. ALT (with KA) total/layer", tWall, iters);
		stats("4b. ALT (with KA) GPU wall/layer", tGpuWall, iters);
		stats("4c. ALT (with KA) GPU hw/layer", tGpuHw, iters);
		stats("4d. ALT (with KA) ANE wall/layer", tAneWall, iters);

		// 5. Alternating WITH KA + 23 us simulated RDMA gap after each GPU and each ANE call
		*(uint32_t *)kaStop.contents = 0;
		cbKA = [qKA commandBuffer];
		encKA = [cbKA computeCommandEncoder];
		[encKA setComputePipelineState:psoKA];
		[encKA setBuffer:kaStop offset:0 atIndex:0];
		[encKA setBuffer:kaSink offset:0 atIndex:1];
		[encKA dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		[encKA endEncoding];
		[cbKA commit];
		usleep(2000);
		for (int i = 0; i < iters; i++) {
			uint64_t sAll = mach_absolute_time();
			for (int k = 0; k < 4; k++) {
				double w, h; runGpuOne(wBuf[k], &w, &h);
				spinUs(23.0);
				MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), A[k].aneModel, @{}, A[k].req, qUI, &e);
				spinUs(23.0);
			}
			tWall[i] = us(mach_absolute_time() - sAll) / 4.0;
		}
		*(uint32_t *)kaStop.contents = 1;
		[cbKA waitUntilCompleted];
		stats("5.  ALT (KA + 2x23us RDMA) total/layer", tWall, iters);

		// 6. Gate T3b quick probe (opt-in via --t3b): _ANERequest with _ANESharedEvents (IOSurfaceSharedEvent)
		BOOL runT3b = NO;
		for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--t3b")) runT3b = YES;
		if (runT3b) {
		printf("--- Gate T3b: _ANESharedEvents probe ---\n");
		Class SE = NSClassFromString(@"IOSurfaceSharedEvent");
		Class ASE = NSClassFromString(@"_ANESharedEvents");
		Class ASW = NSClassFromString(@"_ANESharedWaitEvent");
		Class ASS = NSClassFromString(@"_ANESharedSignalEvent");
		Class AR = NSClassFromString(@"_ANERequest");
		Class AIO = NSClassFromString(@"_ANEIOSurfaceObject");
		if (SE && ASE && ASW && ASS) {
			id evW = [SE new];
			id evS = [SE new];
			MSG(void, id, SEL, uint64_t)(evW, @selector(setSignaledValue:), 1ULL); // pre-signaled so wait passes
			id we = MSG(id, Class, SEL, uint64_t, id)(ASW, @selector(waitEventWithValue:sharedEvent:), 1ULL, evW);
			id se = MSG(id, Class, SEL, uint64_t, unsigned, long long, id)(ASS, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:), 1ULL, 0u, 0LL, evS);
			id evs = MSG(id, Class, SEL, id, id)(ASE, @selector(sharedEventsWithSignalEvents:waitEvents:), @[ se ], @[ we ]);
			id inO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), A[0].in0);
			id outO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), A[0].out0);
			id reqE = MSG(id, Class, SEL, id, id, id, id, id, id, id, id)(AR,
				@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:),
				@[ inO ], @[ @0 ], @[ outO ], @[ @0 ], nil, nil, @0, evs);
			BOOL valid = MSG(BOOL, id, SEL)(reqE, @selector(validate));
			e = nil;
			BOOL ok = MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client,
				@selector(doEvaluateDirectWithModel:options:request:qos:error:), A[0].aneModel, @{}, reqE, qUI, &e);
			uint64_t sigVal = MSG(uint64_t, id, SEL)(evS, @selector(signaledValue));
			printf("T3b_SHARED_EVENTS: validate=%d eval=%d signaledValue=%llu err=%s\n",
			       valid, ok, (unsigned long long)sigVal, e ? e.localizedDescription.UTF8String : "none");
		} else {
			printf("T3b_SHARED_EVENTS: missing classes\n");
		}
		}
		fflush(stdout);

		free(tWall); free(tGpuWall); free(tGpuHw); free(tAneWall);
		for (int k = 0; k < 4; k++) unloadAne(&A[k]);
		return 0;
	}
}
