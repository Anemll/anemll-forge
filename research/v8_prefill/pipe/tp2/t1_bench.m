// Gate T1 + T3a private ANE benchmark for CoreML MIL VQ3 (2x64 + pcs) Qwen3.8-27B MLPs.
//
// Compiles/loads CoreML .mlmodelc (model.mil + weights/weight.bin) via _ANEInMemoryModel:
//   - Reports HWX compiled size and whether bonded (_ane0_P_ / _ane1_P_) symbols exist
//   - Measures direct mapped-IOSurface eval (--nonbonded vs default compile)
//   - Supports 4-model dependent chain (--chain4 m0 m1 m2 m3) to measure real distinct-layer DRAM streaming + launch
//   - Supports 2-input on-ANE add model (--twoin)
//   - Supports public CoreML MLModel (--coreml) for direct comparison
//   - Supports ibv_reg_mr check on IOSurface memory (--rdma-iosurf DEV) to answer Gate T3a immediately
//
// Build (on m6b / m6):
//   xcrun clang -O2 -fobjc-arc -framework Foundation -framework IOSurface -framework CoreML -lrdma -o t1_bench t1_bench.m
// (Or without -lrdma by compiling with -DNO_RDMA.)
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#ifndef NO_RDMA
#import <infiniband/verbs.h>
#endif

static mach_timebase_info_data_t tb;
static double us(uint64_t t) { return (double)t * tb.numer / tb.denom / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static NSString *K(const char *sym) {
	void **p = dlsym(RTLD_DEFAULT, sym);
	return p && *p ? (__bridge NSString *)*p : @(sym);
}

static NSUInteger tensorBytes(NSString *type) {
	NSRegularExpression *re = [NSRegularExpression regularExpressionWithPattern:@"tensor<(\\w+), \\[([0-9, ]+)\\]>" options:0 error:nil];
	NSTextCheckingResult *m = [re firstMatchInString:type options:0 range:NSMakeRange(0, type.length)];
	if (!m) return 0;
	NSString *dt = [type substringWithRange:[m rangeAtIndex:1]];
	NSUInteger n = 1;
	for (NSString *d in [[type substringWithRange:[m rangeAtIndex:2]] componentsSeparatedByString:@","]) n *= (NSUInteger)d.integerValue;
	return n * ([dt isEqualToString:@"fp32"] || [dt isEqualToString:@"int32"] ? 4 : [dt isEqualToString:@"fp16"] ? 2 : 1);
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

static size_t countNonzero(IOSurfaceRef s) {
	IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
	const uint8_t *p = IOSurfaceGetBaseAddress(s);
	size_t n = IOSurfaceGetAllocSize(s), nz = 0;
	for (size_t i = 0; i < n; i++) nz += p[i] != 0;
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	return nz;
}

typedef struct {
	id imModel;   // _ANEInMemoryModel
	id aneModel;  // _ANEModel
	id req;       // _ANERequest
	IOSurfaceRef in0, in1, out0;
	int nin;
	NSUInteger inB, outB;
	size_t hwxBytes;
	int hasAne0, hasAne1, hasNonBondedFlag;
	NSString *tempDir;
} LoadedModel;

static void inspectCompiledDir(NSString *dir, LoadedModel *L) {
	NSFileManager *fm = NSFileManager.defaultManager;
	NSDirectoryEnumerator *en = [fm enumeratorAtPath:dir];
	NSString *rel;
	while ((rel = [en nextObject])) {
		if (![rel hasSuffix:@".hwx"]) continue;
		NSString *full = [dir stringByAppendingPathComponent:rel];
		NSData *d = [NSData dataWithContentsOfFile:full options:NSDataReadingMappedIfSafe error:nil];
		if (!d) continue;
		L->hwxBytes = d.length;
		const char *b = (const char *)d.bytes;
		size_t n = d.length;
		L->hasAne0 = memmem(b, n, "_ane0_P_", 8) != NULL;
		L->hasAne1 = memmem(b, n, "_ane1_P_", 8) != NULL;
		L->hasNonBondedFlag = memmem(b, n, "fdisable-bonded-networks=true", 29) != NULL;
		break;
	}
}

static BOOL loadModel(NSString *dir, BOOL nonbonded, int nin, IOSurfaceRef sharedIn0, LoadedModel *L) {
	*L = (LoadedModel){0};
	L->nin = nin;
	NSError *e = nil;
	NSString *mil = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"] encoding:NSUTF8StringEncoding error:&e];
	NSData *wb = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
	if (!mil) { fprintf(stderr, "cannot read %s/model.mil\n", dir.UTF8String); return NO; }

	NSRegularExpression *sig = [NSRegularExpression regularExpressionWithPattern:@"func main<\\w+>\\((.*)\\) \\{" options:0 error:nil];
	NSString *params = [mil substringWithRange:[[sig firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]];
	NSRegularExpression *tre = [NSRegularExpression regularExpressionWithPattern:@"tensor<\\w+, \\[[0-9, ]+\\]> \\w+" options:0 error:nil];
	L->inB = tensorBytes([params substringWithRange:[tre firstMatchInString:params options:0 range:NSMakeRange(0, params.length)].range]);
	NSRegularExpression *ore = [NSRegularExpression regularExpressionWithPattern:@"\\} -> \\(([^)]*)\\);" options:0 error:nil];
	NSString *oname = [[[mil substringWithRange:[[ore firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]
		componentsSeparatedByString:@", "] firstObject];
	NSRegularExpression *dre = [NSRegularExpression regularExpressionWithPattern:[NSString stringWithFormat:@"(tensor<\\w+, \\[[0-9, ]+\\]>) %@ = ", oname] options:0 error:nil];
	L->outB = tensorBytes([mil substringWithRange:[[dre firstMatchInString:mil options:0 range:NSMakeRange(0, mil.length)] rangeAtIndex:1]]);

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
	L->tempDir = td;

	NSDictionary *copt = nonbonded ? @{K("kANEFDisableBondedNetworksKey") : @YES} : @{};
	uint64_t t0 = mach_absolute_time();
	if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(compileWithQoS:options:error:), qDef, copt, &e)) {
		fprintf(stderr, "compile failed (%s): %s\n", dir.lastPathComponent.UTF8String, e.description.UTF8String);
		return NO;
	}
	if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), qDef, @{}, &e)) {
		fprintf(stderr, "load failed (%s): %s\n", dir.lastPathComponent.UTF8String, e.description.UTF8String);
		return NO;
	}
	double clMs = us(mach_absolute_time() - t0) / 1e3;
	inspectCompiledDir(td, L);

	L->in0 = sharedIn0 ? (IOSurfaceRef)CFRetain(sharedIn0) : makeSurface(L->inB);
	if (!sharedIn0) fillSurfaceF16(L->in0, 0x3C00); // 1.0 fp16 (keeps activations non-zero across 4 unresidualized layers)
	L->out0 = makeSurface(L->outB);
	fillSurfaceF16(L->out0, 0);
	NSMutableArray *ins = [NSMutableArray arrayWithObject:MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), L->in0)];
	NSMutableArray *inIdx = [NSMutableArray arrayWithObject:@0];
	if (nin == 2) {
		L->in1 = makeSurface(L->inB);
		fillSurfaceF16(L->in1, 0x3800);
		[ins addObject:MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), L->in1)];
		[inIdx addObject:@1];
	}
	id outO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), L->out0);
	L->req = MSG(id, Class, SEL, id, id, id, id, id, id, id)(AR,
		@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
		ins, inIdx, @[ outO ], @[ @0 ], nil, nil, @0);
	L->imModel = mdl;
	L->aneModel = MSG(id, id, SEL)(mdl, @selector(model));
	if (!MSG(BOOL, id, SEL, id, BOOL, NSError **)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), L->req, YES, &e)) {
		fprintf(stderr, "mapIOSurfaces failed: %s\n", e.description.UTF8String);
		return NO;
	}
	printf("loaded %-30s  %s  compile+load %6.0f ms  hwx %6.1f MiB (ane0=%d ane1=%d nonbonded_flag=%d)\n",
	       dir.lastPathComponent.UTF8String, nonbonded ? "non-bonded" : "default   ", clMs,
	       L->hwxBytes / (1024.0 * 1024.0), L->hasAne0, L->hasAne1, L->hasNonBondedFlag);
	fflush(stdout);
	return YES;
}

static void unloadModel(LoadedModel *L) {
	NSError *e = nil;
	Class QM = NSClassFromString(@"_ANEQoSMapper");
	unsigned qDef = MSG(unsigned, Class, SEL)(QM, @selector(aneDefaultTaskQoS));
	if (L->imModel) {
		MSG(void, id, SEL, id)(L->imModel, @selector(unmapIOSurfacesWithRequest:), L->req);
		MSG(BOOL, id, SEL, unsigned, NSError **)(L->imModel, @selector(unloadWithQoS:error:), qDef, &e);
	}
	if (L->in0) CFRelease(L->in0);
	if (L->in1) CFRelease(L->in1);
	if (L->out0) CFRelease(L->out0);
}

static void printStats(const char *label, double *v, int n, size_t nz) {
	double sum = 0;
	for (int i = 0; i < n; i++) sum += v[i];
	qsort(v, n, sizeof(double), cmpd);
	printf("RESULT %-34s  median %8.1f us  p10 %8.1f  p90 %8.1f  mean %8.1f  out=%s\n",
	       label, v[n / 2], v[n / 10], v[n * 9 / 10], sum / n, nz ? "ok" : "EMPTY");
	fflush(stdout);
}

static int benchCoreML(NSString *dir, int iters) {
	NSError *e = nil;
	MLModelConfiguration *cfg = [MLModelConfiguration new];
	cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
	uint64_t t0 = mach_absolute_time();
	MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:dir] configuration:cfg error:&e];
	if (!m) { fprintf(stderr, "MLModel load failed: %s\n", e.description.UTF8String); return 1; }
	double loadMs = us(mach_absolute_time() - t0) / 1e3;
	MLFeatureDescription *idsc = m.modelDescription.inputDescriptionsByName[@"x"];
	MLFeatureDescription *odsc = m.modelDescription.outputDescriptionsByName[@"y"];
	MLMultiArray *x = [[MLMultiArray alloc] initWithShape:idsc.multiArrayConstraint.shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
	MLMultiArray *y = [[MLMultiArray alloc] initWithShape:odsc.multiArrayConstraint.shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
	uint16_t *xp = (uint16_t *)x.dataPointer;
	for (NSInteger i = 0; i < x.count; i++) xp[i] = 0x3800;
	MLDictionaryFeatureProvider *inp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : x} error:&e];
	MLPredictionOptions *opts = [MLPredictionOptions new];
	opts.outputBackings = @{@"y" : y};
	for (int i = 0; i < 20; i++) if (![m predictionFromFeatures:inp options:opts error:&e]) { fprintf(stderr, "predict failed: %s\n", e.description.UTF8String); return 1; }
	double *v = malloc(sizeof(double) * iters);
	for (int i = 0; i < iters; i++) {
		uint64_t s = mach_absolute_time();
		if (![m predictionFromFeatures:inp options:opts error:&e]) { fprintf(stderr, "predict failed\n"); free(v); return 1; }
		v[i] = us(mach_absolute_time() - s);
	}
	uint16_t *yp = (uint16_t *)y.dataPointer;
	size_t nz = 0;
	for (NSInteger i = 0; i < y.count; i++) nz += yp[i] != 0;
	printf("loaded %-30s  CoreML     load %6.0f ms\n", dir.lastPathComponent.UTF8String, loadMs);
	printStats(dir.lastPathComponent.UTF8String, v, iters, nz);
	free(v);
	return 0;
}

#ifndef NO_RDMA
static int testRdmaIOSurface(const char *devName) {
	int n = 0;
	struct ibv_device **dl = ibv_get_device_list(&n), *dev = NULL;
	for (int i = 0; dl && i < n; i++) if (!strcmp(ibv_get_device_name(dl[i]), devName)) dev = dl[i];
	if (!dev) { printf("RDMA_IOSURF dev=%s NOT FOUND\n", devName); return 1; }
	struct ibv_context *ctx = ibv_open_device(dev);
	struct ibv_pd *pd = ctx ? ibv_alloc_pd(ctx) : NULL;
	if (!pd) { printf("RDMA_IOSURF open/pd failed\n"); return 1; }
	IOSurfaceRef s = makeSurface(80 * 1024);
	IOSurfaceLock(s, 0, NULL);
	void *addr = IOSurfaceGetBaseAddress(s);
	size_t sz = IOSurfaceGetAllocSize(s);
	struct ibv_mr *mr = ibv_reg_mr(pd, addr, sz, IBV_ACCESS_LOCAL_WRITE);
	int err = mr ? 0 : errno;
	printf("RDMA_IOSURF dev=%s addr=%p size=%zu -> %s (errno=%d %s)\n",
	       devName, addr, sz, mr ? "OK" : "FAILED", err, err ? strerror(err) : "ok");
	if (mr) ibv_dereg_mr(mr);
	IOSurfaceUnlock(s, 0, NULL);
	CFRelease(s);
	ibv_dealloc_pd(pd);
	ibv_close_device(ctx);
	ibv_free_device_list(dl);
	return mr ? 0 : 1;
}
#endif

int main(int argc, char **argv) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
		if (argc < 2) {
			fprintf(stderr, "usage:\n  %s --single MODEL.mlmodelc [--nonbonded] [--twoin] [--iters N]\n"
			                "  %s --chain4 M0 M1 M2 M3 [--nonbonded] [--iters N]\n"
			                "  %s --coreml MODEL.mlmodelc [--iters N]\n"
			                "  %s --rdma-iosurf rdma_en2\n", argv[0], argv[0], argv[0], argv[0]);
			return 1;
		}
		int iters = 1000;
		BOOL nonbonded = NO, twoin = NO;
		for (int i = 1; i < argc; i++) {
			if (!strcmp(argv[i], "--nonbonded")) nonbonded = YES;
			else if (!strcmp(argv[i], "--twoin")) twoin = YES;
			else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
		}
#ifndef NO_RDMA
		if (!strcmp(argv[1], "--rdma-iosurf") && argc >= 3) return testRdmaIOSurface(argv[2]);
#endif
		if (!strcmp(argv[1], "--coreml") && argc >= 3) return benchCoreML(@(argv[2]), iters);

		Class C = NSClassFromString(@"_ANEClient"), QM = NSClassFromString(@"_ANEQoSMapper");
		id client = MSG(id, Class, SEL)(C, @selector(sharedConnection));
		unsigned qUI = MSG(unsigned, Class, SEL)(QM, @selector(aneUserInteractiveTaskQoS));

		if (!strcmp(argv[1], "--single") && argc >= 3) {
			LoadedModel L;
			if (!loadModel(@(argv[2]), nonbonded, twoin ? 2 : 1, NULL, &L)) return 1;
			NSError *e = nil;
			for (int i = 0; i < 30; i++)
				if (!MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), L.aneModel, @{}, L.req, qUI, &e)) {
					fprintf(stderr, "eval failed: %s\n", e.description.UTF8String); return 1;
				}
			double *v = malloc(sizeof(double) * iters);
			for (int i = 0; i < iters; i++) {
				uint64_t s = mach_absolute_time();
				if (!MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), L.aneModel, @{}, L.req, qUI, &e)) {
					fprintf(stderr, "eval failed at %d\n", i); free(v); return 1;
				}
				v[i] = us(mach_absolute_time() - s);
			}
			char lab[128];
			snprintf(lab, sizeof lab, "%s (%s)", @(argv[2]).lastPathComponent.UTF8String, nonbonded ? "nb" : "def");
			printStats(lab, v, iters, countNonzero(L.out0));
			free(v);
			unloadModel(&L);
			return 0;
		}
		if (!strcmp(argv[1], "--chain4") && argc >= 6) {
			LoadedModel M[4];
			for (int k = 0; k < 4; k++) {
				if (!loadModel(@(argv[2 + k]), nonbonded, 1, k > 0 ? M[k - 1].out0 : NULL, &M[k])) return 1;
			}
			NSError *e = nil;
			for (int i = 0; i < 30; i++)
				for (int k = 0; k < 4; k++)
					if (!MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), M[k].aneModel, @{}, M[k].req, qUI, &e)) {
						fprintf(stderr, "chain4 eval failed\n"); return 1;
					}
			double *v = malloc(sizeof(double) * iters);
			for (int i = 0; i < iters; i++) {
				uint64_t s = mach_absolute_time();
				for (int k = 0; k < 4; k++)
					if (!MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), M[k].aneModel, @{}, M[k].req, qUI, &e)) {
						fprintf(stderr, "chain4 eval failed at %d\n", i); free(v); return 1;
					}
				v[i] = us(mach_absolute_time() - s);
			}
			char lab[128];
			snprintf(lab, sizeof lab, "chain4_distinct_tp0 (%s)", nonbonded ? "nb" : "def");
			printStats(lab, v, iters, countNonzero(M[3].out0));
			free(v);
			for (int k = 0; k < 4; k++) unloadModel(&M[k]);
			return 0;
		}
		fprintf(stderr, "unknown mode %s\n", argv[1]);
		return 1;
	}
}
