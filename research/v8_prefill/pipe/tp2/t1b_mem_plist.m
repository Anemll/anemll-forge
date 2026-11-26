// Gate T1b:
//   1. Measure whether _ANEInMemoryModel default compile wires BOTH variants into RAM on macOS 27.3
//      (prints vm_stat wired MiB delta + process footprint before/after compile+load+eval of 383 MiB mlp_full4).
//   2. Test single-flavor bonded-only compile via kANEFCompilerOptionsFilenameKey / optionsPlist
//      (DisableBondedNetworks=NO, EnableNonbondedNetworks=NO).
//   3. Test ibv_reg_mr directly on Core AI's cai_buffer_address (libcoreai_bridge.dylib) on rdma_en2.
//
// Build on m6b:
//   xcrun clang -O2 -Wall -fobjc-arc -framework Foundation -framework IOSurface -lrdma -o t1b_probe t1b_mem_plist.m
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <infiniband/verbs.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <unistd.h>

static mach_timebase_info_data_t tb;
static double us(uint64_t t) { return (double)t * tb.numer / tb.denom / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
#define MSG(ret, ...) ((ret(*)(__VA_ARGS__))objc_msgSend)

static NSString *K(const char *sym) {
	void **p = dlsym(RTLD_DEFAULT, sym);
	return p && *p ? (__bridge NSString *)*p : @(sym);
}

typedef struct {
	double wired, ext, anon, proc;
} MemSnap;

static MemSnap snapMem(void) {
	MemSnap m = {-1, -1, -1, -1};
	mach_port_t host = mach_host_self();
	vm_size_t ps = 0;
	host_page_size(host, &ps);
	vm_statistics64_data_t vm;
	mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
	if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
		double s = (double)ps / (1024.0 * 1024.0);
		m.wired = (double)vm.wire_count * s;
		m.ext = (double)vm.external_page_count * s;
		m.anon = (double)vm.internal_page_count * s;
	}
	task_vm_info_data_t info;
	mach_msg_type_number_t tcount = TASK_VM_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &tcount) == KERN_SUCCESS)
		m.proc = (double)info.phys_footprint / (1024.0 * 1024.0);
	return m;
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

static int runMode(NSString *dir, const char *mode, int iters) {
	MemSnap m0 = snapMem();
	NSError *e = nil;
	NSString *mil = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"] encoding:NSUTF8StringEncoding error:&e];
	NSData *wb = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
	if (!mil) { fprintf(stderr, "missing model.mil\n"); return 1; }

	Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor"), IM = NSClassFromString(@"_ANEInMemoryModel");
	Class AR = NSClassFromString(@"_ANERequest"), AIO = NSClassFromString(@"_ANEIOSurfaceObject");
	Class C = NSClassFromString(@"_ANEClient"), QM = NSClassFromString(@"_ANEQoSMapper");
	unsigned qDef = MSG(unsigned, Class, SEL)(QM, @selector(aneDefaultTaskQoS));
	unsigned qUI = MSG(unsigned, Class, SEL)(QM, @selector(aneUserInteractiveTaskQoS));
	id client = MSG(id, Class, SEL)(C, @selector(sharedConnection));

	NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
	NSDictionary *weights = wb ? @{@"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wb}} : @{};
	NSData *optPlist = nil;
	NSMutableDictionary *copt = [NSMutableDictionary dictionary];

	if (!strcmp(mode, "nonbonded")) {
		copt[K("kANEFDisableBondedNetworksKey")] = @YES;
	} else if (!strcmp(mode, "copt_direct")) {
		copt[K("kANEFDisableBondedNetworksKey")] = @NO;
		copt[@"DisableBondedNetworks"] = @NO;
		copt[@"EnableNonbondedNetworks"] = @NO;
	} else if (!strncmp(mode, "plist_", 6)) {
		NSDictionary *pl = !strcmp(mode, "plist_nested")
			? @{@"CompilerOptions" : @{@"DisableBondedNetworks" : @NO, @"EnableNonbondedNetworks" : @NO},
			    @"DisableBondedNetworks" : @NO, @"EnableNonbondedNetworks" : @NO}
			: @{@"DisableBondedNetworks" : @NO, @"EnableNonbondedNetworks" : @NO};
		optPlist = [NSPropertyListSerialization dataWithPropertyList:pl format:NSPropertyListXMLFormat_v1_0 options:0 error:&e];
	}

	BOOL passDescPlist = (!strcmp(mode, "plist_desc") || !strcmp(mode, "plist_nested") || !strcmp(mode, "plist_both"));
	id desc = MSG(id, Class, SEL, id, id, id)(D, @selector(modelWithMILText:weights:optionsPlist:),
		milData, weights, passDescPlist ? optPlist : nil);
	id mdl = MSG(id, Class, SEL, id)(IM, @selector(inMemoryModelWithDescriptor:), desc);
	NSString *hx = MSG(id, id, SEL)(mdl, @selector(hexStringIdentifier));
	NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
	[NSFileManager.defaultManager createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
	[milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
	if (wb) [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
	if ((!strcmp(mode, "plist_file") || !strcmp(mode, "plist_both")) && optPlist) {
		[optPlist writeToFile:[td stringByAppendingPathComponent:@"compiler_options.plist"] atomically:YES];
		copt[K("kANEFCompilerOptionsFilenameKey")] = @"compiler_options.plist";
	} else if (!strcmp(mode, "plist_net") && optPlist) {
		[optPlist writeToFile:[td stringByAppendingPathComponent:@"net_options.plist"] atomically:YES];
		copt[K("kANEFCompilerOptionsFilenameKey")] = @"net_options.plist";
	}

	uint64_t t0 = mach_absolute_time();
	if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(compileWithQoS:options:error:), qDef, copt, &e)) {
		printf("MODE %-14s hx=%.10s COMPILE FAILED: %s\n", mode, hx.UTF8String, e.localizedDescription.UTF8String);
		return 1;
	}
	double compMs = us(mach_absolute_time() - t0) / 1e3;
	// Drop our local weight NSData copy before load so wired/proc deltas reflect only ANE/aned state
	wb = nil; weights = nil;
	MemSnap mComp = snapMem();

	uint64_t t1 = mach_absolute_time();
	if (!MSG(BOOL, id, SEL, unsigned, id, NSError **)(mdl, @selector(loadWithQoS:options:error:), qDef, @{}, &e)) {
		printf("MODE %-14s hx=%.10s LOAD FAILED: %s\n", mode, hx.UTF8String, e.localizedDescription.UTF8String);
		return 1;
	}
	double loadMs = us(mach_absolute_time() - t1) / 1e3;

	IOSurfaceRef inS = makeSurface(81920), outS = makeSurface(81920);
	fillSurfaceF16(inS, 0x3C00);
	id inO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), inS);
	id outO = MSG(id, Class, SEL, IOSurfaceRef)(AIO, @selector(objectWithIOSurface:), outS);
	id req = MSG(id, Class, SEL, id, id, id, id, id, id, id)(AR,
		@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
		@[ inO ], @[ @0 ], @[ outO ], @[ @0 ], nil, nil, @0);
	id aneModel = MSG(id, id, SEL)(mdl, @selector(model));
	MSG(BOOL, id, SEL, id, BOOL, NSError **)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &e);
	MemSnap mLoad = snapMem();

	for (int i = 0; i < 20; i++)
		MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), aneModel, @{}, req, qUI, &e);
	double *v = malloc(sizeof(double) * iters);
	for (int i = 0; i < iters; i++) {
		uint64_t s = mach_absolute_time();
		MSG(BOOL, id, SEL, id, id, id, unsigned, NSError **)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), aneModel, @{}, req, qUI, &e);
		v[i] = us(mach_absolute_time() - s);
	}
	qsort(v, iters, sizeof(double), cmpd);
	MemSnap mEval = snapMem();

	MSG(void, id, SEL, id)(mdl, @selector(unmapIOSurfacesWithRequest:), req);
	MSG(BOOL, id, SEL, unsigned, NSError **)(mdl, @selector(unloadWithQoS:error:), qDef, &e);
	usleep(300000);
	MemSnap mUnl = snapMem();

	printf("MODE %-12s hx=%.10s comp %5.0fms load %4.0fms med %7.1fus (p10 %6.1f p90 %6.1f)\n"
	       "  wired: base=%.0f comp=%+6.1f load=%+6.1f eval=%+6.1f unl=%+6.1f MiB | "
	       "ext: comp=%+6.1f load=%+6.1f eval=%+6.1f unl=%+6.1f | proc: load=%+5.1f unl=%+5.1f\n",
	       mode, hx.UTF8String, compMs, loadMs, v[iters / 2], v[iters / 10], v[iters * 9 / 10],
	       m0.wired, mComp.wired - m0.wired, mLoad.wired - m0.wired, mEval.wired - m0.wired, mUnl.wired - m0.wired,
	       mComp.ext - m0.ext, mLoad.ext - m0.ext, mEval.ext - m0.ext, mUnl.ext - m0.ext,
	       mLoad.proc - m0.proc, mUnl.proc - m0.proc);
	fflush(stdout);
	free(v);
	CFRelease(inS); CFRelease(outS);
	return 0;
}

static int testCoreAIRdma(const char *dylibPath, const char *devName) {
	void *dl = dlopen(dylibPath, RTLD_NOW);
	if (!dl) { printf("COREAI_RDMA dlopen(%s) failed: %s\n", dylibPath, dlerror()); return 1; }
	typedef void *(*create_fn)(int32_t, int32_t, const int64_t *, const int64_t *, char *, int32_t);
	typedef void *(*addr_fn)(void *);
	create_fn cai_buffer_create = (create_fn)dlsym(dl, "cai_buffer_create");
	addr_fn cai_buffer_address = (addr_fn)dlsym(dl, "cai_buffer_address");
	if (!cai_buffer_create || !cai_buffer_address) { printf("COREAI_RDMA missing symbols\n"); return 1; }
	int64_t shape[4] = {1, 5120, 1, 8}, strides[4] = {5120 * 8, 8, 8, 1};
	char err[1024] = {0};
	void *buf = cai_buffer_create(0, 4, shape, strides, err, sizeof err);
	if (!buf) { printf("COREAI_RDMA cai_buffer_create failed: %s\n", err); return 1; }
	void *ptr = cai_buffer_address(buf);

	int n = 0;
	struct ibv_device **devList = ibv_get_device_list(&n), *dev = NULL;
	for (int i = 0; devList && i < n; i++) if (!strcmp(ibv_get_device_name(devList[i]), devName)) dev = devList[i];
	if (!dev) { printf("COREAI_RDMA dev=%s not found\n", devName); return 1; }
	struct ibv_context *ctx = ibv_open_device(dev);
	struct ibv_pd *pd = ctx ? ibv_alloc_pd(ctx) : NULL;
	struct ibv_mr *mr = pd ? ibv_reg_mr(pd, ptr, 81920, IBV_ACCESS_LOCAL_WRITE) : NULL;
	int e = mr ? 0 : errno;
	printf("COREAI_RDMA dev=%s ptr=%p size=81920 -> %s (errno=%d %s)\n",
	       devName, ptr, mr ? "OK" : "FAILED", e, e ? strerror(e) : "ok");
	if (mr) ibv_dereg_mr(mr);
	if (pd) ibv_dealloc_pd(pd);
	if (ctx) ibv_close_device(ctx);
	ibv_free_device_list(devList);
	return mr ? 0 : 1;
}

int main(int argc, char **argv) {
	@autoreleasepool {
		mach_timebase_info(&tb);
		dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
		if (argc < 2) {
			fprintf(stderr, "usage: %s --keys | --mode <default|nonbonded|copt_direct|plist_desc|plist_file|plist_net|plist_both|plist_nested> MODEL.mlmodelc [iters]\n"
			                "       %s --coreai-rdma /path/to/libcoreai_bridge.dylib rdma_en2\n", argv[0], argv[0]);
			return 1;
		}
		if (!strcmp(argv[1], "--keys")) {
			const char *syms[] = {
				"kANEFDisableBondedNetworksKey", "kANEFCompilerOptionsFilenameKey",
				"kANEFEnableNonbondedNetworksKey", "kANEFModelLoadOptionKey",
				"kANEFSkipPreparePhaseKey", "kANEFMemoryMapToURLKey", NULL
			};
			for (int i = 0; syms[i]; i++) {
				void **p = dlsym(RTLD_DEFAULT, syms[i]);
				printf("KEY %-36s = %s\n", syms[i], p && *p ? ((__bridge NSString *)*p).UTF8String : "(null)");
			}
			return 0;
		}
		if (!strcmp(argv[1], "--coreai-rdma") && argc >= 4) return testCoreAIRdma(argv[2], argv[3]);
		if (!strcmp(argv[1], "--mode") && argc >= 4) {
			int iters = argc >= 5 ? atoi(argv[4]) : 300;
			return runMode(@(argv[3]), argv[2], iters);
		}
		return 1;
	}
}
