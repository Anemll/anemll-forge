#pragma once
#import <Foundation/Foundation.h>

typedef void (^Qwen4LogCallback)(NSString *line);

void qwen4_run_ios_benchmark(Qwen4LogCallback log_cb);
