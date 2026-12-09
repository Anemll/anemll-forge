#import <Foundation/Foundation.h>
#import "qwen4_phone_runner.h"

int main(int argc, const char *argv[]) {
    (void)argc; (void)argv;
    @autoreleasepool {
        qwen4_run_phone_verify(^(NSString *line) {
            (void)line; // emit() already prints to stdout
        });
    }
    return 0;
}
