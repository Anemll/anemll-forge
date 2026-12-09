#import <UIKit/UIKit.h>
#import "qwen4_ios_bench.h"

@interface BenchViewController : UIViewController
@property (nonatomic, strong) UITextView *textView;
@end

@implementation BenchViewController
- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = [UIColor blackColor];
    self.textView = [[UITextView alloc] initWithFrame:self.view.bounds];
    self.textView.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    self.textView.backgroundColor = [UIColor blackColor];
    self.textView.textColor = [UIColor colorWithRed:0.2 green:0.95 blue:0.4 alpha:1.0];
    self.textView.font = [UIFont monospacedSystemFontOfSize:11.0 weight:UIFontWeightRegular];
    self.textView.editable = NO;
    self.textView.text = @"Starting Qwen4-35B-A3B iOS A20 Pro Benchmark...\n";
    [self.view addSubview:self.textView];

    __weak typeof(self) weakSelf = self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        qwen4_run_ios_benchmark(^(NSString *line) {
            __strong typeof(weakSelf) s = weakSelf;
            if (!s) return;
            s.textView.text = [s.textView.text stringByAppendingFormat:@"%@\n", line];
            NSRange bottom = NSMakeRange(s.textView.text.length > 0 ? s.textView.text.length - 1 : 0, 1);
            [s.textView scrollRangeToVisible:bottom];
        });
    });
}
@end

@interface AppDelegate : UIResponder <UIApplicationDelegate>
@property (nonatomic, strong) UIWindow *window;
@end

@implementation AppDelegate
- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)launchOptions {
    [UIApplication sharedApplication].idleTimerDisabled = YES;
    self.window = [[UIWindow alloc] initWithFrame:[UIScreen mainScreen].bounds];
    self.window.rootViewController = [BenchViewController new];
    [self.window makeKeyAndVisible];
    return YES;
}
@end

int main(int argc, char *argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([AppDelegate class]));
    }
}
