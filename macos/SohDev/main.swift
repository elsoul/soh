import Cocoa
import InputMethodKit

// Entry point of the Soh development input method.
//
// The process is started by the system when the input source is selected.
// It registers an IMKServer under the connection name from Info.plist; the
// server then creates one SohInputController per client input context.

// Keep Accelerate BLAS strictly single-threaded in the IMKServer process so
// small interactive matrix multiplies execute directly on the calling thread's
// AMX unit without GCD worker thread dispatch/contention overhead.
setenv("VECLIB_MAXIMUM_THREADS", "1", 1)

let application = NSApplication.shared

// Keep this LSUIElement IMKServer process out of macOS App Nap and background
// QoS throttling so interactive Space conversions stay on performance cores
// even under normal desktop load. Released cleanly on SIGTERM exit.
let interactiveActivity = ProcessInfo.processInfo.beginActivity(
    options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
    reason: "Interactive Japanese input method conversion"
)
// Request foreground performance-core scheduling so launchd/RunningBoard does
// not keep this LSUIElement IMKServer on efficiency cores during Space conversion.
CoreSession.ensureForegroundPerformancePolicy()

guard
    let connectionName = Bundle.main.object(forInfoDictionaryKey: "InputMethodConnectionName")
        as? String
else {
    Diagnostics.startupFailed(.connectionName)
    exit(EXIT_FAILURE)
}

// Kept alive for the life of the process.
guard let server = IMKServer(name: connectionName, bundleIdentifier: Bundle.main.bundleIdentifier)
else {
    Diagnostics.startupFailed(.server)
    exit(EXIT_FAILURE)
}

// The system does not always tell a context that another input source or
// another of Soh's input modes was selected; the monitor notices it
// (contract 3.1).
InputSourceMonitor.shared.start()

// The engine is created here, before any key can arrive. This is the only
// place the dictionary file is opened (contract 4.8): the system dictionary
// from the bundle's Resources when it is there and the core accepts it, the
// dictionary built into the core otherwise.
let engine = CoreEngine.shared
Diagnostics.started(
    hostABI: SOH_ABI_VERSION, coreABI: soh_abi_version(), engineStatus: engine.status)
Diagnostics.engineCreated(engine)

// Load the bundled local small language model asynchronously on a background
// queue so startup and typing never block on model I/O (contract 4.11).
CoreLmStore.shared.startBackgroundLoad()

// Open the on-device personal learning store once at startup (falling back to
// an empty in-memory store when absent or corrupt; contract 4.12).
let learnerStore = CoreLearnerStore.shared
Diagnostics.learnerLoaded(learnerStore.learner, enabled: learnerStore.isEnabled)

// Commit any active marked text and flush pending personal learning writes
// before exiting on SIGTERM (for example from `pkill -x SohDev` or
// `install.sh`). SIGKILL and sudden crashes cannot be caught. Retained for
// the life of the process.
signal(SIGTERM, SIG_IGN)
let terminationSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
terminationSource.setEventHandler {
    terminationSource.cancel()
    InputSourceMonitor.shared.processWillTerminate {
        CoreLearnerStore.shared.flushPendingSaveSync()
        ProcessInfo.processInfo.endActivity(interactiveActivity)
        exit(EXIT_SUCCESS)
    }
}
terminationSource.resume()

application.run()
