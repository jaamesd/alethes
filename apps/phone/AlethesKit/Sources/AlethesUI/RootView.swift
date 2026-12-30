import SwiftUI

// The whole app; the Xcode target only hosts this view.
public struct AlethesRootView: View {
    @StateObject private var settings = AppSettings()
    @StateObject private var store = RecordingStore()
    @StateObject private var monitor = WitnessMonitor()
    @StateObject private var uploads = UploadManager()

    public init() {}

    public var body: some View {
        HomeView()
        .environmentObject(settings)
        .environmentObject(store)
        .environmentObject(monitor)
        .environmentObject(uploads)
    }
}
