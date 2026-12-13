import Network
import SwiftUI

@main
struct AmphionLiveApp: App {
    var body: some Scene { WindowGroup { TalkScreen() } }
}

final class Links: ObservableObject {
    @Published var wifi = false
    @Published var cellular = false
    private var monitors: [NWPathMonitor] = []

    init() {
        for (kind, set) in [(NWInterface.InterfaceType.wifi, { (v: Bool, s: Links) in s.wifi = v }),
                            (.cellular, { (v: Bool, s: Links) in s.cellular = v })] {
            let m = NWPathMonitor(requiredInterfaceType: kind)
            m.pathUpdateHandler = { [weak self] p in
                DispatchQueue.main.async { if let self { set(p.status == .satisfied, self) } }
            }
            m.start(queue: .global())
            monitors.append(m)
        }
    }
}
