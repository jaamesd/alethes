import AlethesKit
import SwiftUI

struct ServersSection: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var monitor: WitnessMonitor
    @LocalState private var newWitness = ""
    @LocalState private var rejected = false

    var body: some View {
        Section("Notaries") {
            ForEach(settings.witnessURLs, id: \.self) { url in
                WitnessRow(url: url, status: monitor.statuses.first { $0.url == url })
            }
            .onDelete { settings.witnessURLs.remove(atOffsets: $0) }
            HStack {
                TextField("http://host:8787", text: $newWitness)
                    .urlEntry()
                    .onSubmit(add)
                Button("Add", action: add)
                    .disabled(newWitness.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            if rejected {
                Text("That is not a usable http or https URL, or it is already in the list.")
                    .font(.footnote)
                    .foregroundStyle(.red)
            }
        }
        Section("Examiner") {
            TextField("http://host:8788", text: $settings.validatorURL).urlEntry()
        }
    }

    private func add() {
        rejected = !settings.addWitness(newWitness)
        if !rejected {
            newWitness = ""
        }
    }
}

struct WitnessRow: View {
    let url: String
    let status: WitnessStatus?

    var body: some View {
        HStack(spacing: 10) {
            Text(url.replacingOccurrences(of: "http://", with: "")).lineLimit(1).truncationMode(.middle)
            Spacer(minLength: 8)
            Text(state.0).font(.subheadline.monospacedDigit()).foregroundStyle(state.1)
        }
    }

    private var state: (String, Color) {
        switch status?.reachable {
        case true?:
            // a wrong clock spoils a recording's time, so it is worth a warning
            if let o = status?.clockOffsetMs, abs(o) > 250 { return ("clock off by \(o) ms", .orange) }
            return (status?.rttMs.map { "\($0) ms" } ?? "reachable", .secondary)
        case false?: return ("not reachable", .red)
        default: return ("checking", .secondary)
        }
    }
}
