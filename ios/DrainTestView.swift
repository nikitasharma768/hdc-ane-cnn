// DrainTestView.swift  (Apple Watch battery-drain energy test, version 1.1, Dec 2026)
//
// Runs ONE setting (model + compute unit + batch size) nonstop for a fixed
// time and logs the battery level every minute, so energy can be estimated:
//   energy (J) = (battery % used - idle % used) / 100 * capacity (mWh) * 3.6
//
// Finds any folder in the app that contains meta.json (e.g. Datasets/mnist) and
// loads <folder>/<MODEL>/<MODEL>_Batch<b>_Inference.mlmodelc
//
// Open it from ContentView with:
//   NavigationLink("Drain test") { DrainTestView() }
// ASCII only.

import SwiftUI
import CoreML
import WatchKit
import Combine

// ---------- keeps the app running in the background (Physical Therapy session, up to 1 hour) ----------
final class DrainRuntime: NSObject, WKExtendedRuntimeSessionDelegate {
    private var session: WKExtendedRuntimeSession?
    func start() {
        let s = WKExtendedRuntimeSession()
        s.delegate = self
        s.start()
        session = s
    }
    func stop() { session?.invalidate(); session = nil }
    func extendedRuntimeSessionDidStart(_ s: WKExtendedRuntimeSession) {}
    func extendedRuntimeSessionWillExpire(_ s: WKExtendedRuntimeSession) {}
    func extendedRuntimeSession(_ s: WKExtendedRuntimeSession,
                                didInvalidateWith reason: WKExtendedRuntimeSessionInvalidationReason,
                                error: Error?) {}
}

// ---------- test runner ----------
@MainActor
final class DrainVM: ObservableObject {
    @Published var dataset = "mnist"
    @Published var model = "HDC"           // "HDC", "CNN" or "IDLE"
    @Published var unit = "ane"            // "cpu", "gpu", "ane"
    @Published var batch = 256
    @Published var minutes = 45
    @Published var status = "Ready. Charge to 100%, unplug, then Start."
    @Published var running = false
    @Published var lastLine = ""

    private let runtime = DrainRuntime()
    private var stopFlag = false
    private var csv = ""

    // Every folder in the app bundle or Documents that holds a meta.json
    var datasetFolders: [String: URL] {
        var out: [String: URL] = [:]
        let roots = [Bundle.main.resourceURL,
                     FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first]
        for case let root? in roots {
            guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) else { continue }
            for case let url as URL in e where url.lastPathComponent == "meta.json" {
                let dir = url.deletingLastPathComponent()
                out[dir.lastPathComponent] = dir
            }
        }
        return out
    }

    var availableDatasets: [String] {
        let names = datasetFolders.keys.sorted()
        return names.isEmpty ? ["mnist"] : names
    }

    var csvURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("drain_results.csv")
    }

    func battery() -> Double {
        WKInterfaceDevice.current().isBatteryMonitoringEnabled = true
        return Double(WKInterfaceDevice.current().batteryLevel) * 100.0
    }

    func start() {
        guard !running else { return }
        running = true
        stopFlag = false
        runtime.start()
        Task { await run() }
    }

    func stop() { stopFlag = true }

    private func saveCSV() {
        try? csv.write(to: csvURL, atomically: true, encoding: .utf8)
    }

    private func logLine(minute: Int, passes: Int, images: Int, elapsed: Double) {
        let b = battery()
        csv += "\(dataset),\(model),\(unit),\(batch),\(minute),\(String(format: "%.0f", b)),\(passes),\(images),\(String(format: "%.0f", elapsed))\n"
        saveCSV()
        lastLine = "min \(minute): \(String(format: "%.0f", b))%, \(images) images"
    }

    private func run() async {
        let device = WKInterfaceDevice.current()
        csv = "# device: \(device.model) watchOS \(device.systemVersion)\n"
        csv += "dataset,model,unit,batch,minute,battery_pct,passes,images,elapsed_s\n"
        var passes = 0
        var images = 0
        var nextLog = 0.0
        let t0 = Date()

        do {
            var mlModel: MLModel? = nil
            var X: [Float] = []
            var n = 0
            var f = 0

            if model != "IDLE" {
                guard let dsURL = datasetFolders[dataset] else {
                    throw NSError(domain: "drain", code: 1,
                                  userInfo: [NSLocalizedDescriptionKey: "dataset folder not found"])
                }
                let metaData = try Data(contentsOf: dsURL.appendingPathComponent("meta.json"))
                let meta = (try JSONSerialization.jsonObject(with: metaData) as? [String: Any]) ?? [:]
                n = meta["n"] as? Int ?? 0
                f = meta["features"] as? Int ?? 0
                let raw = try Data(contentsOf: dsURL.appendingPathComponent("test_X.f32"))
                X = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let modelURL = dsURL.appendingPathComponent(model)
                    .appendingPathComponent("\(model)_Batch\(batch)_Inference.mlmodelc")
                let cfg = MLModelConfiguration()
                if unit == "cpu" {
                    cfg.computeUnits = .cpuOnly
                } else if unit == "gpu" {
                    cfg.computeUnits = .cpuAndGPU
                } else {
                    cfg.computeUnits = .cpuAndNeuralEngine
                }
                mlModel = try MLModel(contentsOf: modelURL, configuration: cfg)
                if n == 0 || f == 0 {
                    throw NSError(domain: "drain", code: 2,
                                  userInfo: [NSLocalizedDescriptionKey: "meta.json missing n or features"])
                }
            }
            status = "Running \(model) \(unit) b\(batch)..."

            var start = 0
            while !stopFlag {
                let elapsed = Date().timeIntervalSince(t0)
                if elapsed >= nextLog {
                    logLine(minute: Int(nextLog / 60), passes: passes, images: images, elapsed: elapsed)
                    nextLog += 60
                }
                if elapsed >= Double(minutes * 60) { break }

                if let m = mlModel {
                    let arr = try MLMultiArray(shape: [NSNumber(value: batch), NSNumber(value: f)],
                                               dataType: .float32)
                    let p = arr.dataPointer.bindMemory(to: Float.self, capacity: batch * f)
                    X.withUnsafeBufferPointer { buf in
                        for r in 0..<batch {
                            let src = ((start + r) % n) * f
                            for j in 0..<f {
                                p[r * f + j] = buf[src + j]
                            }
                        }
                    }
                    let input = try MLDictionaryFeatureProvider(
                        dictionary: ["X": MLFeatureValue(multiArray: arr)])
                    _ = try await m.prediction(from: input)
                    start = (start + batch) % n
                    images += batch
                    if start < batch { passes += 1 }
                    await Task.yield()
                } else {
                    try await Task.sleep(nanoseconds: 1_000_000_000)   // idle run: do nothing
                }
            }
            status = "Done. Battery \(String(format: "%.0f", battery()))%. Share the CSV."
        } catch {
            status = "Error: \(error.localizedDescription)"
        }
        saveCSV()
        runtime.stop()
        running = false
        WKInterfaceDevice.current().play(.success)
    }
}

// ---------- screen ----------
struct DrainTestView: View {
    @StateObject private var vm = DrainVM()

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 6) {
                Text("Drain test").font(.headline)
                Picker("Dataset", selection: $vm.dataset) {
                    ForEach(vm.availableDatasets, id: \.self) { name in
                        Text(name).tag(name)
                    }
                }
                Picker("Model", selection: $vm.model) {
                    Text("HDC").tag("HDC")
                    Text("CNN").tag("CNN")
                    Text("Idle").tag("IDLE")
                }
                Picker("Unit", selection: $vm.unit) {
                    Text("CPU").tag("cpu")
                    Text("GPU").tag("gpu")
                    Text("ANE").tag("ane")
                }
                Picker("Batch", selection: $vm.batch) {
                    ForEach([2, 32, 256], id: \.self) { b in
                        Text("\(b)").tag(b)
                    }
                }
                Picker("Minutes", selection: $vm.minutes) {
                    ForEach([5, 15, 30, 45, 55], id: \.self) { m in
                        Text("\(m)").tag(m)
                    }
                }
                Text("Battery now: \(String(format: "%.0f", vm.battery()))%").font(.footnote)
                if vm.running {
                    Button("Stop") { vm.stop() }.tint(.red)
                } else {
                    Button("Start") { vm.start() }.tint(.green)
                }
                Text(vm.status).font(.footnote)
                Text(vm.lastLine).font(.footnote).foregroundStyle(.secondary)
                ShareLink(item: (try? String(contentsOf: vm.csvURL, encoding: .utf8)) ?? "No results yet") { Text("Share drain CSV") }
            }
        }
    }
}