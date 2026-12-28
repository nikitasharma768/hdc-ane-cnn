// DrainTestView.swift  (Apple Watch battery-drain energy test, version 1.0 (Dec 2026))
//
// Runs ONE setting (model + compute unit + batch size) nonstop for a fixed
// time and logs the battery level every minute, so energy can be estimated:
//   energy (J) = (battery % used - idle % used) / 100 * capacity (mWh) * 3.6
//
// Uses the datasets already bundled in the Watch app:
//   Datasets/<dataset>/meta.json, test_X.f32, <MODEL>/<MODEL>_Batch<b>_Inference.mlmodelc
//
// Add this file to the Watch App target, then open it from ContentView with:
//   NavigationLink("Drain test") { DrainTestView() }
// ASCII only.

import SwiftUI
import CoreML
import WatchKit
import Combine

// ---------- keeps the app running in the background (1-hour limit) ----------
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

    // Finds every folder in the app bundle (or Documents) that holds a meta.json,
    // so it works whatever the bundled folder is called.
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
        WKInterfaceDevice.current().isBatteryMonitoringEnabled = true
        let ds = dataset, mdl = model, u = unit, b = batch, mins = minutes
        Task.detached(priority: .userInitiated) { [weak self] in
            await self?.run(dataset: ds, model: mdl, unit: u, batch: b, minutes: mins)
        }
    }

    func stop() { stopFlag = true }

    private func setStatus(_ s: String) async { await MainActor.run { self.status = s } }

    private func run(dataset: String, model: String, unit: String, batch: Int, minutes: Int) async {
        let device = WKInterfaceDevice.current()
        csv = "# device: \(device.model) watchOS \(device.systemVersion)\n"
        csv += "dataset,model,unit,batch,minute,battery_pct,passes,images,elapsed_s\n"
        var passes = 0, images = 0
        let t0 = Date()
        var nextLog = 0.0

        do {
            var mlModel: MLModel? = nil
            var X: [Float] = [], n = 0, f = 0
            if model != "IDLE" {
                guard let dsURL = datasetFolders[dataset] else {
                    throw NSError(domain: "drain", code: 1,
                                  userInfo: [NSLocalizedDescriptionKey: "dataset folder not found"])
                }
                let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: dsURL.appendingPathComponent("meta.json"))) as? [String: Any] ?? [:]
                n = meta["n"] as? Int ?? 0
                f = meta["features"] as? Int ?? 0
                let raw = try Data(contentsOf: dsURL.appendingPathComponent("test_X.f32"))
                X = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let base = dsURL.appendingPathComponent(model)
                    .appendingPathComponent("\(model)_Batch\(batch)_Inference")
                var modelURL = base.appendingPathExtension("mlmodelc")
                if !FileManager.default.fileExists(atPath: modelURL.path) {
                    // fall back to compiling an .mlpackage on the watch
                    modelURL = try await MLModel.compileModel(at: base.appendingPathExtension("mlpackage"))
                }
                let cfg = MLModelConfiguration()
                cfg.computeUnits = unit == "cpu" ? .cpuOnly : (unit == "gpu" ? .cpuAndGPU : .cpuAndNeuralEngine)
                mlModel = try MLModel(contentsOf: modelURL, configuration: cfg)
            }
            await setStatus("Running \(model) \(unit) b\(batch)...")

            var start = 0
            while !stopFlag {
                let elapsed = Date().timeIntervalSince(t0)
                if elapsed >= nextLog {
                    let line = "\(dataset),\(model),\(unit),\(batch),\(Int(nextLog / 60)),\(String(format: "%.0f", battery())),\(passes),\(images),\(String(format: "%.0f", elapsed))\n"
                    csv += line
                    try? csv.write(to: csvURL, atomically: true, encoding: .utf8)
                    await MainActor.run { self.lastLine = "min \(Int(nextLog / 60)): \(String(format: "%.0f", self.battery()))%, \(images) images" }
                    nextLog += 60
                }
                if elapsed >= Double(minutes * 60) { break }

                if let m = mlModel {
                    try autoreleasepool {
                        let arr = try MLMultiArray(shape: [NSNumber(value: batch), NSNumber(value: f)], dataType: .float32)
                        let p = arr.dataPointer.bindMemory(to: Float.self, capacity: batch * f)
                        for r in 0..<batch {
                            let src = ((start + r) % n) * f
                            X.withUnsafeBufferPointer { buf in
                                (p + r * f).update(from: buf.baseAddress! + src, count: f)
                            }
                        }
                        let input = try MLDictionaryFeatureProvider(dictionary: ["X": MLFeatureValue(multiArray: arr)])
                        _ = try m.prediction(from: input)
                    }
                    start = (start + batch) % n
                    images += batch
                    if start < batch { passes += 1 }
                } else {
                    try await Task.sleep(nanoseconds: 1_000_000_000)   // idle run: do nothing
                }
            }
            await setStatus("Done. Battery \(String(format: "%.0f", battery()))%. Share the CSV.")
        } catch {
            await setStatus("Error: \(error.localizedDescription)")
        }
        try? csv.write(to: csvURL, atomically: true, encoding: .utf8)
        runtime.stop()
        await MainActor.run { self.running = false }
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
                    ForEach(vm.availableDatasets, id: \.self) { Text($0).tag($0) }
                }
                Picker("Model", selection: $vm.model) {
                    Text("HDC").tag("HDC"); Text("CNN").tag("CNN"); Text("Idle").tag("IDLE")
                }
                Picker("Unit", selection: $vm.unit) {
                    Text("CPU").tag("cpu"); Text("GPU").tag("gpu"); Text("ANE").tag("ane")
                }
                Picker("Batch", selection: $vm.batch) {
                    ForEach([2, 32, 256], id: \.self) { Text("\($0)").tag($0) }
                }
                Picker("Minutes", selection: $vm.minutes) {
                    ForEach([5, 15, 30, 45, 55], id: \.self) { Text("\($0)").tag($0) }
                }
                Text("Battery now: \(String(format: "%.0f", vm.battery()))%").font(.footnote)
                if vm.running {
                    Button("Stop") { vm.stop() }.tint(.red)
                } else {
                    Button("Start") { vm.start() }.tint(.green)
                }
                Text(vm.status).font(.footnote)
                Text(vm.lastLine).font(.footnote).foregroundStyle(.secondary)
                ShareLink(item: vm.csvURL) { Text("Share drain CSV") }
            }
        }
    }
}
