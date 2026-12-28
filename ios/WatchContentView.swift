// WatchContentView.swift
// HDC vs CNN benchmark app for Apple Watch.
//
// Same test code as the iPhone/iPad app (ContentView.swift version 2.1):
// warm-up pass, N timed passes with "total" and "predict-only" timers,
// optional power hold. Differences for the Watch:
//   - watchOS has no Files app, so the dataset folders are built into the
//     app: add a folder named "Datasets" (containing digits, mnist, ...)
//     to the Watch target as a FOLDER REFERENCE (blue folder).
//   - An extended runtime session keeps the tests running when the screen
//     turns off. Needs the "Background Modes" capability with session type
//     "Physical therapy" (limit: 1 hour per run).
//   - "Max batch" skips large batch sizes that can run out of memory.
//   - Results are saved after every test, so a crash keeps what finished.

import SwiftUI
import CoreML
import WatchKit

// MARK: - Data

struct Meta: Decodable, Sendable {
    let dataset: String
    let n: Int
    let features: Int
    let classes: Int
    let cnn_acc_subset: Double?
    let hdc_acc_subset: Double?
}

struct TestSet: Sendable {
    let meta: Meta
    let x: [Float]    // n * features, row-major
    let y: [Int32]    // n
}

func loadMeta(folder: URL) -> Meta? {
    guard let data = try? Data(contentsOf: folder.appendingPathComponent("meta.json")) else { return nil }
    return try? JSONDecoder().decode(Meta.self, from: data)
}

func loadTestSet(folder: URL) throws -> TestSet {
    guard let meta = loadMeta(folder: folder) else {
        throw benchError("Could not read meta.json in \(folder.lastPathComponent)")
    }
    let xData = try Data(contentsOf: folder.appendingPathComponent("test_X.f32"))
    let yData = try Data(contentsOf: folder.appendingPathComponent("test_y.i32"))
    var x = [Float](repeating: 0, count: xData.count / 4)
    var y = [Int32](repeating: 0, count: yData.count / 4)
    _ = x.withUnsafeMutableBytes { xData.copyBytes(to: $0) }
    _ = y.withUnsafeMutableBytes { yData.copyBytes(to: $0) }
    guard x.count == meta.n * meta.features, y.count == meta.n else {
        throw benchError("Test data size does not match meta.json")
    }
    return TestSet(meta: meta, x: x, y: y)
}

func benchError(_ message: String) -> NSError {
    NSError(domain: "Bench", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func batchSize(from url: URL) -> Int? {
    let name = url.deletingPathExtension().lastPathComponent
    guard let r = name.range(of: "Batch") else { return nil }
    return Int(name[r.upperBound...].prefix(while: { $0.isNumber }))
}

func computeUnits(_ unit: String) -> MLComputeUnits {
    switch unit {
    case "cpu": return .cpuOnly
    case "gpu": return .cpuAndGPU
    default: return .cpuAndNeuralEngine
    }
}

func deviceID() -> String {
    var info = utsname()
    uname(&info)
    let machine = withUnsafeBytes(of: &info.machine) { raw in
        String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
    return "\(machine) \(WKInterfaceDevice.current().systemName) \(WKInterfaceDevice.current().systemVersion)"
}

// MARK: - One pass over the test set

struct PassResult {
    var correct = 0
    var predictNs: UInt64 = 0
}

func runPass(model: MLModel, inputName: String, outputName: String,
             data: TestSet, batchSize: Int) throws -> PassResult {
    let n = data.meta.n
    let f = data.meta.features
    var result = PassResult()
    var start = 0

    while start < n {
        let current = min(batchSize, n - start)
        // Free Core ML's temporary objects after every batch. Without this,
        // long power holds at small batch sizes run out of memory and crash.
        try autoreleasepool {

        // Fill input: copy `current` rows, zero the padding rows
        let input = try MLMultiArray(shape: [NSNumber(value: batchSize), NSNumber(value: f)],
                                     dataType: .float32)
        let dst = input.dataPointer.bindMemory(to: Float.self, capacity: batchSize * f)
        data.x.withUnsafeBufferPointer { src in
            dst.update(from: src.baseAddress! + start * f, count: current * f)
        }
        if current < batchSize {
            (dst + current * f).update(repeating: 0, count: (batchSize - current) * f)
        }
        let provider = try MLDictionaryFeatureProvider(
            dictionary: [inputName: MLFeatureValue(multiArray: input)])

        // Predict (timed separately)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let prediction = try model.prediction(from: provider)
        result.predictNs += DispatchTime.now().uptimeNanoseconds - t0

        // Argmax
        guard let out = prediction.featureValue(for: outputName)?.multiArrayValue else {
            throw benchError("Missing output \(outputName)")
        }
        let classes = out.shape[1].intValue
        let s0 = out.strides[0].intValue
        let s1 = out.strides[1].intValue
        for i in 0..<current {
            var best = -Double.greatestFiniteMagnitude
            var predicted = 0
            for j in 0..<classes {
                let index = i * s0 + j * s1
                let v: Double
                switch out.dataType {
                case .float32: v = Double(out.dataPointer.assumingMemoryBound(to: Float.self)[index])
                case .float16: v = Double(out.dataPointer.assumingMemoryBound(to: Float16.self)[index])
                case .double:  v = out.dataPointer.assumingMemoryBound(to: Double.self)[index]
                default:       v = out[index].doubleValue
                }
                if v > best {
                    best = v
                    predicted = j
                }
            }
            if predicted == Int(data.y[start + i]) { result.correct += 1 }
        }
        }
        start += current
    }
    return result
}

// MARK: - Results

struct ResultRow: Identifiable, Sendable {
    let id = UUID()
    let dataset: String
    let model: String
    let unit: String
    let batch: Int
    let samples: Int
    let totalMs: Double
    let predictMs: Double
    let accuracy: Double
    let timedRuns: Int
    let holdStart: Date?
    let holdEnd: Date?
    let holdRuns: Int
}

// MARK: - Benchmark runner

func runBenchmarks(folder: URL, models: [String], units: [String], runs: Int, holdSeconds: Double,
                   maxBatch: Int = 2048,
                   status: @escaping @Sendable (String) async -> Void,
                   result: @escaping @Sendable (ResultRow) async -> Void) async {
    let access = folder.startAccessingSecurityScopedResource()
    defer { if access { folder.stopAccessingSecurityScopedResource() } }

    let data: TestSet
    do {
        data = try loadTestSet(folder: folder)
    } catch {
        await status(error.localizedDescription)
        return
    }

    var finished = 0
    for modelName in models {
        // Find and compile this model's batch sizes
        let modelFolder = folder.appendingPathComponent(modelName)
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: modelFolder, includingPropertiesForKeys: nil) else {
            await status("No \(modelName) folder found, skipping.")
            continue
        }
        let packages = items
            .filter { $0.pathExtension == "mlpackage" }
            .compactMap { url -> (Int, URL)? in batchSize(from: url).map { ($0, url) } }
            .filter { $0.0 <= maxBatch }
            .sorted { $0.0 < $1.0 }

        var compiled: [(Int, URL)] = []
        for (b, url) in packages {
            await status("\(modelName): compiling batch \(b)...")
            do {
                let compiledURL = try await MLModel.compileModel(at: url)
                compiled.append((b, compiledURL))
            } catch {
                await status("\(modelName) batch \(b) failed to compile: \(error.localizedDescription)")
            }
        }

        for unit in units {
            for (b, compiledURL) in compiled {
                let label = "\(modelName) \(unit.uppercased()) batch \(b)"
                do {
                    let config = MLModelConfiguration()
                    config.computeUnits = computeUnits(unit)
                    let model = try MLModel(contentsOf: compiledURL, configuration: config)
                    guard let inputName = model.modelDescription.inputDescriptionsByName.keys.first,
                          let outputName = model.modelDescription.outputDescriptionsByName.keys.first else {
                        throw benchError("Could not read model input/output names")
                    }

                    await status("\(label): warming up...")
                    _ = try runPass(model: model, inputName: inputName, outputName: outputName,
                                    data: data, batchSize: b)

                    await status("\(label): \(runs) timed runs...")
                    var totalNs: UInt64 = 0
                    var predictNs: UInt64 = 0
                    var correct = 0
                    for _ in 0..<runs {
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        let pass = try runPass(model: model, inputName: inputName, outputName: outputName,
                                               data: data, batchSize: b)
                        totalNs += DispatchTime.now().uptimeNanoseconds - t0
                        predictNs += pass.predictNs
                        correct += pass.correct
                    }

                    var holdStart: Date? = nil
                    var holdEnd: Date? = nil
                    var holdRuns = 0
                    if holdSeconds > 0 {
                        await status("\(label): power hold \(Int(holdSeconds)) s...")
                        try await Task.sleep(nanoseconds: 2_000_000_000)
                        let start = Date()
                        while Date().timeIntervalSince(start) < holdSeconds {
                            _ = try runPass(model: model, inputName: inputName, outputName: outputName,
                                            data: data, batchSize: b)
                            holdRuns += 1
                        }
                        holdStart = start
                        holdEnd = Date()
                        try await Task.sleep(nanoseconds: 2_000_000_000)
                    }

                    await result(ResultRow(
                        dataset: data.meta.dataset, model: modelName, unit: unit, batch: b,
                        samples: data.meta.n,
                        totalMs: Double(totalNs) / Double(runs) / 1_000_000,
                        predictMs: Double(predictNs) / Double(runs) / 1_000_000,
                        accuracy: Double(correct) / Double(data.meta.n * runs) * 100,
                        timedRuns: runs, holdStart: holdStart, holdEnd: holdEnd, holdRuns: holdRuns))
                    finished += 1
                } catch {
                    await status("\(label) failed: \(error.localizedDescription)")
                }
            }
        }
    }
    await status("Done. \(finished) tests finished.")
}


// MARK: - Keep running while the screen is off

final class RuntimeKeeper: NSObject, WKExtendedRuntimeSessionDelegate {
    private var session: WKExtendedRuntimeSession?

    func start() {
        let s = WKExtendedRuntimeSession()
        s.delegate = self
        s.start()
        session = s
    }

    func stop() {
        session?.invalidate()
        session = nil
    }

    func extendedRuntimeSessionDidStart(_ extendedRuntimeSession: WKExtendedRuntimeSession) {}
    func extendedRuntimeSessionWillExpire(_ extendedRuntimeSession: WKExtendedRuntimeSession) {}
    func extendedRuntimeSession(_ extendedRuntimeSession: WKExtendedRuntimeSession,
                                didInvalidateWith reason: WKExtendedRuntimeSessionInvalidationReason,
                                error: Error?) {}
}

// MARK: - View model

func savedResultsURL() -> URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("latest_results.csv")
}

@MainActor
final class WatchBenchViewModel: ObservableObject {
    @Published var datasets: [String] = []
    @Published var dataset = ""
    @Published var runs = 20
    @Published var holdSeconds: Double = 0
    @Published var maxBatch = 2048
    @Published var useCNN = true
    @Published var useHDC = true
    @Published var useCPU = true
    @Published var useGPU = true
    @Published var useANE = true
    @Published var isRunning = false
    @Published var status = "Pick a dataset, then Run."
    @Published var results: [ResultRow] = []
    @Published var savedCSV: String = ""

    private let keeper = RuntimeKeeper()

    var datasetsRoot: URL? { Bundle.main.url(forResource: "Datasets", withExtension: nil) }

    init() {
        if let root = datasetsRoot,
           let items = try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
            datasets = items
                .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("meta.json").path) }
                .map { $0.lastPathComponent }
                .sorted()
        }
        dataset = datasets.first ?? ""
        if datasets.isEmpty {
            status = "No Datasets folder in the app. Add it as a folder reference."
        }
        savedCSV = (try? String(contentsOf: savedResultsURL(), encoding: .utf8)) ?? ""
    }

    var csv: String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        f.timeZone = .current
        var text = "# device: \(deviceID())\n"
        text += "dataset,model,unit,batch,samples,avg_total_ms,avg_predict_ms,accuracy_pct,"
        text += "timed_runs,hold_start,hold_end,hold_runs\n"
        for r in results {
            let hs = r.holdStart.map { f.string(from: $0) } ?? ""
            let he = r.holdEnd.map { f.string(from: $0) } ?? ""
            text += "\(r.dataset),\(r.model),\(r.unit),\(r.batch),\(r.samples),"
            text += "\(String(format: "%.3f", r.totalMs)),\(String(format: "%.3f", r.predictMs)),"
            text += "\(String(format: "%.2f", r.accuracy)),\(r.timedRuns),\(hs),\(he),\(r.holdRuns)\n"
        }
        return text
    }

    func addResult(_ row: ResultRow) {
        results.append(row)
        let text = csv
        try? text.write(to: savedResultsURL(), atomically: true, encoding: .utf8)
        savedCSV = text
        print(String(format: "%@ %@ %@ b%d  total %.3f ms  predict %.3f ms  acc %.2f%%",
                     row.dataset, row.model, row.unit, row.batch, row.totalMs, row.predictMs, row.accuracy))
    }

    func start() {
        guard let root = datasetsRoot, !dataset.isEmpty else { return }
        let folder = root.appendingPathComponent(dataset)
        var models: [String] = []
        if useCNN { models.append("CNN") }
        if useHDC { models.append("HDC") }
        var units: [String] = []
        if useCPU { units.append("cpu") }
        if useGPU { units.append("gpu") }
        if useANE { units.append("ane") }
        guard !models.isEmpty, !units.isEmpty else { return }

        let runs = self.runs
        let hold = self.holdSeconds
        let maxBatch = self.maxBatch
        let vm = self
        isRunning = true
        results = []
        keeper.start()

        Task.detached(priority: .userInitiated) {
            await runBenchmarks(
                folder: folder, models: models, units: units, runs: runs, holdSeconds: hold,
                maxBatch: maxBatch,
                status: { msg in await MainActor.run { vm.status = msg } },
                result: { row in await MainActor.run { vm.addResult(row) } }
            )
            await MainActor.run {
                vm.isRunning = false
                vm.keeper.stop()
                WKInterfaceDevice.current().play(.success)
            }
        }
    }
}

// MARK: - Screen

struct ContentView: View {
    @StateObject private var vm = WatchBenchViewModel()

    var body: some View {
        NavigationStack {
            List {
                Section("Dataset") {
                    Picker("Dataset", selection: $vm.dataset) {
                        ForEach(vm.datasets, id: \.self) { Text($0).tag($0) }
                    }
                }

                Section("Settings") {
                    Toggle("CNN", isOn: $vm.useCNN)
                    Toggle("HDC", isOn: $vm.useHDC)
                    Toggle("CPU", isOn: $vm.useCPU)
                    Toggle("GPU", isOn: $vm.useGPU)
                    Toggle("Neural Engine", isOn: $vm.useANE)
                    Stepper("Runs: \(vm.runs)", value: $vm.runs, in: 5...100, step: 5)
                    Stepper("Hold: \(Int(vm.holdSeconds)) s", value: $vm.holdSeconds, in: 0...30, step: 5)
                    Picker("Max batch", selection: $vm.maxBatch) {
                        ForEach([64, 128, 256, 512, 1024, 2048], id: \.self) { Text("\($0)").tag($0) }
                    }
                }
                .disabled(vm.isRunning)

                Section("Run") {
                    Button(vm.isRunning ? "Running..." : "Run all tests") { vm.start() }
                        .disabled(vm.isRunning || vm.dataset.isEmpty)
                    Text(vm.status).font(.footnote)
                }

                if !vm.results.isEmpty {
                    Section("Results (total / predict ms)") {
                        ForEach(vm.results) { r in
                            VStack(alignment: .leading) {
                                Text("\(r.model) \(r.unit.uppercased()) b\(r.batch)").font(.footnote)
                                Text(String(format: "%.2f / %.2f  %.1f%%", r.totalMs, r.predictMs, r.accuracy))
                                    .font(.footnote)
                                    .monospacedDigit()
                            }
                        }
                    }
                }

                if !vm.savedCSV.isEmpty {
                    Section("Export") {
                        ShareLink(item: vm.savedCSV) {
                            Label("Share saved CSV", systemImage: "square.and.arrow.up")
                        }
                    }
                }
            }
            .navigationTitle("HDC vs CNN")
        }
    }
}
