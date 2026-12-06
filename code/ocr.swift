import Foundation
import Vision

struct Recognition: Encodable {
    let path: String
    let lines: [String]
}

var output: [Recognition] = []
for path in CommandLine.arguments.dropFirst() {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(url: URL(fileURLWithPath: path)).perform([request])
    let observations = (request.results ?? []).sorted { lhs, rhs in
        if abs(lhs.boundingBox.midY - rhs.boundingBox.midY) < 0.025 {
            return lhs.boundingBox.minX < rhs.boundingBox.minX
        }
        return lhs.boundingBox.midY > rhs.boundingBox.midY
    }
    let lines = observations.compactMap { $0.topCandidates(1).first?.string }
    output.append(Recognition(path: path, lines: lines))
}
FileHandle.standardOutput.write(try JSONEncoder().encode(output))
