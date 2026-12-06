import Foundation
import Vision

struct Input: Codable {
    let id: String
    let method: String
    let path: String
}
struct Detection: Codable {
    let box: [Double]
    let points: [String: [[Double]]]
}
struct Result: Codable {
    let id: String
    let method: String
    let faces: [Detection]
}
let inputs = try JSONDecoder().decode([Input].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var results: [Result] = []
for entry in inputs {
    let detections: [Detection] = try autoreleasepool {
        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: entry.path))
        try handler.perform([request])
        return (request.results ?? []).compactMap { face in
            let b = face.boundingBox
            guard let lm = face.landmarks else { return nil }
            let regions = ["leftEye": lm.leftEye, "rightEye": lm.rightEye, "nose": lm.nose, "outerLips": lm.outerLips]
            var points: [String: [[Double]]] = [:]
            for (name, value) in regions {
                guard let region = value, region.pointCount > 0 else { return nil }
                points[name] = region.normalizedPoints.map { [Double(b.minX + $0.x * b.width), Double(b.minY + $0.y * b.height)] }
            }
            return Detection(box: [Double(b.minX), Double(b.minY), Double(b.width), Double(b.height)], points: points)
        }
    }
    results.append(Result(id: entry.id, method: entry.method, faces: detections))
}
try JSONEncoder().encode(results).write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
