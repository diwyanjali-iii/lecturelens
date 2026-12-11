import Foundation
import Vision

// Read a page on stdin and return the recognized lines in Vision's reading order.
struct Line: Encodable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
}

do {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = true
    let data = FileHandle.standardInput.readDataToEndOfFile()
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    let lines = (request.results ?? []).compactMap { observation -> Line? in
        guard let best = observation.topCandidates(1).first else { return nil }
        return Line(text: best.string, confidence: best.confidence,
                    x: observation.boundingBox.midX, y: 1 - observation.boundingBox.midY)
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(lines))
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
