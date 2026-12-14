import Foundation
import NaturalLanguage

// Local English sentence encoder shipped by Apple, revision pinned explicitly.
guard let model = NLEmbedding.sentenceEmbedding(for: .english, revision: 1) else {
    fatalError("English sentence encoder revision 1 unavailable")
}
let texts = try JSONDecoder().decode([String].self, from: FileHandle.standardInput.readDataToEndOfFile())
var output = Data(capacity: texts.count * model.dimension * 4)
for text in texts {
    guard let vector = model.vector(for: text) else { fatalError("Encoder failed on a supplied string") }
    let floats = vector.map { Float($0) }
    floats.withUnsafeBytes { output.append(contentsOf: $0) }
}
FileHandle.standardOutput.write(output)
