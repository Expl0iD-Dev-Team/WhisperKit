import CryptoKit
import Darwin
import Foundation

/// What a downloaded file must hash to before the app reads it.
enum ExpectedDigest: Equatable, Sendable {
    /// SHA-256 of the file's bytes: GitHub release assets (pinned in
    /// `WeightDigests`) and Hugging Face LFS files.
    case sha256(String)
    /// Git's blob id, SHA-1 over `"blob <size>\0"` and the bytes: what
    /// Hugging Face reports for small files kept outside LFS (configs,
    /// tokenizers).
    case gitBlobSHA1(String)

    /// Written beside a file once it has matched, so it is hashed once.
    var mark: String {
        switch self {
        case .sha256(let hex): return "sha256:" + hex.lowercased()
        case .gitBlobSHA1(let hex): return "gitsha1:" + hex.lowercased()
        }
    }
}

/// Hashes downloaded weights and records the result on the file itself.
///
/// The record is an extended attribute holding the digest the file matched.
/// A file without it, or with another digest's, is not treated as
/// downloaded: one that finished in the background while the app was closed
/// is hashed at the next fetch, and anything that doesn't match is deleted.
enum WeightVerifier {
    private static let attribute = "app.whisper.verified-digest"

    /// Hashes `url` and throws, after deleting it, if it isn't `expected`.
    static func verify(_ url: URL, expected: ExpectedDigest, name: String) throws {
        let actual: String
        switch expected {
        case .sha256:
            var hasher = SHA256()
            try stream(url) { hasher.update(data: $0) }
            actual = ExpectedDigest.sha256(hex(hasher.finalize())).mark
        case .gitBlobSHA1:
            var hasher = Insecure.SHA1()
            let size = (try url.resourceValues(forKeys: [.fileSizeKey])).fileSize ?? 0
            hasher.update(data: Data("blob \(size)\0".utf8))
            try stream(url) { hasher.update(data: $0) }
            actual = ExpectedDigest.gitBlobSHA1(hex(hasher.finalize())).mark
        }
        guard actual == expected.mark else {
            try? FileManager.default.removeItem(at: url)
            throw WeightFetchError.digestMismatch(name)
        }
    }

    static func isMarked(_ url: URL, as expected: ExpectedDigest) -> Bool {
        url.withUnsafeFileSystemRepresentation { path -> Bool in
            guard let path else { return false }
            let length = getxattr(path, attribute, nil, 0, 0, 0)
            guard length > 0, length < 256 else { return false }
            var buffer = [UInt8](repeating: 0, count: length)
            guard getxattr(path, attribute, &buffer, length, 0, 0) == length else { return false }
            return String(decoding: buffer, as: UTF8.self) == expected.mark
        }
    }

    static func mark(_ url: URL, as expected: ExpectedDigest) throws {
        let value = Array(expected.mark.utf8)
        let result = url.withUnsafeFileSystemRepresentation { path -> Int32 in
            guard let path else { return -1 }
            return setxattr(path, attribute, value, value.count, 0, 0)
        }
        guard result == 0 else { throw WeightFetchError.unrecordable(url.lastPathComponent) }
    }

    private static func stream(_ url: URL, _ consume: (Data) -> Void) throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        while true {
            let chunk: Data? = try autoreleasepool { try handle.read(upToCount: 8 << 20) }
            guard let chunk, !chunk.isEmpty else { return }
            consume(chunk)
        }
    }

    private static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}

/// Hosts the app may fetch model files from. A model download that ends up
/// anywhere else, after redirects, is refused. (Links the user pastes on the
/// Transcribe tab are theirs to choose and are not limited to these.)
enum TrustedHosts {
    private static let suffixes = [
        "github.com",
        "githubusercontent.com",      // objects / release-assets.githubusercontent.com
        "huggingface.co",
        "hf.co",                      // cas-bridge.xethub.hf.co and other CDN names
    ]

    static func allows(_ url: URL?) -> Bool {
        #if DEBUG
        // `-MusicWeightsRootOverride http://127.0.0.1:8765` (WeightFile.downloadURL).
        if url?.host == "127.0.0.1" || url?.host == "localhost" { return true }
        #endif
        guard let url, url.scheme?.lowercased() == "https", let host = url.host?.lowercased() else { return false }
        return suffixes.contains { host == $0 || host.hasSuffix("." + $0) }
    }
}
