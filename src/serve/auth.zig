const std = @import("std");
const Io = std.Io;
const http = std.http;

pub const MAX_API_KEY_FILE_BYTES: usize = 4096;

pub const AuthError = error{
    ConflictingApiKeySources,
    EmptyApiKey,
    MissingApiKeyEnv,
    InsecureApiKeyFilePermissions,
} || std.mem.Allocator.Error || Io.Dir.StatFileError || Io.Dir.ReadFileAllocError;

pub const AuthConfig = struct {
    api_key: ?[]const u8 = null,
    api_key_env: ?[]const u8 = null,
    api_key_file: ?[]const u8 = null,
    /// When false (default), loopback requests (`127.0.0.1` / `::1`) are exempt from
    /// Bearer token auth. When true (`--api-key-strict`), all non-exempt endpoints require
    /// the Bearer token even on loopback.
    strict: bool = false,
};

/// Constant-time Bearer token authentication state.
/// Platform-independent (zero GPU/Metal dependencies).
pub const AuthState = struct {
    allocator: std.mem.Allocator,
    expected_key: ?[]u8 = null,
    strict: bool = false,

    pub fn initDisabled(allocator: std.mem.Allocator) AuthState {
        return .{
            .allocator = allocator,
            .expected_key = null,
            .strict = false,
        };
    }

    pub fn initStatic(
        allocator: std.mem.Allocator,
        key: ?[]const u8,
        strict: bool,
    ) AuthError!AuthState {
        if (key) |k| {
            const trimmed = std.mem.trim(u8, k, "\r\n");
            if (trimmed.len == 0) return error.EmptyApiKey;
            return .{
                .allocator = allocator,
                .expected_key = try allocator.dupe(u8, trimmed),
                .strict = strict,
            };
        }
        return .{
            .allocator = allocator,
            .expected_key = null,
            .strict = strict,
        };
    }

    pub fn initFromConfig(
        allocator: std.mem.Allocator,
        dir: Io.Dir,
        io: Io,
        cfg: AuthConfig,
    ) AuthError!AuthState {
        var source_count: usize = 0;
        if (cfg.api_key != null) source_count += 1;
        if (cfg.api_key_env != null) source_count += 1;
        if (cfg.api_key_file != null) source_count += 1;
        if (source_count > 1) return error.ConflictingApiKeySources;

        if (cfg.api_key) |k| {
            return initStatic(allocator, k, cfg.strict);
        }

        if (cfg.api_key_env) |env_name| {
            if (env_name.len == 0) return error.MissingApiKeyEnv;
            const name_z = try allocator.allocSentinel(u8, env_name.len, 0);
            defer allocator.free(name_z);
            @memcpy(name_z, env_name);
            const raw_ptr = std.c.getenv(name_z.ptr) orelse return error.MissingApiKeyEnv;
            const raw_val = std.mem.span(raw_ptr);
            const trimmed = std.mem.trim(u8, raw_val, "\r\n");
            if (trimmed.len == 0) return error.EmptyApiKey;
            return .{
                .allocator = allocator,
                .expected_key = try allocator.dupe(u8, trimmed),
                .strict = cfg.strict,
            };
        }

        if (cfg.api_key_file) |file_path| {
            if (file_path.len == 0) return error.EmptyApiKey;
            const st = try dir.statFile(io, file_path, .{});
            if (std.posix.mode_t != u0) {
                const mode = @backingInt(st.permissions);
                // Reject group- or world-accessible secret files (require 0600 or stricter).
                if ((mode & 0o077) != 0) return error.InsecureApiKeyFilePermissions;
            }
            const bytes = try dir.readFileAlloc(io, file_path, allocator, .limited(MAX_API_KEY_FILE_BYTES));
            defer {
                std.crypto.secureZero(u8, bytes);
                allocator.free(bytes);
            }
            const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
            if (trimmed.len == 0) return error.EmptyApiKey;
            return .{
                .allocator = allocator,
                .expected_key = try allocator.dupe(u8, trimmed),
                .strict = cfg.strict,
            };
        }

        return .{
            .allocator = allocator,
            .expected_key = null,
            .strict = cfg.strict,
        };
    }

    pub fn deinit(self: *AuthState) void {
        if (self.expected_key) |k| {
            std.crypto.secureZero(u8, k);
            self.allocator.free(k);
            self.expected_key = null;
        }
    }

    pub fn isEnabled(self: *const AuthState) bool {
        return self.expected_key != null;
    }

    /// Returns true if the request is authorized to proceed.
    /// - `OPTIONS` preflight requests and `GET /health` are ALWAYS open.
    /// - When auth is disabled (`expected_key == null`), all requests are allowed.
    /// - Loopback peers (`127.0.0.0/8`, `::1`, `::ffff:127.0.0.0/8`) are exempt unless `strict == true`.
    /// - Otherwise requires `Authorization: Bearer <token>` matching `expected_key` in constant time.
    pub fn authorize(
        self: *const AuthState,
        method: http.Method,
        path: []const u8,
        is_loopback: bool,
        auth_header: ?[]const u8,
    ) bool {
        return self.authorizeWithApiKey(method, path, is_loopback, auth_header, null);
    }

    /// Authorizes a request accepting either `Authorization: Bearer <token>` or
    /// `x-api-key: <token>` (for Anthropic SDK compatibility) in constant time.
    pub fn authorizeWithApiKey(
        self: *const AuthState,
        method: http.Method,
        path: []const u8,
        is_loopback: bool,
        auth_header: ?[]const u8,
        x_api_key_header: ?[]const u8,
    ) bool {
        if (method == .OPTIONS) return true;
        if (std.mem.eql(u8, path, "/health")) return true;

        const expected = self.expected_key orelse return true;
        if (is_loopback and !self.strict) return true;

        if (auth_header) |hdr| {
            if (extractBearerToken(hdr)) |token| {
                if (constantTimeEql(token, expected)) return true;
            }
        }
        if (x_api_key_header) |key_hdr| {
            const trimmed = std.mem.trim(u8, key_hdr, " \t");
            if (trimmed.len > 0 and constantTimeEql(trimmed, expected)) return true;
        }
        return false;
    }
};

/// Returns true iff `addr` is a loopback IPv4 (`127.0.0.0/8`), IPv6 (`::1`),
/// or IPv4-mapped IPv6 loopback (`::ffff:127.0.0.0/8`) address.
pub fn isLoopbackAddress(addr: Io.net.IpAddress) bool {
    return switch (addr) {
        .ip4 => |v4| v4.bytes[0] == 127,
        .ip6 => |v6| blk: {
            // Check ::1
            var is_v6_loopback = true;
            for (v6.bytes[0..15]) |b| {
                if (b != 0) {
                    is_v6_loopback = false;
                    break;
                }
            }
            if (is_v6_loopback and v6.bytes[15] == 1) break :blk true;

            // Check IPv4-mapped ::ffff:127.x.x.x
            var is_v4_mapped = true;
            for (v6.bytes[0..10]) |b| {
                if (b != 0) {
                    is_v4_mapped = false;
                    break;
                }
            }
            if (is_v4_mapped and v6.bytes[10] == 0xff and v6.bytes[11] == 0xff and v6.bytes[12] == 127) {
                break :blk true;
            }
            break :blk false;
        },
    };
}

/// Extracts the Bearer token from an HTTP `Authorization` header (case-insensitive scheme).
pub fn extractBearerToken(header_value: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, header_value, " \t");
    if (trimmed.len < 7) return null;
    if (!std.ascii.eqlIgnoreCase(trimmed[0..6], "bearer")) return null;
    if (trimmed[6] != ' ' and trimmed[6] != '\t') return null;
    const token = std.mem.trim(u8, trimmed[7..], " \t");
    if (token.len == 0) return null;
    return token;
}

/// Constant-time comparison for variable-length secrets using SHA-256 + `std.crypto.timing_safe.eql`.
/// Eliminates both content-byte and length timing side channels.
pub fn constantTimeEql(a: []const u8, b: []const u8) bool {
    var ha: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    var hb: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(a, &ha, .{});
    std.crypto.hash.sha2.Sha256.hash(b, &hb, .{});
    const hash_eq = std.crypto.timing_safe.eql([std.crypto.hash.sha2.Sha256.digest_length]u8, ha, hb);
    const len_eq = a.len == b.len;
    return hash_eq and len_eq;
}
