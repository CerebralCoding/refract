const std = @import("std");
const model = @import("../model/mod.zig");
const reference = @import("../reference/mod.zig");

/// Short deterministic passage for the Mandate §10 Gate G5 overfit sanity test.
pub const OVERFIT_PASSAGE: []const u8 =
    "The hierarchical encoder compresses context into coarse blocks.\n";

/// Deterministic evaluation prompts used to inspect verbatim HierGen, RecGen, and Vanilla completions.
pub const EVAL_PROMPTS = [_][]const u8{
    "The coastal observatory records ",
    "A hierarchical encoder compresses ",
    "At dawn the harbour station ",
};

/// Original, self-contained English technical and narrative prose for the training split (~10 KB).
/// Zero third-party text or copyright encumbrance; strictly disjoint from `VAL_CORPUS`.
pub const TRAIN_CORPUS: []const u8 =
    \\The coastal observatory stands above the granite headland where the morning fog meets the cold northern current.
    \\Every hour the station instrument rack records barometric pressure, wind velocity, surface salinity, and tidal height.
    \\The raw sensor stream arrives as a steady sequence of compact frames separated by clear markers and calm intervals.
    \\Engineers designed the archive so that local measurements stay grouped in short temporal blocks before summary aggregation.
    \\When a storm front crosses the outer bay, the local pressure trace drops rapidly while the long baseline shifts slowly.
    \\Separating fast local detail from slow regional drift allows the archive to preserve long history in modest memory.
    \\
    \\A hierarchical encoder compresses consecutive symbols into compact chunk summaries across multiple levels of resolution.
    \\At the finest level, a small window captures spelling, punctuation, local cadence, and immediate syntactic agreement.
    \\At the coarser level, each summary vector represents an entire span of characters with far fewer sequence positions.
    \\Because global causal attention runs over the compressed sequence, the memory footprint of long context shrinks dramatically.
    \\During top-down decoding, a lightweight converter expands each coarse latent vector into a fixed conditioning prefix.
    \\The local decoder then attends only to that bounded prefix and the preceding symbols inside the current chunk.
    \\This strict local isolation guarantees that attention work per token remains bounded regardless of total document length.
    \\
    \\At dawn the harbour station checks the optical beacon, the tide gauge, and the acoustic depth sounder along the channel.
    \\Small wooden vessels leave the sheltered basin before the western breeze rises over the outer breakwater stones.
    \\The harbour master writes each departure time, vessel name, and compass bearing into the bound timber ledger.
    \\Clear weather brings steady visibility across the strait, while low mist softens the distant lighthouse ridge.
    \\By midday the tide turns inward and pushes cool clear water past the stone piers and anchored survey buoys.
    \\Each buoy transmits a brief status packet containing battery voltage, water temperature, and wave period.
    \\
    \\In a memory-constrained compute engine, bandwidth limits matter more than raw arithmetic capacity during autoregressive decoding.
    \\Reading an ever-growing key-value cache on every generated token forces the processor to move gigabytes for each word.
    \\Hierarchical context compression reduces the number of persistent cache entries by the product of the chunk lengths.
    \\Recursive generation goes one step further by feeding decoder reconstructions directly into the coarsest top-level encoder.
    \\Once prefill finishes, the lower encoder stacks and their intermediate caches are no longer required during decoding.
    \\Measuring divergence between hierarchical generation and recursive generation reveals how faithfully the latent bottleneck aligns.
    \\Adding a weighted cosine-distance consistency objective during training encourages the decoder reconstructions to match encoder states.
    \\However, language modeling perplexity must always be evaluated strictly from next-token negative log-likelihood alone.
    \\
    \\The mountain weather station monitors snow depth, alpine wind shear, solar radiation, and valley floor humidity.
    \\Cold clear nights pull dense air down the steep granite valleys while upper ridges remain calm and dry.
    \\Observers calibrate each thermometer against an ice-point reference chamber before logging the daily synoptic report.
    \\A careful observer distinguishes sudden gusts from sustained pressure gradients that signal a changing regional air mass.
    \\Each weekly report summarizes seven daily tables into a concise narrative followed by verified numerical totals.
    \\Archive readers rely on consistent headings, clean numerical columns, and plain prose without ambiguous shorthand.
    \\
    \\An acoustic laboratory measures how sound waves travel through timber halls, stone corridors, and open courtyards.
    \\Short impulse clicks expose early wall reflections within milliseconds, while low reverberation tails decay over several seconds.
    \\Signal engineers split the recorded waveform into short overlapping frames and extract compact spectral summaries.
    \\Fast local filters reconstruct crisp transients, whereas slow global envelopes track the overall room resonance.
    \\When two microphones sit across the chamber, comparing phase delay reveals both distance and reflection geometry.
    \\Careful verification always checks reconstructed waveforms against reference recordings rather than trusting isolated summary scores.
    \\
    \\The coastal observatory records calm sea states throughout the autumn equinox when high pressure settles over the ridge.
    \\Every instrument channel writes timestamped readings into a ring buffer before the archival writer flushes complete blocks.
    \\If a sensor drops a single frame during heavy rain, the parser marks the gap explicitly instead of fabricating values.
    \\Clean error handling prevents silent corruption from spreading downstream into seasonal averages or tidal predictions.
    \\The station crew reviews diagnostic logs every evening, checking power draw, thermal drift, and storage alignment.
    \\Over decades of continuous operation, disciplined engineering keeps the historical record both reproducible and trustworthy.
    \\
    \\A hierarchical encoder compresses long technical notes into structured latent states without discarding local detail.
    \\The first chunker concatenates narrow token embeddings into a wider latent vector using zero learned projection weights.
    \\Higher chunkers normalize each group of latent states and project them into the coarser sequence with a learned linear map.
    \\Causal masking prevents any chunk summary from reading future tokens or future blocks during training and evaluation.
    \\To preserve strict causality at the top level, a single learned starting latent conditions the very first meta-context.
    \\Every subsequent meta-context receives the causal encoder state produced strictly from all preceding complete blocks.
    \\Lower decoders receive top-down reconstructions directly without introducing extra shifts or blind spots across boundaries.
    \\
    \\At dawn the harbour station inspects the signal flags, radio relays, and weather charts posted on the timber wall.
    \\Passing cargo ships report barometric readings from the open sea so the local forecaster can track offshore fronts.
    \\The northern channel remains deep and steady even when spring tides sweep swiftly past the granite point.
    \\Navigators cross-check compass bearings against twin leading lights mounted high on the cliff face above the pier.
    \\Reliable navigation depends on redundant instruments, clear charts, and disciplined attention to small drift errors.
    \\When fog closes over the outer buoys, acoustic foghorns and radar echoes guide every vessel safely into the basin.
    \\
    \\Modern unified-memory systems allow processors and accelerators to inspect aligned tensor buffers without redundant copies.
    \\Deterministic floating-point reference implementations remain indispensable for verifying numerical parity across backends.
    \\Before optimizing memory residency or kernel fusion, engineers verify exact forward outputs, boundary handling, and gradients.
    \\Central finite-difference checks confirm that every analytical derivative matches the true loss surface within tight tolerances.
    \\Overfitting a tiny passage proves that token indexing, causal masking, and optimizer updates work without hidden target shifts.
    \\Only after these foundations pass do comparative perplexity benchmarks against matched baselines carry real scientific weight.
    \\
    \\The river observatory tracks meltwater flow, sediment clarity, channel temperature, and bridge pier water levels.
    \\Spring runoff carries fine mineral silt down from the high glacier basin into the wide gravel floodplain below.
    \\Automated samplers collect daily water profiles and store compact telemetry blocks in nonvolatile flash memory.
    \\At each bridge crossing, paired pressure gauges measure both static head and surface wave motion during storms.
    \\Hydrologists compare current flow curves against twenty years of baseline records to detect subtle seasonal shifts.
    \\Accurate models balance local channel roughness with basin-wide rainfall totals gathered across distant highland gauges.
    \\
    \\The coastal observatory records wind direction, cloud ceiling, air pressure, and ocean swell across every passing season.
    \\At dawn the harbour station updates the marine bulletin so crews along the coast share the same verified forecast.
    \\A hierarchical encoder compresses each day of detailed readings into a compact summary while local decoders preserve precision.
    \\Clean design, explicit contracts, and verifiable measurements turn complex systems into dependable engineering tools.
    \\
;

/// Strictly held-out validation prose (~2.2 KB) in the same domain and style, with zero duplicated
/// sentences from `TRAIN_CORPUS`.
pub const VAL_CORPUS: []const u8 =
    \\The coastal observatory records sudden pressure shifts when cold northern air descends across the dark headland.
    \\Every station sensor logs wind speed, surface temperature, tidal height, and wave period into aligned archive blocks.
    \\Local fluctuations appear immediately inside the fine window while broad regional trends emerge across coarser summaries.
    \\Engineers inspect diagnostic counters each morning to verify that zero corrupted frames entered the long history.
    \\
    \\A hierarchical encoder compresses detailed byte sequences into compact coarse latents with strict causal masking.
    \\At the top level, a learned starting latent conditions the initial meta-context without leaking any future tokens.
    \\Each converter expands one coarse latent vector into a short conditioning prefix for the bounded local decoder.
    \\During recursive generation, decoder reconstructions advance the top-level encoder while lower encoder caches stay released.
    \\Measuring token perplexity strictly from negative log-likelihood keeps quality comparisons honest across every alpha setting.
    \\
    \\At dawn the harbour station checks the outer beacon, the radio relay, and the tidal current along the stone piers.
    \\Quiet vessels cross the sheltered basin before midday gusts stir white foam across the narrow northern strait.
    \\Navigators verify compass bearings against coastal landmarks and record clear observations in the station ledger.
    \\
    \\The mountain weather station compares valley humidity against alpine wind shear to forecast approaching autumn storms.
    \\Reliable models combine local precision with long-range context while reporting both accuracy and drift honestly.
    \\
;

/// Encodes UTF-8 text into `model.ByteTokenizer` token IDs (vocab 259, bytes `0..255`).
pub fn encodeText(allocator: std.mem.Allocator, text: []const u8) std.mem.Allocator.Error![]u32 {
    const tok = model.ByteTokenizer{};
    return tok.encode(allocator, text);
}

/// Decodes token IDs back into printable UTF-8 bytes using `model.ByteTokenizer` (skipping special tokens).
pub fn decodeTokens(allocator: std.mem.Allocator, ids: []const u32) (model.TokenizerError || std.mem.Allocator.Error)![]u8 {
    const tok = model.ByteTokenizer{};
    return tok.decode(allocator, ids);
}

/// Builds deterministic non-overlapping (or strided) fixed-length evaluation windows of exact length
/// `window_len` from `tokens`. Returns an owned slice of borrowed sub-slices into `tokens`.
pub fn buildEvalWindows(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    window_len: usize,
    stride: usize,
) std.mem.Allocator.Error![]const []const u32 {
    std.debug.assert(window_len >= 2 and stride >= 1);
    var list: std.ArrayList([]const u32) = .empty;
    errdefer list.deinit(allocator);

    if (tokens.len >= window_len) {
        var start: usize = 0;
        while (start + window_len <= tokens.len) : (start += stride) {
            try list.append(allocator, tokens[start .. start + window_len]);
        }
    }
    return list.toOwnedSlice(allocator);
}

/// Deterministically samples a contiguous training window of length `window_len` from `tokens`.
pub fn sampleWindow(
    tokens: []const u32,
    window_len: usize,
    rng: *reference.DeterministicRng,
) []const u32 {
    std.debug.assert(tokens.len >= window_len);
    const max_start = tokens.len - window_len;
    if (max_start == 0) return tokens[0..window_len];
    const start: usize = @intCast(rng.nextU64() % @as(u64, @intCast(max_start + 1)));
    return tokens[start .. start + window_len];
}
