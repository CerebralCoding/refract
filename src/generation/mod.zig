pub const sampler = @import("sampler.zig");
pub const session = @import("session.zig");
pub const prefill = @import("prefill.zig");
pub const hiergen = @import("hiergen.zig");
pub const recgen = @import("recgen.zig");
pub const weights_io = @import("weights_io.zig");
pub const speculative = @import("speculative.zig");
pub const suffix_draft = @import("suffix_draft.zig");

pub const SamplerError = sampler.SamplerError;
pub const MAX_TOP_LOGPROBS = sampler.MAX_TOP_LOGPROBS;
pub const TopLogprobEntry = sampler.TopLogprobEntry;
pub const TokenLogprob = sampler.TokenLogprob;
pub const TokenPenaltyState = sampler.TokenPenaltyState;
pub const computeTokenLogprobs = sampler.computeTokenLogprobs;
pub const SplitMix64 = sampler.SplitMix64;
pub const SamplingMode = sampler.SamplingMode;
pub const SamplingConfig = sampler.SamplingConfig;
pub const Sampler = sampler.Sampler;
pub const LogitProcessor = sampler.LogitProcessor;
pub const sampleGreedy = sampler.sampleGreedy;

pub const MAX_LEVELS = session.MAX_LEVELS;
pub const GenerationError = session.GenerationError;
pub const Error = session.Error;
pub const GenerationMode = session.GenerationMode;
pub const OneSoftmaxBgMode = session.OneSoftmaxBgMode;
pub const RecallRepresentationMode = session.RecallRepresentationMode;
pub const SparseRouterMode = session.SparseRouterMode;
pub const FallbackReason = session.FallbackReason;
pub const GenerationCounters = session.GenerationCounters;
pub const SessionConfig = session.SessionConfig;
pub const SessionReleaseReport = session.SessionReleaseReport;
pub const ReleaseReport = session.ReleaseReport;
pub const RecGenWeights = session.RecGenWeights;
pub const WeightsRef = session.WeightsRef;
pub const KvCache = session.KvCache;
pub const GenerationSession = session.GenerationSession;

pub const runPrefill = prefill.prefill;
pub const cachedTransformerStackForward = prefill.cachedTransformerStackForward;

pub const StopReason = hiergen.StopReason;
pub const StepResult = hiergen.StepResult;
pub const GenerateOptions = hiergen.GenerateOptions;
pub const GenerateResult = hiergen.GenerateResult;
pub const appendTokens = hiergen.appendTokens;
pub const stepToken = hiergen.stepToken;
pub const generate = hiergen.generate;

pub const DriftMetrics = recgen.DriftMetrics;
pub const computeLogitKl = recgen.computeLogitKl;
pub const computeCosineSimilarity = recgen.computeCosineSimilarity;
pub const measureRolloutDrift = recgen.measureRolloutDrift;

pub const WeightsIoError = weights_io.WeightsIoError;
pub const SaveOptions = weights_io.SaveOptions;
pub const LoadedWeights = weights_io.LoadedWeights;
pub const configToMeta = weights_io.configToMeta;
pub const metaToConfig = weights_io.metaToConfig;
pub const populateWriter = weights_io.populateWriter;
pub const saveWeightsToBytes = weights_io.saveWeightsToBytes;
pub const saveWeightsToFile = weights_io.saveWeightsToFile;
pub const loadWeightsFromReader = weights_io.loadWeightsFromReader;
pub const loadWeightsFromBytes = weights_io.loadWeightsFromBytes;
pub const loadWeightsFromFile = weights_io.loadWeightsFromFile;

pub const SuffixError = suffix_draft.SuffixError;
pub const SuffixConfig = suffix_draft.SuffixConfig;
pub const SuffixProposal = suffix_draft.SuffixProposal;
pub const SuffixStats = suffix_draft.SuffixStats;
pub const MatchSource = suffix_draft.MatchSource;
pub const AdaptiveSuffixDrafter = suffix_draft.AdaptiveSuffixDrafter;
