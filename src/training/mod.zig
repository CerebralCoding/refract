pub const autograd = @import("autograd.zig");
pub const baseline = @import("baseline.zig");
pub const corpus = @import("corpus.zig");
pub const dataset = @import("dataset.zig");
pub const trainer = @import("trainer.zig");
pub const metal_trainer = @import("metal_trainer.zig");

pub const TokenShardDataset = dataset.TokenShardDataset;
pub const ShardHeader = dataset.ShardHeader;
pub const writeTokenShardFile = dataset.writeTokenShardFile;
pub const packInputToTokenShard = dataset.packInputToTokenShard;
pub const permutedWindowIndex = dataset.permutedWindowIndex;

pub const StackConfig = autograd.StackConfig;
pub const ParamGradSlice = autograd.ParamGradSlice;
pub const photonForwardBackward = autograd.photonForwardBackward;
pub const collectPhotonParamGrads = autograd.collectPhotonParamGrads;

pub const VanillaConfig = baseline.VanillaConfig;
pub const VanillaWeights = baseline.VanillaWeights;
pub const VanillaLossResult = baseline.VanillaLossResult;
pub const vanillaForwardLogits = baseline.vanillaForwardLogits;
pub const vanillaEvalLoss = baseline.vanillaEvalLoss;
pub const vanillaForwardBackward = baseline.vanillaForwardBackward;
pub const vanillaGenerate = baseline.vanillaGenerate;

pub const AdamWConfig = trainer.AdamWConfig;
pub const AdamW = trainer.AdamW;
pub const EvalMetrics = trainer.EvalMetrics;
pub const TrainConfig = trainer.TrainConfig;
pub const TrainSummary = trainer.TrainSummary;
pub const ExportedCheckpoint = trainer.ExportedCheckpoint;
pub const initTrainablePhotonWeights = trainer.initTrainablePhotonWeights;
pub const initTrainableVanillaWeights = trainer.initTrainableVanillaWeights;
pub const evalPhotonTokenNll = trainer.evalPhotonTokenNll;
pub const evalVanillaTokenNll = trainer.evalVanillaTokenNll;
pub const trainPhoton = trainer.trainPhoton;
pub const trainVanilla = trainer.trainVanilla;
pub const exportLearnedCheckpointBytes = trainer.exportLearnedCheckpointBytes;
pub const generateTextPhoton = trainer.generateTextPhoton;
pub const generateTextVanilla = trainer.generateTextVanilla;
pub const evalMultiPromptDrift = trainer.evalMultiPromptDrift;

pub const MetalPhotonTrainer = metal_trainer.MetalPhotonTrainer;
pub const MetalTrainOptions = metal_trainer.MetalTrainOptions;
pub const photonForwardBackwardMetal = metal_trainer.photonForwardBackwardMetal;
pub const trainPhotonMetal = metal_trainer.trainPhotonMetal;
pub const fetchWikiText2Split = metal_trainer.fetchWikiText2Split;
pub const loadWikiText2ByteSplit = metal_trainer.loadWikiText2ByteSplit;
