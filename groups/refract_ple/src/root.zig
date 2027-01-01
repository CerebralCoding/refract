// SPDX-License-Identifier: Apache-2.0
//! Public root module for `refract_ple` (composable Metal 4.0 KGDAG PLE N-Gram gather group).

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");

pub const Route = dispatch.Route;
pub const DispatchError = dispatch.DispatchError;
pub const DispatchResult = dispatch.DispatchResult;
pub const PleGatherHint4Spec = dispatch.PleGatherHint4Spec;
pub const BUNDLE_HINT4_F32 = dispatch.BUNDLE_HINT4_F32;
pub const BUNDLE_HINT4_BF16 = dispatch.BUNDLE_HINT4_BF16;
pub const allServedBundles = dispatch.allServedBundles;
pub const encodePleGatherHint4F32 = dispatch.encodePleGatherHint4F32;
pub const encodePleGatherHint4Bf16 = dispatch.encodePleGatherHint4Bf16;
