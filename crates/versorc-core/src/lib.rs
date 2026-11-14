// ============================================================================
// VERSORC-CORE: HIGH-PERFORMANCE LOW-LEVEL MEMORY & MICRO-KERNEL ENGINE
// Silicon-Level Orchestration: Elastic VMM, 64B-Aligned SHM, BCSR AVX2, Profiler
// Dual INT4 Micro-Kernels: Format A (.vrc signed INT4 with 1-cycle sign-extension LUT)
// and Format B (GGUF BlockQ4K super-blocks with 6-bit scales) over AVX2 and Universal SWAR64.
// ============================================================================

pub mod vmm;
pub mod shm;
pub mod math;
pub mod profiler;
pub mod hal;
pub mod graph;
pub mod vrc;
pub mod clifford;
pub mod gguf;
pub mod archive_legacy;
pub mod quant;

pub use clifford::{binarize_input, binarize_input_into, CliffordBinarizedMatrix, CliffordQuantStrategy};
pub use gguf::{
    block_sums, dequantize_asym64, dequantize_tensor_chunk_into, dot_row_asym64,
    gguf_matvec_in_place, matvec_asym64, matvec_asym64_auto, quantize_asym64,
    quantize_asym64_refined, GgmlType, GgufMetadataValue, GgufMmapTensorReader, GgufTensorInfo,
    VrcAsym64Block, ASYM64_BYTES, ASYM64_WEIGHTS,
};

pub use vrc::{
    align_to_4096, align_to_64, compute_crc32, PufSignatureGenerator, VrcAutonomousDenseLayerPayload,
    VrcAutonomousHeader, VrcAutonomousModel, VrcAutonomousWriter, VrcBpeMergeEntry,
    VrcColdPayloadHeader, VrcError, VrcExpertEntry, VrcFileWriter, VrcGlobalTensorsHeader,
    VrcHeader, VrcLayerDenseDescriptor, VrcLayerEntry, VrcLayerPayload, VrcMmapModel,
    VrcMoeExpertPayload, VrcMoeLayerHeader, VrcMoeLayerPayload, VrcTokenizerHeader,
    VRC_EXPERT_FORMAT_ASYM64, VRC_EXPERT_FORMAT_CLIFFORD3, VRC_EXPERT_FORMAT_FP16, VRC_EXPERT_FORMAT_INT4,
    VRC_FLAG_AUTONOMOUS_MOE, VRC_FLAG_AUTONOMOUS_QK_NORM, VRC_FLAG_AUTONOMOUS_SHARED_EXP,
    VRC_FLAG_DENSE, VRC_FLAG_MOE, VRC_MAGIC, VRC_MAGIC_V6, VRC_TENSOR_FORMAT_ASYM64,
    VRC_TENSOR_FORMAT_CLIFFORD3, VRC_TENSOR_FORMAT_FP16, VRC_TENSOR_FORMAT_FP32, VRC_TENSOR_FORMAT_INT4,
    VRC_TENSOR_FORMAT_INT8, VRC_VERSION, VRC_VERSION_6,
};

pub use graph::{
    AttentionTopology, LayerExecutionTier, ModelGraphDescriptor, NonLinearActivation,
    SimHash256, StreamingSimHashLayer, BalancedPartitionResult, BalancedPartitioner,
    CLUSTER_SIZE, SIMHASH_BITS, SIMHASH_U64_WORDS,
};

pub use hal::{
    SimdArchitecture, SimdKernelDispatcher,
    ResidenceSyncTransport, TransportKind, TransportError,
    LocalPosixShmTransport,
};
pub use vmm::{VmmElasticArena, VmmError};
pub use shm::{
    DoorbellChannel, SharedResidenceTable, ShmResidenceManager,
    EXPECTED_STATES_OFFSET, EXPECTED_TABLE_SIZE, RESIDENCE_STATES_SIZE, SHM_MAGIC_NRST, SHM_PATH_DEFAULT,
};
pub use math::{
    avx2_dot_product_256, avx2_saxpy_block_256, BcsrBlock, BcsrMatrix, JaggedSlicedFfnEngine, BCSR_BLOCK_COLS, DEFAULT_BCSR_COLS,
    LshSignRouter, LSH_PROJECTION_DIM,
    E8LatticeCodebook, E8_CODEBOOK_SIZE, E8_DIMENSION, E8_NUM_CENTROIDS,
    maddness_lut_gemm_block_avx2, SubvectorLut, MADDNESS_BLOCK_SIZE, MADDNESS_LUT_ENTRIES,
};
pub use profiler::{HardwareProfile, HardwareProfiler};
