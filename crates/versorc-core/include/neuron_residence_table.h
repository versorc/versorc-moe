// ============================================================================
// VERSORC-CORE: C++ ABI SPECIFICATION FOR NEURON RESIDENCE TABLE
// Shared Memory Table Layout and Compile-Time Alignment Invariants
// ============================================================================

#ifndef VERSORC_CORE_NEURON_RESIDENCE_TABLE_H
#define VERSORC_CORE_NEURON_RESIDENCE_TABLE_H

#include <cstdint>
#include <cstddef>
#include <atomic>

#define NRST_MAGIC_VALUE 0x5453524E // "NRST" in little-endian ('N' | 'R'<<8 | 'S'<<16 | 'T'<<24)
#define EXPECTED_TABLE_SIZE 10486144
#define EXPECTED_STATES_OFFSET 384
#define RESIDENCE_STATES_SIZE 10485760

#define DOORBELL_STATE_IDLE 0
#define DOORBELL_STATE_REQUEST_READY 1
#define DOORBELL_STATE_PROCESSING 2
#define DOORBELL_STATE_COMPLETED 3
#define DOORBELL_STATE_FAILED 4

#pragma pack(push, 1)

/// Doorbell channel isolated on a dedicated 64-byte L3 cache line
struct alignas(64) DoorbellChannel {
    std::atomic<uint64_t> seq;     // 8 bytes
    std::atomic<uint32_t> layer;   // 4 bytes
    std::atomic<uint32_t> command; // 4 bytes
    std::atomic<uint32_t> state;   // 4 bytes
    std::atomic<uint32_t> status;  // 4 bytes
    std::atomic<uint64_t> ack;     // 8 bytes
    uint8_t _pad[32];              // 32 bytes -> Total: 64 bytes
};

/// Master Shared Residence Table layout in shared memory (/dev/shm)
struct alignas(64) SharedResidenceTable {
    // 0..64: Header Metadata
    uint8_t magic[4];              // 4 bytes ("NRST")
    uint32_t version;              // 4 bytes
    uint32_t total_layers;         // 4 bytes
    uint32_t clusters_per_layer;   // 4 bytes
    uint8_t _pad0[48];             // 48 bytes -> Total 64 bytes

    // 64..128: Doorbell Channel with strict 64-byte alignment
    DoorbellChannel doorbell;      // 64 bytes -> Total 128 bytes

    // 128..384: L3 Cache Isolation Padding (256 bytes)
    uint8_t _pad1[256];            // 256 bytes -> Total 384 bytes

    // 384..10486144: Neuron and Cluster Residence Bitplanes / States
    uint8_t states[RESIDENCE_STATES_SIZE]; // 10,485,760 bytes
};

#pragma pack(pop)

// ============================================================================
// STRICT COMPILE-TIME ABI INVARIANTS (C++ static_assert)
// ============================================================================
static_assert(sizeof(DoorbellChannel) == 64, "DoorbellChannel size must be exactly 64 bytes");
static_assert(sizeof(SharedResidenceTable) == EXPECTED_TABLE_SIZE, "SharedResidenceTable size must be exactly 10486144 bytes");
static_assert(offsetof(SharedResidenceTable, doorbell) == 64, "Doorbell offset must be 64");
static_assert(offsetof(SharedResidenceTable, states) == EXPECTED_STATES_OFFSET, "States offset must be 384");

#endif // VERSORC_CORE_NEURON_RESIDENCE_TABLE_H
