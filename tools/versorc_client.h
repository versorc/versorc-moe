// ============================================================================
// VERSORC SYSTEMS: CLIENT C-HEADER API (HEADER-ONLY ZERO-COPY MPMC IPC)
// Allows concurrent C/C++ processes to submit compute tasks to Versorc.
// ============================================================================

#ifndef VERSORC_CLIENT_H
#define VERSORC_CLIENT_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>

#define VERSORC_SHM_NAME "/versorc_ipc_v1"
#define VERSORC_SHM_FALLBACK "/neuro_ipc_v1"
#define VERSORC_SHM_RING_CAPACITY 128
#define VERSORC_SHM_SLOT_DATA_SIZE 16384

#define VERSORC_SLOT_STATE_EMPTY 0
#define VERSORC_SLOT_STATE_WRITING 1
#define VERSORC_SLOT_STATE_READY 2
#define VERSORC_SLOT_STATE_READING 3

typedef struct {
    uint32_t task_id;
    uint32_t op_id;
    uint32_t payload_len;
    _Atomic uint32_t state;
    uint8_t  data[VERSORC_SHM_SLOT_DATA_SIZE];
} versorc_ipc_slot_t;

typedef struct {
    uint32_t magic;   // 0x4E524F55 ("NROU") or 0x4359434C ("CYCL")
    uint32_t version; // 2
    _Atomic size_t head;
    _Atomic size_t tail;
    versorc_ipc_slot_t slots[VERSORC_SHM_RING_CAPACITY];
} versorc_ipc_ring_header_t;

typedef struct {
    int fd;
    versorc_ipc_ring_header_t* header;
} versorc_client_t;

static inline bool versorc_client_connect(versorc_client_t* client) {
    if (!client) return false;
    client->fd = shm_open(VERSORC_SHM_NAME, O_RDWR, 0660);
    if (client->fd < 0) {
        client->fd = shm_open(VERSORC_SHM_FALLBACK, O_RDWR, 0660);
    }
    if (client->fd < 0) return false;

    size_t total_size = sizeof(versorc_ipc_ring_header_t);
    client->header = (versorc_ipc_ring_header_t*)mmap(
        NULL, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, client->fd, 0
    );

    if (client->header == MAP_FAILED) {
        close(client->fd);
        client->fd = -1;
        client->header = NULL;
        return false;
    }

    if (client->header->version != 2) {
        munmap(client->header, total_size);
        close(client->fd);
        client->fd = -1;
        client->header = NULL;
        return false;
    }

    return true;
}

static inline bool versorc_client_push(versorc_client_t* client, uint32_t task_id, uint32_t op_id, const void* data, size_t len) {
    if (!client || !client->header || len > VERSORC_SHM_SLOT_DATA_SIZE) return false;

    for (int retry = 0; retry < 16; retry++) {
        size_t head = __atomic_load_n(&client->header->head, __ATOMIC_RELAXED);
        size_t tail = __atomic_load_n(&client->header->tail, __ATOMIC_ACQUIRE);

        if ((head - tail) >= VERSORC_SHM_RING_CAPACITY) {
            return false; // Ring buffer full
        }

        if (__atomic_compare_exchange_n(&client->header->head, &head, head + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            size_t slot_idx = head % VERSORC_SHM_RING_CAPACITY;
            versorc_ipc_slot_t* slot = &client->header->slots[slot_idx];

            uint32_t expected = VERSORC_SLOT_STATE_EMPTY;
            while (!__atomic_compare_exchange_n(&slot->state, &expected, VERSORC_SLOT_STATE_WRITING, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                expected = VERSORC_SLOT_STATE_EMPTY;
                __builtin_ia32_pause();
            }

            slot->task_id = task_id;
            slot->op_id = op_id;
            slot->payload_len = (uint32_t)len;
            memcpy(slot->data, data, len);

            __atomic_store_n(&slot->state, VERSORC_SLOT_STATE_READY, __ATOMIC_RELEASE);
            return true;
        }
        __builtin_ia32_pause();
    }

    return false;
}

static inline void versorc_client_disconnect(versorc_client_t* client) {
    if (client && client->header) {
        munmap(client->header, sizeof(versorc_ipc_ring_header_t));
        close(client->fd);
        client->fd = -1;
        client->header = NULL;
    }
}

// ----------------------------------------------------------------------------
// VERSORC OUT-OF-BAND LOCK-FREE RESIDENCE TABLE C API
// ----------------------------------------------------------------------------

#define VERSORC_RESIDENCE_SHM_NAME "/versorc_residence_v1"
#define VERSORC_RESIDENCE_MAGIC 0x4E525354
#define VERSORC_MAX_LAYERS 48
#define VERSORC_MAX_NEURONS_PER_LAYER 14336

#define VERSORC_STATE_HOST_RAM 0
#define VERSORC_STATE_DMA_IN_FLIGHT 1
#define VERSORC_STATE_VRAM_RESIDENT 2
#define VERSORC_STATE_DORMANT 3

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t d_ffn;
    uint32_t active_domain_id;
    uint32_t reserved;
    _Atomic uint32_t active_vram_count;
    _Atomic uint32_t active_ram_count;
    _Atomic uint32_t active_dormant_count;
    _Atomic uint64_t generation_step;
    _Atomic uint64_t last_updated_epoch_ns;
} versorc_residence_header_t;

typedef struct {
    versorc_residence_header_t header;
    _Atomic uint32_t states[VERSORC_MAX_LAYERS][VERSORC_MAX_NEURONS_PER_LAYER];
} versorc_residence_table_t;

typedef struct {
    int fd;
    versorc_residence_table_t* table;
} versorc_residence_client_t;

static inline bool versorc_residence_client_connect(versorc_residence_client_t* client) {
    if (!client) return false;
    client->fd = shm_open(VERSORC_RESIDENCE_SHM_NAME, O_RDONLY, 0660);
    if (client->fd < 0) return false;

    size_t sz = sizeof(versorc_residence_table_t);
    client->table = (versorc_residence_table_t*)mmap(NULL, sz, PROT_READ, MAP_SHARED, client->fd, 0);
    if (client->table == MAP_FAILED) {
        close(client->fd);
        client->fd = -1;
        client->table = NULL;
        return false;
    }
    return true;
}

static inline uint32_t versorc_residence_client_get_state(versorc_residence_client_t* client, uint32_t layer, uint32_t neuron) {
    if (!client || !client->table || layer >= VERSORC_MAX_LAYERS || neuron >= VERSORC_MAX_NEURONS_PER_LAYER) {
        return VERSORC_STATE_HOST_RAM;
    }
    return __atomic_load_n(&client->table->states[layer][neuron], __ATOMIC_RELAXED);
}

static inline bool versorc_residence_client_is_dormant(versorc_residence_client_t* client, uint32_t layer, uint32_t neuron) {
    return versorc_residence_client_get_state(client, layer, neuron) == VERSORC_STATE_DORMANT;
}

static inline void versorc_residence_client_disconnect(versorc_residence_client_t* client) {
    if (client && client->table) {
        munmap(client->table, sizeof(versorc_residence_table_t));
        close(client->fd);
        client->fd = -1;
        client->table = NULL;
    }
}

#endif // VERSORC_CLIENT_H

