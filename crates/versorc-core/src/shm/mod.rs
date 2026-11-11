pub mod neuron_residence_table;
pub use neuron_residence_table::{
    DoorbellChannel, SharedResidenceTable, ShmResidenceManager,
    EXPECTED_STATES_OFFSET, EXPECTED_TABLE_SIZE, RESIDENCE_STATES_SIZE, SHM_MAGIC_NRST, SHM_PATH_DEFAULT,
};
