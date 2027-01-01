pub mod dag;
pub mod decoder;
pub mod dict;
pub mod format;
pub mod lm;
pub mod loader;
pub mod memory;
pub mod neural;
pub mod session;
pub mod syllable;
pub mod symbols;

// Compile-time thread-safety contract for multi-client TSF server hosting.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<dict::ZhDict>();
    assert_send_sync::<dict::EnDict>();
    assert_send_sync::<lm::StaticLm>();
    assert_send_sync::<neural::NeuralLm>();
    assert_send_sync::<symbols::SymbolTable>();
    assert_send_sync::<memory::UserMemory>();
    assert_send_sync::<session::Engine>();
    assert_send_sync::<session::Session>();
};
