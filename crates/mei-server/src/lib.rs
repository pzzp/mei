pub mod config;
pub mod dispatcher;

#[cfg(windows)]
pub mod emoji_win;
#[cfg(windows)]
pub mod pipe_win;
#[cfg(windows)]
pub mod ui_win;
