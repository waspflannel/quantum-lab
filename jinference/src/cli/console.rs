use std::io::{self, IsTerminal, Stdout, Write};
use std::sync::atomic::{AtomicBool, Ordering};

const GREY: &str = "\x1b[90m";
const PROMPT: &str = "\x1b[1;36m";
const RESET: &str = "\x1b[0m";

pub struct Console {
    out: Stdout,
    color: bool,
}

impl Console {
    pub fn open() -> Self {
        let color = std::env::var_os("NO_COLOR").is_none() && enable_ansi();
        Self {
            out: io::stdout(),
            color,
        }
    }

    pub fn write(&mut self, text: &str) -> io::Result<()> {
        self.out.write_all(text.as_bytes())?;
        self.out.flush()
    }

    pub fn grey(&mut self, text: &str) -> io::Result<()> {
        self.styled(GREY, text)
    }

    pub fn prompt(&mut self, text: &str) -> io::Result<()> {
        self.styled(PROMPT, text)
    }

    fn styled(&mut self, style: &str, text: &str) -> io::Result<()> {
        if self.color {
            self.write(&format!("{style}{text}{RESET}"))
        } else {
            self.write(text)
        }
    }
}

static REPLYING: AtomicBool = AtomicBool::new(false);
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

pub fn start_reply() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
    REPLYING.store(true, Ordering::SeqCst);
}

pub fn end_reply() {
    REPLYING.store(false, Ordering::SeqCst);
}

pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::SeqCst)
}

#[cfg(windows)]
pub use windows::{catch_ctrl_c, discard_typed_input, paste_pending};

#[cfg(windows)]
fn enable_ansi() -> bool {
    io::stdout().is_terminal() && windows::enable_virtual_terminal()
}

#[cfg(not(windows))]
fn enable_ansi() -> bool {
    io::stdout().is_terminal() && std::env::var("TERM").is_ok_and(|term| term != "dumb")
}

#[cfg(not(windows))]
pub fn catch_ctrl_c() {}

#[cfg(not(windows))]
pub fn discard_typed_input() {}

#[cfg(not(windows))]
pub fn paste_pending() -> bool {
    false
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::io::{self, IsTerminal};
    use std::sync::atomic::Ordering;

    type Handle = *mut c_void;

    const STD_INPUT_HANDLE: u32 = -10i32 as u32;
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    const CTRL_C_EVENT: u32 = 0;
    const KEY_EVENT: u16 = 0x0001;

    #[repr(C)]
    struct InputRecord {
        event_type: u16,
        key_down: i32,
        _repeat_count: u16,
        _virtual_key_code: u16,
        _virtual_scan_code: u16,
        unicode_char: u16,
        _control_key_state: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(std_handle: u32) -> Handle;
        fn GetConsoleMode(console: Handle, mode: *mut u32) -> i32;
        fn SetConsoleMode(console: Handle, mode: u32) -> i32;
        fn FlushConsoleInputBuffer(console: Handle) -> i32;
        fn PeekConsoleInputW(
            console: Handle,
            buffer: *mut InputRecord,
            length: u32,
            read: *mut u32,
        ) -> i32;
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    pub fn enable_virtual_terminal() -> bool {
        unsafe {
            let out = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut mode = 0;
            GetConsoleMode(out, &mut mode) != 0
                && SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
        }
    }

    pub fn catch_ctrl_c() {
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl_c), 1);
        }
    }

    unsafe extern "system" fn on_ctrl_c(event: u32) -> i32 {
        if event == CTRL_C_EVENT && super::REPLYING.load(Ordering::SeqCst) {
            super::STOP_REQUESTED.store(true, Ordering::SeqCst);
            return 1;
        }
        0
    }

    pub fn discard_typed_input() {
        if io::stdin().is_terminal() {
            unsafe {
                FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
            }
        }
    }

    pub fn paste_pending() -> bool {
        if !io::stdin().is_terminal() {
            return false;
        }
        const PEEKED: usize = 64;
        let mut records: [InputRecord; PEEKED] = unsafe { std::mem::zeroed() };
        let mut read = 0;
        let peeked = unsafe {
            PeekConsoleInputW(
                GetStdHandle(STD_INPUT_HANDLE),
                records.as_mut_ptr(),
                PEEKED as u32,
                &mut read,
            )
        };
        peeked != 0
            && records[..read as usize].iter().any(|record| {
                record.event_type == KEY_EVENT && record.key_down != 0 && record.unicode_char != 0
            })
    }
}
