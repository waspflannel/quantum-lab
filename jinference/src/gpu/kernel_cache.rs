use std::collections::hash_map::DefaultHasher;
use std::error::Error;
use std::fs::OpenOptions;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaContext, CudaModule};
use cudarc::nvrtc::{self, compile_ptx_with_opts, CompileOptions, Ptx};

use super::attention::ATTENTION_WARPS;
use super::eagle::FEATURE_SLOTS;
use super::{matvec, HEAD_DIM};
use crate::model::kv::{CacheType, PAGE_TOKENS, ROPE_THETA};
use crate::weightloader::gguf::GgmlType;

const COMMON: &str = include_str!("common.cu");
const KV: &str = include_str!("kv.cu");
const NORM: &str = include_str!("norm.cu");
const MATVEC: &str = include_str!("matvec.cu");
const PREFILL: &str = include_str!("prefill.cu");
const ATTENTION: &str = include_str!("attention.cu");
const SAMPLING: &str = include_str!("sampling.cu");
const MMQ: &str = include_str!("mmq.cu");
const EAGLE: &str = include_str!("eagle.cu");
const QSTATE: &str = include_str!("qstate.cu");
const QGATE: &str = include_str!("qgate.cu");

#[derive(Clone, Copy)]
pub(super) enum Family {
    Forward,
    Mmq,
    Eagle,
    QState,
}

impl Family {
    fn sources(self) -> &'static [&'static str] {
        match self {
            Family::Forward => &[COMMON, KV, NORM, MATVEC, PREFILL, ATTENTION, SAMPLING],
            Family::Mmq => &[COMMON, MMQ],
            Family::Eagle => &[COMMON, MATVEC, EAGLE],
            Family::QState => &[COMMON, QSTATE, QGATE],
        }
    }

    fn options(self) -> CompileOptions {
        let mut options = match self {
            Family::QState => Vec::new(),
            _ => shared_defines(),
        };
        if let Family::Eagle = self {
            options.push("-DEAGLE_HEAD".to_string());
        }
        CompileOptions {
            arch: Some("compute_120"),
            options,
            ..Default::default()
        }
    }

    fn steps(self) -> (&'static str, &'static str) {
        match self {
            Family::Forward => ("NVRTC compile: forward kernels", "kernel load: forward"),
            Family::Mmq => ("NVRTC compile: mmq kernels", "kernel load: mmq"),
            Family::Eagle => ("NVRTC compile: EAGLE kernels", "kernel load: EAGLE"),
            Family::QState => ("NVRTC compile: qstate kernels", "kernel load: qstate"),
        }
    }
}

fn shared_defines() -> Vec<String> {
    let mut defines = vec![
        format!("-DHEAD_DIM={HEAD_DIM}"),
        format!("-DPAGE_TOKENS={PAGE_TOKENS}"),
        format!("-DATTENTION_WARPS={ATTENTION_WARPS}"),
        format!("-DFEATURE_SLOTS={FEATURE_SLOTS}"),
        format!("-DKV_F32={}", CacheType::F32 as i32),
        format!("-DKV_F16={}", CacheType::F16 as i32),
        format!("-DTYPE_Q4_K={}", GgmlType::Q4K as i32),
        format!("-DROPE_THETA={ROPE_THETA:?}f"),
    ];
    defines.extend(matvec::tile_defines());
    defines
}

static MODULES: Mutex<[Option<Arc<CudaModule>>; 4]> = Mutex::new([None, None, None, None]);

pub(super) fn kernel_module(
    context: &Arc<CudaContext>,
    family: Family,
) -> Result<Arc<CudaModule>, Box<dyn Error>> {
    let mut modules = MODULES.lock().expect("no thread panics holding MODULES");
    let shared = &mut modules[family as usize];
    if let Some(module) = shared.as_ref() {
        return Ok(module.clone());
    }
    let (compile_step, load_step) = family.steps();
    let load = crate::timings::start();
    let path = cache_path(context, family)?;
    let cached = path.as_deref().and_then(read_cached);
    let module = match cached.map(|ptx| context.load_module(ptx)) {
        Some(Ok(module)) => module,
        _ => {
            let compile = crate::timings::start();
            let ptx = compile_ptx_with_opts(family.sources().concat(), family.options())?;
            compile.stop_startup(compile_step);
            let image = ptx.to_src();
            let module = context.load_module(ptx)?;
            if let Some(path) = &path {
                let _ = write_cached(path, &image);
            }
            module
        }
    };
    load.stop_startup(load_step);
    *shared = Some(module.clone());
    Ok(module)
}

fn cache_path(context: &CudaContext, family: Family) -> Result<Option<PathBuf>, Box<dyn Error>> {
    let (mut major, mut minor) = (0, 0);
    unsafe { nvrtc::sys::nvrtcVersion(&mut major, &mut minor) }.result()?;
    let mut key = DefaultHasher::new();
    family.sources().hash(&mut key);
    family.options().hash(&mut key);
    (major, minor).hash(&mut key);
    context.compute_capability()?.hash(&mut key);
    Ok(std::env::var_os("LOCALAPPDATA").map(|base| {
        PathBuf::from(base)
            .join("jinference")
            .join("kernels")
            .join(format!("{:016x}.ptx", key.finish()))
    }))
}

fn read_cached(path: &Path) -> Option<Ptx> {
    let file = std::fs::read_to_string(path).ok()?;
    let (ptx, check) = file.rsplit_once("\n// ")?;
    (check == format!("{:016x}", text_hash(ptx))).then(|| Ptx::from_src(ptx))
}

fn write_cached(path: &Path, ptx: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().expect("a cache file sits in a directory"))?;
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    file.write_all(format!("{ptx}\n// {:016x}", text_hash(ptx)).as_bytes())?;
    drop(file);
    std::fs::rename(&temporary, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })
}

fn text_hash(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}
