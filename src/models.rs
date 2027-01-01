use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelFormat {
    Gguf,
    Mlx,
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelFormat::Gguf => write!(f, "GGUF"),
            ModelFormat::Mlx => write!(f, "MLX"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    LmStudio,
    LlamaCppCache,
    HfCache,
    Ollama,
    Lemonade,
    FastFlowLm,
    LlmFit,
    ExtraDir,
}

impl fmt::Display for ModelSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelSource::LmStudio => write!(f, "LM Studio"),
            ModelSource::LlamaCppCache => write!(f, "llama.cpp"),
            ModelSource::HfCache => write!(f, "HF Cache"),
            ModelSource::Ollama => write!(f, "Ollama"),
            ModelSource::Lemonade => write!(f, "Lemonade"),
            ModelSource::FastFlowLm => write!(f, "FastFlowLM"),
            ModelSource::LlmFit => write!(f, "llmfit"),
            ModelSource::ExtraDir => write!(f, "Custom"),
        }
    }
}

/// A model that lives in a backend's own registry rather than on disk.
///
/// These show up with a placeholder path such as `ollama:llama3:latest` or
/// `lmstudio:org/name`. A Windows path like `C:\models\foo.gguf` is not one
/// of these: it is absolute, or its prefix is not a known registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryKind {
    Ollama,
    LmStudio,
    Lemonade,
    FastFlowLm,
}

impl RegistryKind {
    pub fn label(self) -> &'static str {
        match self {
            RegistryKind::Ollama => "Ollama",
            RegistryKind::LmStudio => "LM Studio",
            RegistryKind::Lemonade => "Lemonade",
            RegistryKind::FastFlowLm => "FastFlowLM",
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            RegistryKind::Ollama => "ollama",
            RegistryKind::LmStudio => "lmstudio",
            RegistryKind::Lemonade => "lemonade",
            RegistryKind::FastFlowLm => "fastflowlm",
        }
    }

    pub fn placeholder(self, id: &str) -> PathBuf {
        PathBuf::from(format!("{}:{id}", self.prefix()))
    }
}

/// `Some` when `path` is a registry placeholder (`ollama:<id>` and the like).
///
/// The id may contain slashes (`lmstudio:org/name`). Real filesystem paths,
/// including Windows drive paths, return `None`.
pub fn registry_kind(path: &Path) -> Option<RegistryKind> {
    if path.is_absolute() {
        return None;
    }
    let s = path.to_str()?;
    let (prefix, id) = s.split_once(':')?;
    // A slash in the prefix means the colon is not the registry separator
    // (for example `dir/ollama:name`, or a non-absolute `C:\models\...` on Unix).
    if id.is_empty() || prefix.contains('/') || prefix.contains('\\') {
        return None;
    }
    match prefix {
        "ollama" => Some(RegistryKind::Ollama),
        "lmstudio" => Some(RegistryKind::LmStudio),
        "lemonade" => Some(RegistryKind::Lemonade),
        "fastflowlm" => Some(RegistryKind::FastFlowLm),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub name: String,
    pub path: PathBuf,
    pub mmproj: Option<PathBuf>,
    pub format: ModelFormat,
    pub size_bytes: u64,
    pub quant: Option<String>,
    pub param_hint: Option<String>,
    pub source: ModelSource,
}

impl DiscoveredModel {
    pub fn size_display(&self) -> String {
        if self.size_bytes == 0 {
            return "-".into();
        }
        let gb = self.size_bytes as f64 / 1_073_741_824.0;
        if gb >= 1.0 {
            format!("{:.1}G", gb)
        } else {
            let mb = self.size_bytes as f64 / 1_048_576.0;
            format!("{:.0}M", mb)
        }
    }
}

/// What a disk scan found.
#[derive(Debug, Default)]
pub struct Discovery {
    pub models: Vec<DiscoveredModel>,
    /// `.gguf` files that are not usable models: Git LFS pointers, files that
    /// are not GGUF at all, and split models with a missing part.
    pub skipped: Vec<PathBuf>,
}

pub fn discover_models(extra_dirs: &[PathBuf]) -> Vec<DiscoveredModel> {
    discover(extra_dirs).models
}

pub fn discover(extra_dirs: &[PathBuf]) -> Discovery {
    let mut models = Discovery::default();
    let mut seen_paths = HashSet::new();

    let home = dirs::home_dir().unwrap_or_default();

    // LM Studio models — differs by platform
    let lmstudio_dir = if cfg!(windows) {
        // Windows: %USERPROFILE%/.lmstudio/models (newer) or %LOCALAPPDATA%/LM Studio/models
        let primary = home.join(".lmstudio").join("models");
        if primary.is_dir() {
            primary
        } else {
            dirs::data_local_dir()
                .unwrap_or_else(|| home.clone())
                .join("LM Studio")
                .join("models")
        }
    } else {
        home.join(".lmstudio").join("models")
    };
    scan_gguf_dir(
        &lmstudio_dir,
        ModelSource::LmStudio,
        &mut models,
        &mut seen_paths,
    );

    // LM Studio newer versions may use ~/.cache/lm-studio/models/
    let lmstudio_cache_dir = home.join(".cache").join("lm-studio").join("models");
    if lmstudio_cache_dir.is_dir() && lmstudio_cache_dir != lmstudio_dir {
        scan_gguf_dir(
            &lmstudio_cache_dir,
            ModelSource::LmStudio,
            &mut models,
            &mut seen_paths,
        );
    }

    // llama.cpp cache — on Windows use %LOCALAPPDATA%/llm-models as fallback
    let llamacpp_dir = if cfg!(windows) {
        let cache = home.join(".cache").join("llm-models");
        if cache.is_dir() {
            cache
        } else {
            dirs::data_local_dir()
                .unwrap_or_else(|| home.clone())
                .join("llm-models")
        }
    } else {
        home.join(".cache").join("llm-models")
    };
    scan_gguf_dir(
        &llamacpp_dir,
        ModelSource::LlamaCppCache,
        &mut models,
        &mut seen_paths,
    );

    // llama.cpp's own download cache (`llama-server -hf ...`)
    for dir in llama_cache_dirs(&home, std::env::var("LLAMA_CACHE").ok()) {
        scan_gguf_dir(
            &dir,
            ModelSource::LlamaCppCache,
            &mut models,
            &mut seen_paths,
        );
    }

    // llmfit cache
    let llmfit_dir = home.join(".cache").join("llmfit").join("models");
    scan_gguf_dir(
        &llmfit_dir,
        ModelSource::LlmFit,
        &mut models,
        &mut seen_paths,
    );

    // HuggingFace cache — MLX repos and GGUF files
    let hf_hub = hf_hub_dir(&home, std::env::var("HF_HOME").ok());
    scan_mlx_models(&hf_hub, &mut models.models, &mut seen_paths);
    scan_gguf_dir(&hf_hub, ModelSource::HfCache, &mut models, &mut seen_paths);

    // Extra user-configured directories
    for dir in extra_dirs {
        scan_gguf_dir(dir, ModelSource::ExtraDir, &mut models, &mut seen_paths);
    }

    disambiguate_names(&mut models.models);
    models
        .models
        .sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    models
}

/// Where llama.cpp keeps models it downloaded itself: `$LLAMA_CACHE`, or the
/// platform cache directory when unset.
pub fn llama_cache_dirs(home: &Path, llama_cache: Option<String>) -> Vec<PathBuf> {
    if let Some(dir) = llama_cache.filter(|d| !d.is_empty()) {
        return vec![PathBuf::from(dir)];
    }
    let mut dirs = vec![home.join(".cache").join("llama.cpp")];
    if let Some(cache) = dirs::cache_dir() {
        let platform = cache.join("llama.cpp");
        if !dirs.contains(&platform) {
            dirs.push(platform);
        }
    }
    dirs
}

/// Give models that share a name a distinguishing suffix, so every row can be
/// told apart on screen and addressed from the command line.
fn disambiguate_names(models: &mut [DiscoveredModel]) {
    for pass in 0..2 {
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, m) in models.iter().enumerate() {
            groups.entry(m.name.to_lowercase()).or_default().push(i);
        }
        for indices in groups.into_values().filter(|g| g.len() > 1) {
            for (n, i) in indices.into_iter().enumerate() {
                let m = &mut models[i];
                if pass == 0 {
                    let label = folder_label(m.path.parent().unwrap_or(Path::new("")));
                    m.name = format!("{} ({label})", m.name);
                } else if n > 0 {
                    m.name = format!("{} #{}", m.name, n + 1);
                }
            }
        }
    }
}

/// HuggingFace hub cache: `$HF_HOME/hub`, or `~/.cache/huggingface/hub` when unset.
pub fn hf_hub_dir(home: &Path, hf_home: Option<String>) -> PathBuf {
    match hf_home {
        Some(root) => PathBuf::from(root).join("hub"),
        None => home.join(".cache").join("huggingface").join("hub"),
    }
}

/// A model on disk: one file, or the ordered parts of a split model.
struct GgufFiles {
    first: PathBuf,
    size_bytes: u64,
}

/// `name-00001-of-00003.gguf` → `("name", 1, 3)`, given the file stem.
fn split_part(stem: &str) -> Option<(&str, u32, u32)> {
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (base, part) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(part) || !digits(total) {
        return None;
    }
    Some((base, part.parse().ok()?, total.parse().ok()?))
}

fn has_gguf_magic(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    fs::File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
        .is_ok()
        && &magic == b"GGUF"
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// A readable label for a folder. Inside a Hugging Face cache the folder is a
/// commit hash, so use the repo name from `models--<owner>--<repo>` instead.
fn folder_label(dir: &Path) -> String {
    for part in dir.components().rev() {
        let part = part.as_os_str().to_string_lossy();
        if let Some(repo) = part.strip_prefix("models--") {
            return repo.rsplit("--").next().unwrap_or(repo).to_string();
        }
    }
    dir.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Display name for a GGUF file: its stem without the split suffix. Files with
/// a generic stem (`model-Q8_0.gguf`) borrow the name of their folder.
fn gguf_name(path: &Path) -> String {
    let stem = file_stem(path);
    let stem = split_part(&stem).map_or(stem.as_str(), |(base, _, _)| base);
    let quant = parse_quant(stem);
    let mut base = stem.to_lowercase();
    if let Some(q) = &quant {
        base = base.replace(&q.to_lowercase(), "");
    }
    let base = base.trim_matches(|c: char| !c.is_alphanumeric());
    if !matches!(base, "" | "model" | "ggml-model" | "gguf" | "ud") {
        return stem.to_string();
    }
    let folder = path.parent().map(folder_label).unwrap_or_default();
    let folder = folder
        .strip_suffix("-GGUF")
        .or_else(|| folder.strip_suffix("-gguf"))
        .unwrap_or(&folder);
    match quant {
        Some(q) if !folder.to_uppercase().contains(&q.to_uppercase()) => format!("{folder}-{q}"),
        _ => folder.to_string(),
    }
}

fn scan_gguf_dir(
    dir: &Path,
    source: ModelSource,
    found: &mut Discovery,
    seen: &mut HashSet<PathBuf>,
) {
    if !dir.is_dir() {
        return;
    }

    // Whole files, and the parts of split models keyed by folder + base name.
    let mut models: Vec<GgufFiles> = Vec::new();
    let mut splits: BTreeMap<(PathBuf, String, u32), BTreeMap<u32, PathBuf>> = BTreeMap::new();

    for entry in WalkDir::new(dir)
        .min_depth(1)
        .sort_by_file_name()
        .into_iter()
        .flatten()
    {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "gguf") || !path.is_file() {
            continue;
        }
        let stem = file_stem(path);
        if is_mmproj(&stem) {
            continue;
        }
        // Compare real files: a Hugging Face cache links the same blob from
        // every snapshot, and people symlink models between folders.
        let real = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !seen.insert(real) {
            continue;
        }
        if !has_gguf_magic(path) {
            found.skipped.push(path.to_path_buf());
            continue;
        }
        let parent = path.parent().unwrap_or(dir).to_path_buf();
        match split_part(&stem) {
            Some((base, part, total)) => {
                splits
                    .entry((parent, base.to_string(), total))
                    .or_default()
                    .insert(part, path.to_path_buf());
            }
            None => models.push(GgufFiles {
                first: path.to_path_buf(),
                size_bytes: file_size(path),
            }),
        }
    }

    for ((_, _, total), parts) in splits {
        match parts.get(&1) {
            // Backends take the first part and find the others themselves.
            Some(first) if parts.len() == total as usize => models.push(GgufFiles {
                first: first.clone(),
                size_bytes: parts.values().map(|p| file_size(p)).sum(),
            }),
            _ => found.skipped.extend(parts.into_values()),
        }
    }

    for files in models {
        let mmproj = mmproj_for(&files.first, dir);
        found.models.push(gguf_model(files, mmproj, source.clone()));
    }
}

fn file_size(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn gguf_model(files: GgufFiles, mmproj: Option<PathBuf>, source: ModelSource) -> DiscoveredModel {
    let name = gguf_name(&files.first);
    // Prefer the name (free), then the folder, then the header's size label.
    let param_hint = parse_params(&name)
        .or_else(|| {
            files
                .first
                .parent()
                .and_then(|p| parse_params(&folder_label(p)))
        })
        .or_else(|| read_gguf_meta(&files.first).and_then(|m| m.size_label));
    DiscoveredModel {
        quant: parse_quant(&name),
        name,
        path: files.first,
        mmproj,
        format: ModelFormat::Gguf,
        size_bytes: files.size_bytes,
        param_hint,
        source,
    }
}

/// Build a model from a path the user gave us, which need not be under any
/// scanned folder. Any part of a split model stands for the whole.
pub fn model_from_path(path: &Path) -> Result<DiscoveredModel, String> {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let shown = path.display();
    if path.is_dir() {
        if !path.join("config.json").is_file() {
            return Err(format!(
                "{shown} is a folder without a config.json, so it is not an MLX model. For a GGUF model, give the .gguf file."
            ));
        }
        let name = folder_label(&path);
        return Ok(DiscoveredModel {
            quant: parse_quant(&name),
            param_hint: parse_params(&name),
            name,
            size_bytes: safetensors_size(&path),
            path,
            mmproj: None,
            format: ModelFormat::Mlx,
            source: ModelSource::ExtraDir,
        });
    }
    if !path.is_file() {
        return Err(format!("{shown} does not exist"));
    }
    if !has_gguf_magic(&path) {
        return Err(format!(
            "{shown} is not a GGUF file (it may be a Git LFS pointer or an unfinished download)"
        ));
    }
    let stem = file_stem(&path);
    let files = match split_part(&stem) {
        None => GgufFiles {
            size_bytes: file_size(&path),
            first: path.clone(),
        },
        Some((base, _, total)) => {
            let part = |n: u32| path.with_file_name(format!("{base}-{n:05}-of-{total:05}.gguf"));
            if let Some(missing) = (1..=total).map(part).find(|p| !has_gguf_magic(p)) {
                return Err(format!(
                    "part of this split model is missing or incomplete: {}",
                    missing.display()
                ));
            }
            GgufFiles {
                first: part(1),
                size_bytes: (1..=total).map(|n| file_size(&part(n))).sum(),
            }
        }
    };
    let mmproj = mmproj_for(&files.first, Path::new(""));
    Ok(gguf_model(files, mmproj, ModelSource::ExtraDir))
}

fn safetensors_size(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "safetensors"))
        .filter_map(|e| fs::metadata(e.path()).ok())
        .map(|m| m.len())
        .sum()
}

fn scan_mlx_models(hf_hub: &Path, models: &mut Vec<DiscoveredModel>, seen: &mut HashSet<PathBuf>) {
    if !hf_hub.is_dir() {
        return;
    }

    // HF cache structure: models--<owner>--<repo>/snapshots/<hash>/
    let Ok(entries) = fs::read_dir(hf_hub) else {
        return;
    };
    for entry in entries.flatten() {
        let dir_name = entry.file_name().to_string_lossy().to_string();
        if !dir_name.starts_with("models--") {
            continue;
        }
        // Check if it's an MLX model (owner is mlx-community or name contains mlx)
        let lower = dir_name.to_lowercase();
        if !lower.contains("mlx") {
            continue;
        }

        let snapshots_dir = entry.path().join("snapshots");
        if !snapshots_dir.is_dir() {
            continue;
        }

        // Find the latest snapshot (there's usually just one)
        let Some(snapshot) = fs::read_dir(&snapshots_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().is_dir())
            .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        else {
            continue;
        };

        let snap_path = snapshot.path();

        // Verify it has config.json and safetensors
        if !snap_path.join("config.json").exists() {
            continue;
        }
        let has_safetensors = fs::read_dir(&snap_path)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.path().extension().is_some_and(|ext| ext == "safetensors"));
        if !has_safetensors {
            continue;
        }

        if !seen.insert(snap_path.clone()) {
            continue;
        }

        // Calculate total size of safetensors files
        let size_bytes = safetensors_size(&snap_path);

        // Parse friendly name from "models--mlx-community--Qwen3.5-9B-4bit"
        let friendly = dir_name
            .strip_prefix("models--")
            .unwrap_or(&dir_name)
            .replace("--", "/");

        let quant = if lower.contains("8bit") || lower.contains("8-bit") {
            Some("8bit".into())
        } else if lower.contains("4bit") || lower.contains("4-bit") {
            Some("4bit".into())
        } else {
            None
        };

        models.push(DiscoveredModel {
            name: friendly.clone(),
            path: snap_path,
            mmproj: None,
            format: ModelFormat::Mlx,
            size_bytes,
            quant,
            param_hint: parse_params(&friendly),
            source: ModelSource::HfCache,
        });
    }
}

/// Normalize a model name for fuzzy dedup: lowercase, strip org prefixes,
/// strip trailing `-gguf`, and unify separators.
fn normalize_model_name(name: &str) -> String {
    let lower = name.to_lowercase();
    // Strip org prefix like "nvidia/" or "qwen/"
    let base = lower.rsplit('/').next().unwrap_or(&lower);
    // Strip common suffixes
    let base = base
        .strip_suffix("-gguf")
        .or_else(|| base.strip_suffix(".gguf"))
        .unwrap_or(base);
    // Unify separators
    base.replace('_', "-")
}

pub fn add_lmstudio_models(models: &mut Vec<DiscoveredModel>, api_models: Vec<(String, u64)>) {
    let existing_normalized: Vec<String> = models
        .iter()
        .filter(|m| m.source == ModelSource::LmStudio)
        .flat_map(|m| {
            let folder = m.path.parent().map(folder_label).unwrap_or_default();
            [m.name.clone(), folder]
        })
        .map(|name| normalize_model_name(&name))
        .filter(|name| !name.is_empty())
        .collect();

    for (id, size) in api_models {
        // Skip if we already discovered this model from disk.
        // Names differ between API (e.g. "nvidia/nemotron-3-nano-4b") and
        // disk (e.g. "NVIDIA-Nemotron-3-Nano-4B-GGUF"), so normalize both.
        let api_norm = normalize_model_name(&id);
        if existing_normalized
            .iter()
            .any(|e| e.contains(&api_norm) || api_norm.contains(e.as_str()))
        {
            continue;
        }
        models.push(DiscoveredModel {
            name: id.clone(),
            path: RegistryKind::LmStudio.placeholder(&id),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: size,
            quant: parse_quant(&id),
            param_hint: parse_params(&id),
            source: ModelSource::LmStudio,
        });
    }
    models.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
}

pub fn add_lemonade_models(models: &mut Vec<DiscoveredModel>, api_models: Vec<(String, u64)>) {
    for (id, size) in api_models {
        models.push(DiscoveredModel {
            name: id.clone(),
            path: RegistryKind::Lemonade.placeholder(&id),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: size,
            quant: parse_quant(&id),
            param_hint: parse_params(&id),
            source: ModelSource::Lemonade,
        });
    }
    models.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
}

pub fn add_fastflowlm_models(models: &mut Vec<DiscoveredModel>, api_models: Vec<(String, u64)>) {
    for (id, size) in api_models {
        models.push(DiscoveredModel {
            name: id.clone(),
            path: RegistryKind::FastFlowLm.placeholder(&id),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: size,
            quant: parse_quant(&id),
            param_hint: parse_params(&id),
            source: ModelSource::FastFlowLm,
        });
    }
    models.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
}

pub fn add_ollama_models(models: &mut Vec<DiscoveredModel>, ollama_models: Vec<(String, u64)>) {
    for (name, size) in ollama_models {
        models.push(DiscoveredModel {
            name: name.clone(),
            path: RegistryKind::Ollama.placeholder(&name),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: size,
            quant: parse_quant(&name),
            param_hint: parse_params(&name),
            source: ModelSource::Ollama,
        });
    }
    models.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
}

// -- GGUF header parsing --
//
// Just enough of the GGUF format to pull display metadata out of the header:
// magic, version, counts, then key/value pairs. Values we don't care about
// (including the huge tokenizer arrays) are skipped by seeking, so this reads
// a few KB regardless of model size.

/// Metadata extracted from a GGUF file header.
#[derive(Debug, Clone, Default)]
pub struct GgufMeta {
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    /// Parameter-count label as written by the converter, e.g. "4B", "8x7B".
    pub size_label: Option<String>,
}

pub fn read_gguf_meta(path: &Path) -> Option<GgufMeta> {
    use std::io::BufReader;
    let file = fs::File::open(path).ok()?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut r, &mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut r)?;
    if !(1..=3).contains(&version) {
        return None;
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut meta = GgufMeta::default();

    // Cap iterations defensively against corrupt headers.
    for _ in 0..kv_count.min(1024) {
        let Some(key) = read_gguf_string(&mut r, 1024) else {
            return Some(meta); // corrupt or oversized key — keep what we have
        };
        let vtype = read_u32(&mut r)?;

        // Every arm consumes the value (reading it or seeking past it).
        match key.as_str() {
            "general.architecture" if vtype == GGUF_TYPE_STRING => {
                meta.architecture = read_gguf_string(&mut r, 256);
            }
            "general.size_label" if vtype == GGUF_TYPE_STRING => {
                meta.size_label = read_gguf_string(&mut r, 64);
            }
            k if k.ends_with(".context_length") => {
                if let Some(v) = read_gguf_uint(&mut r, vtype) {
                    meta.context_length = Some(v);
                }
            }
            _ => skip_gguf_value(&mut r, vtype)?,
        }

        if meta.architecture.is_some() && meta.context_length.is_some() && meta.size_label.is_some()
        {
            break;
        }
    }
    Some(meta)
}

const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

fn read_u32(r: &mut impl std::io::Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl std::io::Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn skip_bytes<R: std::io::Read + std::io::Seek>(
    r: &mut std::io::BufReader<R>,
    n: u64,
) -> Option<()> {
    let n: i64 = n.try_into().ok()?;
    r.seek_relative(n).ok()
}

/// Read a length-prefixed GGUF string, or skip it (returning None) if it
/// exceeds `cap` bytes.
fn read_gguf_string<R: std::io::Read + std::io::Seek>(
    r: &mut std::io::BufReader<R>,
    cap: u64,
) -> Option<String> {
    let len = read_u64(r)?;
    if len > cap {
        skip_bytes(r, len)?;
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    std::io::Read::read_exact(r, &mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Read an unsigned integer value of the given GGUF type; skips the value and
/// returns None for non-integer types.
fn read_gguf_uint<R: std::io::Read + std::io::Seek>(
    r: &mut std::io::BufReader<R>,
    vtype: u32,
) -> Option<u64> {
    match vtype {
        0 => {
            // u8
            let mut b = [0u8; 1];
            std::io::Read::read_exact(r, &mut b).ok()?;
            Some(b[0] as u64)
        }
        2 => {
            // u16
            let mut b = [0u8; 2];
            std::io::Read::read_exact(r, &mut b).ok()?;
            Some(u16::from_le_bytes(b) as u64)
        }
        4 => read_u32(r).map(u64::from),
        10 => read_u64(r),
        5 => {
            // i32 — context lengths are sometimes written signed
            read_u32(r)
                .map(|v| v as i32)
                .filter(|v| *v >= 0)
                .map(|v| v as u64)
        }
        11 => read_u64(r)
            .map(|v| v as i64)
            .filter(|v| *v >= 0)
            .map(|v| v as u64),
        _ => {
            skip_gguf_value(r, vtype)?;
            None
        }
    }
}

fn skip_gguf_value<R: std::io::Read + std::io::Seek>(
    r: &mut std::io::BufReader<R>,
    vtype: u32,
) -> Option<()> {
    match vtype {
        0 | 1 | 7 => skip_bytes(r, 1),
        2 | 3 => skip_bytes(r, 2),
        4 | 5 | 6 => skip_bytes(r, 4),
        10 | 11 | 12 => skip_bytes(r, 8),
        GGUF_TYPE_STRING => {
            let len = read_u64(r)?;
            skip_bytes(r, len)
        }
        GGUF_TYPE_ARRAY => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            match elem {
                0 | 1 | 7 => skip_bytes(r, count),
                2 | 3 => skip_bytes(r, count.checked_mul(2)?),
                4 | 5 | 6 => skip_bytes(r, count.checked_mul(4)?),
                10 | 11 | 12 => skip_bytes(r, count.checked_mul(8)?),
                GGUF_TYPE_STRING => {
                    for _ in 0..count {
                        let len = read_u64(r)?;
                        skip_bytes(r, len)?;
                    }
                    Some(())
                }
                _ => None, // nested arrays are not produced by converters
            }
        }
        _ => None,
    }
}

fn is_mmproj(stem: &str) -> bool {
    stem.to_lowercase().contains("mmproj")
}

/// The vision projector that belongs to `model`, if its folder has one.
///
/// In a folder per model any projector belongs to that model. `scan_root` (and
/// llama.cpp's cache) can hold many unrelated models side by side, so there a
/// projector must share the model's name, unless the folder only has one model.
fn mmproj_for(model: &Path, scan_root: &Path) -> Option<PathBuf> {
    let dir = model.parent()?;
    let mut projectors = Vec::new();
    let mut bases = HashSet::new();
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "gguf") {
            continue;
        }
        let stem = file_stem(&path);
        if is_mmproj(&stem) {
            projectors.push(path);
        } else {
            bases.insert(base_name(&stem));
        }
    }
    projectors.sort();
    if dir != scan_root || bases.len() <= 1 {
        return projectors.into_iter().next();
    }
    let base = base_name(&file_stem(model));
    projectors.into_iter().find(|p| {
        let projector = base_name(&file_stem(p).to_lowercase().replace("mmproj", ""));
        !projector.is_empty() && projector == base
    })
}

/// File stem reduced to the model it names: no split suffix, quant or case.
fn base_name(stem: &str) -> String {
    let stem = split_part(stem).map_or(stem, |(base, _, _)| base);
    let mut base = stem.to_lowercase();
    if let Some(q) = parse_quant(stem) {
        base = base.replace(&q.to_lowercase(), "");
    }
    base.split(|c: char| !c.is_alphanumeric() && c != '.')
        .filter(|part| !part.is_empty() && *part != "ud")
        .collect::<Vec<_>>()
        .join("-")
}

fn parse_quant(s: &str) -> Option<String> {
    // Match patterns like Q4_K_M, Q8_0, IQ4_NL, Q5_K_S, etc.
    let upper = s.to_uppercase();
    for part in upper.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if part.starts_with('Q')
            && part.len() >= 3
            && part.chars().nth(1).is_some_and(|c| c.is_ascii_digit())
        {
            return Some(part.to_string());
        }
        if part.starts_with("IQ")
            && part.len() >= 4
            && part.chars().nth(2).is_some_and(|c| c.is_ascii_digit())
        {
            return Some(part.to_string());
        }
    }
    // Check for "4bit" / "8bit" style
    for part in s.split(|c: char| !c.is_alphanumeric()) {
        let lower = part.to_lowercase();
        if matches!(
            lower.as_str(),
            "4bit" | "8bit" | "fp16" | "bf16" | "f16" | "f32"
        ) {
            return Some(lower);
        }
    }
    None
}

fn parse_params(s: &str) -> Option<String> {
    // Match patterns like "27B", "3.5B", "35B-A3B", "4B"
    let upper = s.to_uppercase();
    // First try MoE pattern like "35B-A3B"
    for window in upper
        .split(|c: char| c == '-' || c == '_')
        .collect::<Vec<_>>()
        .windows(2)
    {
        if let [total, active] = window {
            if total.ends_with('B')
                && active.starts_with('A')
                && active.ends_with('B')
                && total[..total.len() - 1].parse::<f64>().is_ok()
            {
                return Some(format!("{total}-{active}"));
            }
        }
    }
    // Then simple "NB" pattern
    for part in upper.split(|c: char| c == '-' || c == '_' || c == ' ') {
        if part.ends_with('B') && part.len() >= 2 {
            let num_part = &part[..part.len() - 1];
            if num_part.parse::<f64>().is_ok() {
                return Some(part.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_quant_q4_k_m() {
        assert_eq!(parse_quant("Qwen3.5-9B-Q4_K_M.gguf"), Some("Q4_K_M".into()));
    }

    #[test]
    fn parse_quant_q8_0() {
        assert_eq!(parse_quant("model-Q8_0.gguf"), Some("Q8_0".into()));
    }

    #[test]
    fn parse_quant_iq4_nl() {
        assert_eq!(parse_quant("model-IQ4_NL.gguf"), Some("IQ4_NL".into()));
    }

    #[test]
    fn parse_quant_4bit() {
        assert_eq!(parse_quant("model-4bit"), Some("4bit".into()));
    }

    #[test]
    fn parse_quant_fp16() {
        assert_eq!(parse_quant("model-fp16.gguf"), Some("fp16".into()));
    }

    #[test]
    fn parse_quant_none() {
        assert_eq!(parse_quant("just-a-model-name"), None);
    }

    #[test]
    fn parse_params_simple() {
        assert_eq!(parse_params("Qwen3.5-9B-Instruct"), Some("9B".into()));
    }

    #[test]
    fn parse_params_large() {
        assert_eq!(parse_params("Qwen3.5-27B-Claude"), Some("27B".into()));
    }

    #[test]
    fn parse_params_small() {
        assert_eq!(parse_params("NVIDIA-Nemotron-3-Nano-4B"), Some("4B".into()));
    }

    #[test]
    fn parse_params_moe() {
        assert_eq!(parse_params("Qwen3.5-35B-A3B-GGUF"), Some("35B-A3B".into()));
    }

    #[test]
    fn parse_params_decimal() {
        assert_eq!(parse_params("Model-3.5B-Instruct"), Some("3.5B".into()));
    }

    #[test]
    fn parse_params_none() {
        assert_eq!(parse_params("some-model-name"), None);
    }

    #[test]
    fn size_display_gigabytes() {
        let model = DiscoveredModel {
            name: "test".into(),
            path: PathBuf::from("test.gguf"),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: 5_368_709_120, // 5 GB
            quant: None,
            param_hint: None,
            source: ModelSource::ExtraDir,
        };
        assert_eq!(model.size_display(), "5.0G");
    }

    #[test]
    fn size_display_megabytes() {
        let model = DiscoveredModel {
            name: "test".into(),
            path: PathBuf::from("test.gguf"),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: 524_288_000, // 500 MB
            quant: None,
            param_hint: None,
            source: ModelSource::ExtraDir,
        };
        assert_eq!(model.size_display(), "500M");
    }

    #[test]
    fn model_format_display() {
        assert_eq!(ModelFormat::Gguf.to_string(), "GGUF");
        assert_eq!(ModelFormat::Mlx.to_string(), "MLX");
    }

    #[test]
    fn model_source_display() {
        assert_eq!(ModelSource::LmStudio.to_string(), "LM Studio");
        assert_eq!(ModelSource::LlamaCppCache.to_string(), "llama.cpp");
        assert_eq!(ModelSource::HfCache.to_string(), "HF Cache");
        assert_eq!(ModelSource::Ollama.to_string(), "Ollama");
        assert_eq!(ModelSource::Lemonade.to_string(), "Lemonade");
        assert_eq!(ModelSource::FastFlowLm.to_string(), "FastFlowLM");
        assert_eq!(ModelSource::LlmFit.to_string(), "llmfit");
        assert_eq!(ModelSource::ExtraDir.to_string(), "Custom");
    }

    #[test]
    fn add_ollama_models_sorts() {
        let mut models = vec![DiscoveredModel {
            name: "Zebra-Model".into(),
            path: PathBuf::from("z.gguf"),
            mmproj: None,
            format: ModelFormat::Gguf,
            size_bytes: 100,
            quant: None,
            param_hint: None,
            source: ModelSource::ExtraDir,
        }];
        add_ollama_models(&mut models, vec![("alpha-model".into(), 200)]);
        assert_eq!(models[0].name, "alpha-model");
        assert_eq!(models[1].name, "Zebra-Model");
    }

    #[test]
    fn discover_models_with_empty_extra_dirs() {
        let models = discover_models(&[PathBuf::from("/nonexistent/path/12345")]);
        let _ = models.len();
    }

    fn scan(dir: &Path) -> Discovery {
        let mut found = Discovery::default();
        scan_gguf_dir(dir, ModelSource::ExtraDir, &mut found, &mut HashSet::new());
        disambiguate_names(&mut found.models);
        found
    }

    /// A temp folder holding `files` (relative path, contents), removed on drop.
    struct Tree(PathBuf);

    impl Tree {
        fn new(label: &str, files: &[(&str, &[u8])]) -> Self {
            let root =
                std::env::temp_dir().join(format!("llmserve-{label}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            for (path, body) in files {
                let path = root.join(path);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, body).unwrap();
            }
            Tree(root)
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn split_models_are_one_entry_with_the_total_size() {
        let t = Tree::new(
            "split",
            &[
                ("Big/Big-Q4_K_M-00001-of-00002.gguf", b"GGUF11"),
                ("Big/Big-Q4_K_M-00002-of-00002.gguf", b"GGUF2222"),
            ],
        );
        let found = scan(&t.0);
        assert_eq!(found.models.len(), 1);
        assert_eq!(found.models[0].name, "Big-Q4_K_M");
        assert_eq!(found.models[0].size_bytes, 14);
        assert!(
            found.models[0]
                .path
                .ends_with("Big-Q4_K_M-00001-of-00002.gguf")
        );

        // Any part given by hand stands for the whole model.
        let second = t.0.join("Big/Big-Q4_K_M-00002-of-00002.gguf");
        let model = model_from_path(&second).unwrap();
        assert_eq!(model.path, found.models[0].path);
        assert_eq!(model.size_bytes, 14);
    }

    #[test]
    fn unusable_files_are_skipped_not_listed() {
        let t = Tree::new(
            "stub",
            &[
                ("a/Good-Q8_0.gguf", b"GGUF"),
                (
                    "a/Pointer-Q8_0.gguf",
                    b"version https://git-lfs.github.com/spec/v1",
                ),
                ("b/Half-00001-of-00002.gguf", b"GGUF"),
            ],
        );
        let found = scan(&t.0);
        assert_eq!(found.models.len(), 1);
        assert_eq!(found.models[0].name, "Good-Q8_0");
        assert_eq!(found.skipped.len(), 2);
        assert!(model_from_path(&t.0.join("a/Pointer-Q8_0.gguf")).is_err());
        assert!(model_from_path(&t.0.join("b/Half-00001-of-00002.gguf")).is_err());
    }

    #[test]
    fn quants_in_one_folder_have_distinct_names() {
        let t = Tree::new(
            "quants",
            &[
                ("Qwen-GGUF/Qwen-27B-Q3_K_M.gguf", b"GGUF"),
                ("Qwen-GGUF/Qwen-27B-Q6_K.gguf", b"GGUF"),
            ],
        );
        let names: Vec<_> = scan(&t.0).models.into_iter().map(|m| m.name).collect();
        assert_eq!(names, ["Qwen-27B-Q3_K_M", "Qwen-27B-Q6_K"]);
    }

    #[test]
    fn repeated_names_are_told_apart_by_folder() {
        let t = Tree::new(
            "dupes",
            &[
                ("one/Same-Q8_0.gguf", b"GGUF"),
                ("two/Same-Q8_0.gguf", b"GGUF"),
            ],
        );
        let names: Vec<_> = scan(&t.0).models.into_iter().map(|m| m.name).collect();
        assert_eq!(names, ["Same-Q8_0 (one)", "Same-Q8_0 (two)"]);
    }

    #[cfg(unix)]
    #[test]
    fn hugging_face_snapshots_of_one_blob_are_one_model() {
        let t = Tree::new("hf", &[("models--o--Repo-GGUF/blobs/abc", b"GGUF")]);
        let repo = t.0.join("models--o--Repo-GGUF");
        for snapshot in ["111", "222"] {
            let dir = repo.join("snapshots").join(snapshot);
            fs::create_dir_all(&dir).unwrap();
            std::os::unix::fs::symlink("../../blobs/abc", dir.join("model-Q8_0.gguf")).unwrap();
        }
        let models = scan(&t.0).models;
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "Repo-Q8_0");
    }

    #[test]
    fn projector_in_a_shared_folder_only_matches_its_own_model() {
        let t = Tree::new(
            "mmproj",
            &[
                ("gemma-4B-Q4_K_M.gguf", b"GGUF"),
                ("gemma-4B-mmproj-F16.gguf", b"GGUF"),
                ("llama-8B-Q4_K_M.gguf", b"GGUF"),
                ("own/Qwen-Q4_0.gguf", b"GGUF"),
                ("own/mmproj-F16.gguf", b"GGUF"),
            ],
        );
        let models = scan(&t.0).models;
        let projector = |name: &str| {
            let m = models.iter().find(|m| m.name == name).unwrap();
            m.mmproj.as_ref().map(|p| file_stem(p))
        };
        assert_eq!(models.len(), 3);
        assert_eq!(
            projector("gemma-4B-Q4_K_M").as_deref(),
            Some("gemma-4B-mmproj-F16")
        );
        assert_eq!(projector("llama-8B-Q4_K_M"), None);
        assert_eq!(projector("Qwen-Q4_0").as_deref(), Some("mmproj-F16"));
    }

    #[test]
    fn llama_cache_env_replaces_the_default() {
        let home = Path::new("/home/u");
        assert_eq!(
            llama_cache_dirs(home, Some("/data/llama".into())),
            [PathBuf::from("/data/llama")]
        );
        assert!(llama_cache_dirs(home, None).contains(&home.join(".cache").join("llama.cpp")));
    }

    #[test]
    fn scan_gguf_dir_flat_layout_uses_file_stem() {
        // Simulate a flat user directory with multiple .gguf files (e.g. a
        // bunch of symlinks) — each model should get a distinct name derived
        // from the file stem, not the shared parent dir name.
        let tmp = std::env::temp_dir().join(format!("llmserve_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("Qwen3-8B-Q8_0.gguf"), b"GGUF").unwrap();
        fs::write(tmp.join("qwen2.5-coder-3b-q8_0.gguf"), b"GGUF").unwrap();

        let models = scan(&tmp).models;

        let names: std::collections::HashSet<String> =
            models.iter().map(|m| m.name.clone()).collect();
        assert!(names.contains("Qwen3-8B-Q8_0"), "got names: {names:?}");
        assert!(
            names.contains("qwen2.5-coder-3b-q8_0"),
            "got names: {names:?}"
        );
        assert_eq!(names.len(), 2, "names should be distinct, got: {names:?}");

        fs::remove_dir_all(&tmp).unwrap();
    }

    /// Build a minimal synthetic GGUF header for parser tests.
    fn synth_gguf(kvs: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes()); // version
        b.extend(0u64.to_le_bytes()); // tensor count
        b.extend((kvs.len() as u64).to_le_bytes());
        for (key, vtype, value) in kvs {
            b.extend((key.len() as u64).to_le_bytes());
            b.extend(key.as_bytes());
            b.extend(vtype.to_le_bytes());
            b.extend(value);
        }
        b
    }

    fn gguf_string(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend(s.as_bytes());
        v
    }

    #[test]
    fn read_gguf_meta_extracts_fields() {
        // Include a string array (like a tokenizer vocab) to prove skipping works
        let mut vocab = Vec::new();
        vocab.extend(8u32.to_le_bytes()); // elem type: string
        vocab.extend(3u64.to_le_bytes()); // count
        for word in ["alpha", "beta", "gamma"] {
            vocab.extend(gguf_string(word));
        }

        let bytes = synth_gguf(&[
            ("general.architecture", 8, gguf_string("gemma3")),
            ("tokenizer.ggml.tokens", 9, vocab),
            ("gemma3.context_length", 4, 131072u32.to_le_bytes().to_vec()),
            ("general.size_label", 8, gguf_string("4B")),
        ]);

        let tmp = std::env::temp_dir().join(format!("llmserve_gguf_{}.gguf", std::process::id()));
        fs::write(&tmp, bytes).unwrap();
        let meta = read_gguf_meta(&tmp).expect("should parse");
        fs::remove_file(&tmp).unwrap();

        assert_eq!(meta.architecture.as_deref(), Some("gemma3"));
        assert_eq!(meta.context_length, Some(131072));
        assert_eq!(meta.size_label.as_deref(), Some("4B"));
    }

    #[test]
    fn read_gguf_meta_rejects_non_gguf() {
        let tmp =
            std::env::temp_dir().join(format!("llmserve_notgguf_{}.gguf", std::process::id()));
        fs::write(&tmp, b"this is not a gguf file at all").unwrap();
        assert!(read_gguf_meta(&tmp).is_none());
        fs::remove_file(&tmp).unwrap();
    }

    #[test]
    fn read_gguf_meta_survives_truncated_header() {
        let bytes = synth_gguf(&[("general.architecture", 8, gguf_string("llama"))]);
        let tmp = std::env::temp_dir().join(format!("llmserve_trunc_{}.gguf", std::process::id()));
        // Truncate mid-header: parser should return what it has or None, not panic
        fs::write(&tmp, &bytes[..bytes.len() / 2]).unwrap();
        let _ = read_gguf_meta(&tmp);
        fs::remove_file(&tmp).unwrap();
    }

    #[test]
    fn generic_file_names_borrow_the_folder_name() {
        let tmp = std::env::temp_dir().join(format!("llmserve_test_nested_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let subdir = tmp.join("Qwen3-8B-GGUF");
        fs::create_dir_all(&subdir).unwrap();
        fs::write(subdir.join("model-Q8_0.gguf"), b"GGUF").unwrap();

        let models = scan(&tmp).models;

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "Qwen3-8B-Q8_0");

        fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn hf_home_is_the_root_of_the_hub_cache() {
        let tmp =
            std::env::temp_dir().join(format!("llmserve_test_hf_home_{}", std::process::id()));
        let snap = tmp.join("hub/models--mlx-community--Qwen3-4B-4bit/snapshots/abc");
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("config.json"), b"{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"x").unwrap();

        let home = Path::new("/home/u");
        let hub = hf_hub_dir(home, Some(tmp.to_string_lossy().into_owned()));
        let mut models = Vec::new();
        let mut seen = std::collections::HashSet::new();
        scan_mlx_models(&hub, &mut models, &mut seen);

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "mlx-community/Qwen3-4B-4bit");
        // Unset keeps the default location.
        assert_eq!(
            hf_hub_dir(home, None),
            Path::new("/home/u/.cache/huggingface/hub")
        );

        fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn registry_placeholders_are_recognized() {
        assert_eq!(
            registry_kind(Path::new("ollama:llama3:latest")),
            Some(RegistryKind::Ollama)
        );
        assert_eq!(
            registry_kind(&RegistryKind::LmStudio.placeholder("publisher/model")),
            Some(RegistryKind::LmStudio)
        );
        assert_eq!(
            registry_kind(&RegistryKind::Lemonade.placeholder("qwen")),
            Some(RegistryKind::Lemonade)
        );
        assert_eq!(
            registry_kind(&RegistryKind::FastFlowLm.placeholder("phi")),
            Some(RegistryKind::FastFlowLm)
        );
        // A drive path is a file, on Windows (absolute) and on Unix (unknown prefix).
        assert_eq!(registry_kind(Path::new(r"C:\models\foo.gguf")), None);
        assert_eq!(
            registry_kind(Path::new("/home/a/.lmstudio/models/foo.gguf")),
            None
        );
        assert_eq!(registry_kind(Path::new("model.gguf")), None);
        assert_eq!(registry_kind(Path::new("ollama:")), None);
    }
}
