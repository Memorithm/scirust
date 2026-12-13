//! Use the root package version and, when available, the checkout's short
//! commit ID. Omit timestamps and never attribute an archive to a parent repo.

use std::path::Path;
use std::process::Command;

fn main() {
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo manifest directory");
    let root = Path::new(&manifest_dir).parent().expect("workspace root");
    let version = std::fs::read_to_string(root.join("Cargo.toml"))
        .ok()
        .and_then(|s| parse_package_version(&s))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    println!("cargo:rustc-env=SCIRUST_VERSION={version}");
    println!("cargo:rerun-if-changed=../Cargo.toml");

    let sha = checkout_sha(root).unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=SCIRUST_GIT_SHA={sha}");
}

fn checkout_sha(root: &Path) -> Option<String> {
    let dot_git = root.join(".git");
    if !dot_git.exists()
    {
        return None;
    }
    if dot_git.is_file()
    {
        println!("cargo:rerun-if-changed=../.git");
    }

    // In a linked worktree HEAD is private, but branch refs are shared.
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .current_dir(root)
            .arg("--git-dir=.git")
            .args(args)
            .output()
            .ok()?;
        output.status.success().then(|| {
            String::from_utf8_lossy(&output.stdout)
                .trim_end()
                .to_owned()
        })
    };
    let metadata = git(&[
        "rev-parse",
        "--git-path",
        "HEAD",
        "--git-common-dir",
        "--short",
        "HEAD",
    ])?;
    let mut fields = metadata.lines();
    let head = root.join(fields.next()?);
    let common = root.join(fields.next()?);
    let sha = fields.next()?;
    println!("cargo:rerun-if-changed={}", head.display());

    // A commit on the current branch leaves symbolic HEAD unchanged.
    if let Some(branch) = git(&["symbolic-ref", "--quiet", "HEAD"])
    {
        let loose = common.join(branch);
        if loose.is_file()
        {
            println!("cargo:rerun-if-changed={}", loose.display());
        }
        else
        {
            // A packed branch becomes loose on the next commit. Watch for
            // that creation without giving Cargo a permanently missing path.
            let packed = common.join("packed-refs");
            if packed.is_file()
            {
                println!("cargo:rerun-if-changed={}", packed.display());
            }
            if let Some(parent) = loose.ancestors().find(|p| p.is_dir())
            {
                println!("cargo:rerun-if-changed={}", parent.display());
            }
        }
    }
    Some(sha.to_owned())
}

/// Extract the first `version = "..."` line that appears inside the `[package]`
/// section of a Cargo manifest. Stops at the next `[section]` header so a
/// dependency's version cannot be mistaken for the package version.
fn parse_package_version(manifest: &str) -> Option<String> {
    let mut in_package = false;
    for line in manifest.lines()
    {
        let trimmed = line.trim();
        if trimmed.starts_with('[')
        {
            in_package = trimmed == "[package]";
            continue;
        }
        if in_package
        {
            if let Some(rest) = trimmed.strip_prefix("version")
            {
                // rest looks like `= "0.14.0"` (allow spaces around `=`).
                if let Some(eq) = rest.find('=')
                {
                    let val = rest[eq + 1..].trim().trim_matches('"');
                    if !val.is_empty()
                    {
                        return Some(val.to_string());
                    }
                }
            }
        }
    }
    None
}
